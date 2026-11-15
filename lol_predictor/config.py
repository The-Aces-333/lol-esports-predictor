import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .ratings import EloParams

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent

TOURNAMENTS_DIR = REPO_DIR / "tournaments"
# Which tournament to forecast: tournaments/<slug>/. `--tournament <slug>` sets it for one run.
ACTIVE_TOURNAMENT = os.environ.get("LOL_TOURNAMENT", "worlds_2026")
SUPPORTED_FORMATS = {"swiss16_ko8"}  # 16-team Swiss Stage, then an 8-team Bo5 bracket


@dataclass(frozen=True)
class Tournament:
    slug: str
    name: str
    league: str  # Oracle's Elixir league code of the event's games, e.g. WLDs or MSI
    start: str  # first day of the Swiss Stage
    teams: list
    round1: list
    lineup_overrides: dict

    @property
    def dir(self) -> Path:
        return TOURNAMENTS_DIR / self.slug


def load_tournament(slug: str) -> Tournament:
    """Read and check tournaments/<slug>/tournament.json."""
    path = TOURNAMENTS_DIR / slug / "tournament.json"
    if not path.exists():
        raise FileNotFoundError(f"No tournament file {path}; copy tournaments/_template/ to start one")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw["format"] not in SUPPORTED_FORMATS:
        raise ValueError(f"{path}: format {raw['format']!r} is not supported ({sorted(SUPPORTED_FORMATS)})")
    shorts = [t["short"] for t in raw["teams"]]
    if len(shorts) != 16 or len(set(shorts)) != 16:
        raise ValueError(f"{path}: needs 16 teams with different short names")
    drawn = sorted(t for pair in raw["round1"] for t in pair)
    if drawn != sorted(shorts):
        raise ValueError(f"{path}: round1 must pair every team exactly once")
    # JSON has no tuples: ["369", -20] means (name, points relative to the replaced player).
    overrides = {team: {role: tuple(v) if isinstance(v, list) else v for role, v in roles.items()}
                 for team, roles in raw.get("lineup_overrides", {}).items()}
    return Tournament(slug, raw["name"], raw["league"], raw["start"], raw["teams"],
                      [tuple(p) for p in raw["round1"]], overrides)


TOURNAMENT = load_tournament(ACTIVE_TOURNAMENT)

# The 16 teams: Oracle's Elixir team id -> (short name, region).
TEAMS = {t["oracle_id"]: (t["short"], t["region"]) for t in TOURNAMENT.teams}

# Swiss Round 1 pairings (short names).
ROUND1 = TOURNAMENT.round1

# Line-up changes the match data has not seen yet: team -> {role: player name}. The model
# otherwise uses each team's last line-up. Roles: top, jng, mid, bot, sup.
# A (name, points) pair instead rates the newcomer relative to the player he replaces: useful
# for a substitute whose career rating no longer reflects his current level.
LINEUP_OVERRIDES = TOURNAMENT.lineup_overrides

# Events where teams from different leagues meet. Ignored when working out a team's home league.
INTERNATIONAL_EVENTS = {"WLDs", "MSI", "FST", "EWC", "IEM", "WLRQ", "Riot", "DCup", "IWCI", "MSC", "ASCI", "ASI"}

# Leagues that are the same region under another name. PCS only until LCP replaced it in 2025.
REGION_ALIASES = {
    "NA LCS": "LCS", "LTA N": "LCS",
    "EU LCS": "LEC",
    "LTA S": "CBLOL",
    "LMS": "LCP",
}
PCS_TO_LCP_UNTIL = 2024

# First-division leagues, past and present. Their domestic games are the second half of the tuning target.
TOP_LEAGUES = {"LCK", "LPL", "LEC", "EU LCS", "LCS", "NA LCS", "LTA N", "LTA S", "CBLOL", "LCP", "PCS", "LMS"}

# Each step of the model's development, for the evaluation table. Every setting was picked by
# grid search on the validation period; the last row is the forecast model in `Config`.
MODEL_STEPS = [
    ("Team Elo, no region offsets", EloParams(k_team=24, k_region=0, revert=0.25, blue_adv=20), False, 0.0),
    ("Team Elo + region offsets", EloParams(k_team=16, k_region=32, revert=0.5, blue_adv=20), False, 0.0),
    ("+ margin of victory", EloParams(k_team=24, k_region=48, revert=0.5, blue_adv=20,
                                      mov_weight=0.5, mov_scale=1000), False, 0.0),
    ("+ player ratings", EloParams(k_team=24, k_region=48, revert=0.0, blue_adv=20,
                                   mov_weight=0.5, mov_scale=1000), True, 0.0),
    ("+ individual credit (lane gold)", EloParams(k_team=24, k_region=48, revert=0.0, blue_adv=20,
                                                  mov_weight=0.5, mov_scale=1000, k_ind=4), True, 0.0),
]


@dataclass
class Config:
    data_dir: Path = PACKAGE_DIR / "data"
    # Bump the suffix when the cached columns change.
    cache_path: Path = PACKAGE_DIR / "data" / "games_v6.pkl"
    # Swiss results typed by hand (see results.py); merged with what the match data already has.
    results_path: Path = TOURNAMENT.dir / "swiss_results.csv"
    # Knockout bracket and results typed by hand (see knockouts.py).
    playoff_path: Path = TOURNAMENT.dir / "playoff_results.csv"
    output_dir: Path = REPO_DIR / "output"

    # Forecast uses every game played before the first Swiss match.
    tournament_start: str = TOURNAMENT.start
    # Temporal split on inter-region games: valid_from <= valid < test_from <= test < tournament_start.
    # Validation is long on purpose: shorter windows (2021-23) pick region K values that swing
    # league offsets by 200+ points per event and do worse afterwards.
    valid_from: str = "2018-01-01"
    test_from: str = "2024-01-01"

    # Forecast model: player Elo with margin of victory and individual credit. Settings chosen by
    # grid search on the validation period (`--tune` reruns it, ~2 min).
    # Recency was tested and left off: a half-life decay (365-1095 days), extra weight on playoff
    # games and a fast recent-form Elo all predicted validation games worse, not better.
    # half_life is still available here for anyone who wants the ratings to forget faster.
    params: EloParams = field(default_factory=lambda: EloParams(
        k_team=24, k_region=48, revert=0.25, blue_adv=20, mov_weight=0.5, mov_scale=1000,
        k_ind=4, half_life=0.0, k_playoffs=1.0))
    # revert: the grid's best was 0.0, but 0.25 scored within 0.001 on validation (noise) and
    # stops veterans' old peaks (TheShy, Rookie, 369 at JDG) from inflating their current teams.
    players: bool = True
    # Typical drift of a region offset between international events, 2016-2023 (`--tune`).
    region_sigma: float = 63.9
    # Earlier searches over revert (0-0.5), mov_weight (0-0.75) and mov_scale (1000-5000) settled
    # on the values fixed here; this grid covers the settings still worth moving.
    tune_grid: dict = field(default_factory=lambda: {
        "k_team": [24, 32],
        "k_region": [32, 48],
        "revert": [0.25, 0.5],
        "blue_adv": [20],
        "mov_weight": [0.5],
        "mov_scale": [1000],
        "k_ind": [0, 2, 4, 6],
        "half_life": [0.0, 1095.0, 365.0],
        "k_playoffs": [1.0, 1.5],
    })

    n_simulations: int = 1_000_000
    seed: int = 42
