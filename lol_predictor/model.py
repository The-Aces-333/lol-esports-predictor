"""Parameter search, calibration, region uncertainty and series probabilities."""
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from . import meta
from .config import INTERNATIONAL_EVENTS, LINEUP_OVERRIDES, TEAMS, TOP_LEAGUES, Config
from .data import POSITIONS, latest_player_ids
from .evaluate import log_loss
from .ratings import EloParams, EloRun, EloState, run_elo, win_prob

LOGIT_PER_POINT = np.log(10) / 400  # rating points -> logit units


@dataclass
class FittedModel:
    params: EloParams
    players: bool
    calibration: float  # multiplies the rating difference before the logistic
    meta_coef: float  # rating points per unit of meta-fit difference
    region_sigma: float  # how far a region offset may be from its true value, in rating points
    state: EloState
    team_meta: dict[str, float]  # team id -> meta fit of its last line-up today

    def strength(self, team_id: str) -> float:
        return self.state.strength(team_id)

    def diff(self, team_a: str, team_b: str) -> float:
        """Calibrated rating-point edge of A over B on a neutral side: Elo plus meta fit."""
        meta_gap = np.nan_to_num(self.team_meta.get(team_a, np.nan) - self.team_meta.get(team_b, np.nan))
        return self.calibration * (self.strength(team_a) - self.strength(team_b)) + self.meta_coef * meta_gap

    def map_prob(self, team_a: str, team_b: str) -> float:
        """Probability that A wins one game on a neutral side (blue bonus averaged out),
        averaged over the uncertainty of both region offsets."""
        same_region = self.state.team_region.get(team_a) == self.state.team_region.get(team_b)
        return float(win_prob(self.diff(team_a, team_b) * self.shrink(0.0 if same_region else self.region_sigma)))

    def shrink(self, sigma: float) -> float:
        """Logistic-normal approximation: E[sigmoid(x + e)] ~ sigmoid(x / sqrt(1 + pi v / 8)),
        with e the difference of two independent region errors."""
        var = 2 * (sigma * self.calibration * LOGIT_PER_POINT) ** 2
        return 1 / np.sqrt(1 + np.pi * var / 8)


def is_international(games: pd.DataFrame) -> pd.Series:
    """Top-level inter-region games: the ones that decide how strong each league is."""
    return games["inter_region"] & games["league"].isin(INTERNATIONAL_EVENTS)


def is_top_domestic(games: pd.DataFrame) -> pd.Series:
    return ~games["inter_region"] & games["league"].isin(TOP_LEAGUES)


def split_masks(games: pd.DataFrame, cfg: Config) -> dict[str, np.ndarray]:
    """Validation and test games, each split into international and top-league domestic."""
    intl = is_international(games).to_numpy()
    dom = is_top_domestic(games).to_numpy()
    date = games["date"]
    valid = ((date >= cfg.valid_from) & (date < cfg.test_from)).to_numpy()
    test = ((date >= cfg.test_from) & (date < cfg.tournament_start)).to_numpy()
    return {"valid_intl": valid & intl, "valid_dom": valid & dom, "test_intl": test & intl, "test_dom": test & dom}


def tuning_loss(y: np.ndarray, p: np.ndarray, masks: dict[str, np.ndarray]) -> float:
    """Mean of international and domestic log loss. International games alone are few (~1,300)
    and favour settings that do worse on later tournaments; domestic games anchor team ratings."""
    return (log_loss(y[masks["valid_intl"]], p[masks["valid_intl"]])
            + log_loss(y[masks["valid_dom"]], p[masks["valid_dom"]])) / 2


def fit_calibration(diffs: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda s: log_loss(y, win_prob(s * diffs)), bounds=(0.2, 3.0), method="bounded")
    return float(res.x)


def grid_search(games: pd.DataFrame, cfg: Config, grid: dict, players: bool) -> pd.DataFrame:
    """Score every Elo setting on validation games. The Elo walk reads each game before
    updating on it, so running it over the full history leaks nothing into the score."""
    masks = split_masks(games, cfg)
    y = games["blue_win"].to_numpy()
    rows = []
    for values in itertools.product(*grid.values()):
        params = EloParams(**dict(zip(grid.keys(), values)))
        run, _ = run_elo(games, params, players=players)
        rows.append({**params.__dict__, "valid_loss": tuning_loss(y, win_prob(run.diff), masks)})
    return pd.DataFrame(rows).sort_values("valid_loss").reset_index(drop=True)


def region_drift(games: pd.DataFrame, cfg: Config, params: EloParams, players: bool) -> float:
    """Typical change of a region's offset from one Worlds or MSI to the next, before the test
    period. It measures how wrong today's offset can be about the next event."""
    starts = (games[games["league"].isin(["WLDs", "MSI"]) & games["inter_region"]]
              .groupby([games["date"].dt.year, "league"])["date"].min().sort_values())
    starts = starts[(starts >= "2016-01-01") & (starts < cfg.test_from)].tolist() + [pd.Timestamp(cfg.test_from)]
    regions = ["LCK", "LPL", "LEC", "LCS", "LCP", "CBLOL", "VCS"]
    snaps = []
    for day in starts:
        _, state = run_elo(games[games["date"] < day], params, players=players)
        snaps.append([state.region.get(r, np.nan) for r in regions])
    change = pd.DataFrame(snaps, columns=regions).diff().iloc[1:]
    # Offsets only matter relative to each other: centre each change on the regions' mean.
    centred = change.sub(change.mean(axis=1), axis=0)
    return float(np.sqrt(np.nanmean(centred.to_numpy() ** 2)))


def fit_with_meta(diffs: np.ndarray, meta_gap: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic fit of the result on the Elo difference and the meta-fit difference.
    Returns (calibration, meta coefficient in rating points)."""
    X = np.c_[diffs * LOGIT_PER_POINT, np.nan_to_num(meta_gap)]
    lr = LogisticRegression(C=1e6, fit_intercept=False).fit(X, y)
    return float(lr.coef_[0, 0]), float(lr.coef_[0, 1] / LOGIT_PER_POINT)


def fit(games: pd.DataFrame, cfg: Config, params: EloParams, as_of: pd.Timestamp, players: bool,
        region_sigma: float) -> tuple[FittedModel, EloRun, np.ndarray]:
    """Calibrate on validation international games, then rate every team with all games
    before `as_of` (Worlds games included once played). Returns the model, the pre-game
    differences over the whole history and the per-game meta-fit differences."""
    run, _ = run_elo(games, params, players=players)
    meta_gap, _ = meta.walk(games)
    valid = split_masks(games, cfg)["valid_intl"]
    y = games["blue_win"].to_numpy()
    scale, meta_coef = fit_with_meta(run.diff[valid], meta_gap[valid], y[valid])
    history = games[games["date"] < as_of]
    _, state = run_elo(history, params, players=players)
    if players:
        apply_lineup_overrides(state, history, LINEUP_OVERRIDES)
    _, tracker = meta.walk(history)
    team_meta = meta.current_fit(tracker, as_of, state.lineup) if players else {}
    return FittedModel(params, players, scale, meta_coef, region_sigma, state, team_meta), run, meta_gap


def apply_lineup_overrides(state: EloState, games: pd.DataFrame, overrides: dict) -> None:
    """Swap players into teams' last line-ups by name (see LINEUP_OVERRIDES in config.py)."""
    ids_by_name = latest_player_ids(games)
    team_ids = {short: tid for tid, (short, _) in TEAMS.items()}
    for short, changes in overrides.items():
        lineup = list(state.lineup[team_ids[short]])
        for role, change in changes.items():
            name, vs_replaced = change if isinstance(change, tuple) else (change, None)
            if name.lower() not in ids_by_name:
                raise ValueError(f"LINEUP_OVERRIDES: no player called {name!r} in the data")
            slot = POSITIONS.index(role)
            replaced, newcomer = lineup[slot], ids_by_name[name.lower()]
            if vs_replaced is not None:
                state.rating[newcomer] = state.rating.get(replaced, 0.0) + vs_replaced
            lineup[slot] = newcomer
        state.lineup[team_ids[short]] = tuple(lineup)


def game_probs(model: FittedModel, run: EloRun, meta_gap: np.ndarray, inter_region: np.ndarray) -> np.ndarray:
    """Per-game blue-side probabilities over the history, with meta fit and region uncertainty
    on inter-region games, as the forecast uses them."""
    shrink = np.where(inter_region, model.shrink(model.region_sigma), 1.0)
    return win_prob((model.calibration * run.diff + model.meta_coef * np.nan_to_num(meta_gap)) * shrink)


def series_prob(p: float | np.ndarray, best_of: int) -> float | np.ndarray:
    """Win probability of a best-of-N series from a per-game probability (games independent)."""
    if best_of == 1:
        return p
    if best_of == 3:
        return p * p * (3 - 2 * p)
    if best_of == 5:
        return p ** 3 * (10 - 15 * p + 6 * p * p)
    raise ValueError(best_of)
