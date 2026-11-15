"""Swiss Stage series already played (or already drawn), and the standings they lead to.

Two sources, merged:
- Oracle's Elixir: Worlds games between Swiss teams on or after the first Swiss day. Swiss has
  no rematches, so a pair of teams identifies a series. Unfinished Bo3s are left out.
- `swiss_results.csv`, edited by hand: `team_a,team_b,winner` with short names. A row with an
  empty winner is a drawn pairing that has not been played yet. Hand-written rows win over
  Oracle's Elixir for the same pair, which covers results the data has not caught up with.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import ROUND1, TEAMS, TOURNAMENT, Config


@dataclass(frozen=True)
class Series:
    team_a: str
    team_b: str
    winner: str | None  # None: drawn but not played yet

    @property
    def pair(self) -> frozenset:
        return frozenset((self.team_a, self.team_b))


@dataclass
class SwissState:
    names: list[str]
    wins: np.ndarray
    losses: np.ndarray
    played: set = field(default_factory=set)  # (i, j) with i < j
    pending: list = field(default_factory=list)  # drawn, unplayed pairs (i, j)

    def standings(self) -> pd.DataFrame:
        df = pd.DataFrame({"wins": self.wins, "losses": self.losses}, index=self.names)
        df["status"] = np.where(df["wins"] == 3, "advanced", np.where(df["losses"] == 3, "eliminated", "alive"))
        return df.sort_values(["wins", "losses"], ascending=[False, True])


def best_of(wins: int, losses: int) -> int:
    """Swiss rule: series that decide advancement or elimination are Bo3."""
    return 3 if wins == 2 or losses == 2 else 1


def from_games_with_completion(games: pd.DataFrame, cfg: Config, as_of: pd.Timestamp
                               ) -> tuple[list[Series], pd.Timestamp | None]:
    """Finished Swiss series and when the Swiss Stage finished, from match data."""
    short = {tid: name for tid, (name, _) in TEAMS.items()}
    swiss = games[(games["league"] == TOURNAMENT.league) & (games["date"] >= cfg.tournament_start) & (games["date"] < as_of)
                  & games["blue"].isin(short) & games["red"].isin(short)]
    record = {name: [0, 0] for name in short.values()}
    open_series: dict[frozenset, dict[str, int]] = {}  # game wins so far in unfinished series
    out = []
    completed_at = None
    for blue, red, blue_win, date in zip(swiss["blue"], swiss["red"], swiss["blue_win"], swiss["date"]):
        a, b = short[blue], short[red]
        if any(record[t][0] == 3 or record[t][1] == 3 for t in (a, b)):
            continue  # Swiss is over for one of them: this is a knockout game
        pair = frozenset((a, b))
        score = open_series.setdefault(pair, {a: 0, b: 0})
        score[a if blue_win == 1 else b] += 1
        winner = next((t for t, w in score.items() if w == best_of(*record[a]) // 2 + 1), None)
        if winner is None:
            continue  # Bo3 still in progress
        del open_series[pair]
        loser = b if winner == a else a
        out.append(Series(*sorted(pair), winner))
        record[winner][0] += 1
        record[loser][1] += 1
        if all(w == 3 or l == 3 for w, l in record.values()):
            completed_at = date
    return out, completed_at


def from_games(games: pd.DataFrame, cfg: Config, as_of: pd.Timestamp) -> list[Series]:
    """Finished Swiss series found in the match data, in the order they were played."""
    return from_games_with_completion(games, cfg, as_of)[0]


def from_file(path) -> list[Series]:
    if not path.exists():
        return []
    df = pd.read_csv(path, comment="#", dtype=str, skipinitialspace=True).fillna("")
    out = []
    for row in df.itertuples():
        winner = row.winner.strip() or None
        if winner is not None and winner not in (row.team_a, row.team_b):
            raise ValueError(f"{path.name}: winner {winner!r} is not {row.team_a} or {row.team_b}")
        out.append(Series(row.team_a.strip(), row.team_b.strip(), winner))
    return out


def merge(from_data: list[Series], manual: list[Series]) -> list[Series]:
    """Data order first; a hand-written row replaces the data row for its pair."""
    manual_by_pair = {s.pair: s for s in manual}
    merged = [manual_by_pair.pop(s.pair, s) for s in from_data]
    return merged + [s for s in manual if s.pair in manual_by_pair]


def swiss_state(series: list[Series], names: list[str]) -> SwissState:
    """Replay played series in order and check each one is a legal Swiss match."""
    idx = {n: i for i, n in enumerate(names)}
    unknown = {t for s in series for t in (s.team_a, s.team_b)} - set(idx)
    if unknown:
        raise ValueError(f"unknown teams in Swiss results: {sorted(unknown)}")
    n = len(names)
    state = SwissState(names, np.zeros(n, int), np.zeros(n, int))
    round1 = {frozenset(p) for p in ROUND1}
    played_pairs = {s.pair for s in series if s.winner}

    for s in series:
        a, b = idx[s.team_a], idx[s.team_b]
        key = (min(a, b), max(a, b))
        if key in state.played:
            raise ValueError(f"rematch in Swiss results: {s.team_a} vs {s.team_b}")
        if s.winner is None:
            continue
        for t in (a, b):
            if state.wins[t] == 3 or state.losses[t] == 3:
                raise ValueError(f"{names[t]} already finished the Swiss Stage but plays {s.team_a} vs {s.team_b}")
        if (state.wins[a], state.losses[a]) != (state.wins[b], state.losses[b]):
            raise ValueError(f"{s.team_a} and {s.team_b} have different records, so they cannot meet")
        if state.wins[a] + state.losses[a] == 0 and s.pair not in round1:
            raise ValueError(f"{s.team_a} vs {s.team_b} is not a Round 1 pairing")
        state.played.add(key)
        w = idx[s.winner]
        state.wins[w] += 1
        state.losses[b if w == a else a] += 1

    # Drawn, unplayed pairings: what is left of Round 1 plus hand-entered draws.
    drawn = [frozenset(p) for p in ROUND1] + [s.pair for s in series if s.winner is None]
    for pair in dict.fromkeys(drawn):
        if pair in played_pairs:
            continue
        a, b = sorted(idx[t] for t in pair)
        if (state.wins[a], state.losses[a]) != (state.wins[b], state.losses[b]):
            raise ValueError(f"drawn pairing {names[a]} vs {names[b]}: records differ")
        state.pending.append((a, b))
    return state


def load_with_completion(games: pd.DataFrame, cfg: Config, as_of: pd.Timestamp,
                         names: list[str]) -> tuple[SwissState, pd.Timestamp | None]:
    series, completed_at = from_games_with_completion(games, cfg, as_of)
    state = swiss_state(merge(series, from_file(cfg.results_path)), names)
    return state, completed_at


def load(games: pd.DataFrame, cfg: Config, as_of: pd.Timestamp, names: list[str]) -> SwissState:
    return load_with_completion(games, cfg, as_of, names)[0]
