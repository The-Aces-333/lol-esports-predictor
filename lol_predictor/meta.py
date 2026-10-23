"""How well each line-up's champion pools fit the current meta, read before every game.

- Meta: each champion's presence (picked or banned) in the pro games of the last `window_days`.
- A player's pool: the champions of their last `pool_games` games.
- Meta fit of a player: presence of their pool's champions, weighted by how often they played
  each one. A player whose pool is full of what everyone picks and bans now scores high.
- A game's feature: blue line-up's mean meta fit minus red's.

Everything is computed in date order from games strictly before the one being scored.
Window and pool size were chosen on the validation period (60 days, 30 games).
"""
from collections import Counter, deque

import numpy as np
import pandas as pd

WINDOW_DAYS = 60
POOL_GAMES = 30
MIN_WINDOW_GAMES = 50  # fewer games than this in the window and the meta is unknown


class MetaTracker:
    def __init__(self, window_days: int = WINDOW_DAYS, pool_games: int = POOL_GAMES):
        self.window_days, self.pool_games = window_days, pool_games
        self.present: Counter = Counter()  # champion -> games in window where it was picked or banned
        self.window: deque = deque()  # (day, set of champions)
        self.pools: dict[str, deque] = {}
        self.pool_counts: dict[str, Counter] = {}

    def advance_to(self, day: int) -> None:
        while self.window and self.window[0][0] < day - self.window_days:
            for c in self.window.popleft()[1]:
                self.present[c] -= 1

    def lineup_fit(self, lineup) -> float:
        """Mean meta fit of the known players in a line-up (NaN if the meta or pools are unknown)."""
        n_window = len(self.window)
        if n_window < MIN_WINDOW_GAMES:
            return np.nan
        vals = []
        for pid in lineup:
            counts = self.pool_counts.get(pid)
            if counts:
                total = sum(counts.values())
                vals.append(sum(k * self.present[c] for c, k in counts.items()) / (total * n_window))
        return float(np.mean(vals)) if vals else np.nan

    def add_game(self, day: int, lineups, champs, bans) -> None:
        seen = {c for side in champs for c in side if isinstance(c, str)} | {b for b in bans if isinstance(b, str)}
        self.window.append((day, seen))
        for c in seen:
            self.present[c] += 1
        for lineup, side_champs in zip(lineups, champs):
            for pid, champ in zip(lineup, side_champs):
                if pid is None or not isinstance(champ, str):
                    continue
                pool = self.pools.setdefault(pid, deque())
                counts = self.pool_counts.setdefault(pid, Counter())
                pool.append(champ)
                counts[champ] += 1
                if len(pool) > self.pool_games:
                    old = pool.popleft()
                    counts[old] -= 1
                    if not counts[old]:
                        del counts[old]


def _days(dates: pd.Series) -> list[int]:
    return dates.to_numpy().astype("datetime64[D]").astype(np.int64).tolist()


def walk(games: pd.DataFrame, window_days: int = WINDOW_DAYS, pool_games: int = POOL_GAMES):
    """Per-game meta-fit difference (blue minus red, NaN when unknown) and the final tracker."""
    tracker = MetaTracker(window_days, pool_games)
    out = np.full(len(games), np.nan)
    rows = zip(_days(games["date"]), games["blue_players"], games["red_players"], games["blue_champs"],
               games["red_champs"], games["bans"])
    for i, (day, bp, rp, bc, rc, bans) in enumerate(rows):
        tracker.advance_to(day)
        out[i] = tracker.lineup_fit(bp) - tracker.lineup_fit(rp)
        tracker.add_game(day, (bp, rp), (bc, rc), bans)
    return out, tracker


def current_fit(tracker: MetaTracker, as_of: pd.Timestamp, lineups: dict[str, tuple]) -> dict[str, float]:
    """Each team's meta fit on `as_of`, from its last line-up."""
    tracker.advance_to(int(np.datetime64(as_of.date(), "D").astype(np.int64)))
    return {team: tracker.lineup_fit(lu) for team, lu in lineups.items()}
