"""Game-level Elo with a strength offset per region.

A side's strength is its own rating plus its region's offset. Domestic games only move the
side's ratings, since both sides share the offset. Inter-region games also move the two
offsets, which is how the model learns that one league is stronger than another. At the start
of each year ratings shrink towards the region mean, which absorbs roster changes in part.

Two flavours share this code:
- team Elo: one rating per team;
- player Elo: one rating per player, and a side's rating is the mean of its five players.
  A transfer or a substitute changes the side's strength on the day it happens.

Margin of victory: the update target blends the result with how far ahead the winner was at
15 minutes, `(1 - w) * result + w * sigmoid(gold_lead_15 / scale)`. A stomp then moves ratings
more than a comeback. Predictions are still plain win probabilities.

Individual credit (player Elo): on top of the shared team update, each player moves by
`k_ind * (z - mean z of their team)`, where z is their gold lead at 15 minutes over their lane
opponent, scaled by role. Winning your lane while your team loses still earns you something;
the team's mean rating moves exactly as before, so only the split between teammates changes.

Recency: ratings decay towards the region mean with a half-life in days since the rating last
changed, and domestic playoff games count `k_playoffs` times as much as regular games.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

SCALE = 400.0


@dataclass(frozen=True)
class EloParams:
    k_team: float = 16
    k_region: float = 32
    revert: float = 0.5
    blue_adv: float = 20
    mov_weight: float = 0.0
    mov_scale: float = 3000.0
    k_ind: float = 0.0  # rating points per role-scaled unit of lane gold lead (player Elo only)
    half_life: float = 0.0  # days; 0 turns decay off
    k_playoffs: float = 1.0


# Spread of each role's gold lead at 15 minutes over the lane opponent (top, jng, mid, bot, sup),
# across all data. Only used to put the roles on one scale.
ROLE_GD15_STD = (1064.0, 907.0, 917.0, 1147.0, 609.0)


@dataclass
class EloState:
    rating: dict[str, float]  # team id or player id -> rating
    region: dict[str, float]
    team_region: dict[str, str]
    last_played: dict[str, pd.Timestamp]
    lineup: dict[str, tuple]  # team id -> last line-up (player Elo only)

    def strength(self, team_id: str) -> float:
        """Rating of the team's last line-up (or of the team) plus its region offset."""
        if self.lineup:
            # A player never seen before starts at the region mean (0), as in the Elo walk.
            known = [self.rating.get(p, 0.0) for p in self.lineup.get(team_id, ()) if p is not None]
            own = float(np.mean(known)) if known else 0.0
        else:
            own = self.rating.get(team_id, 0.0)
        return own + self.region_offset(team_id)

    def region_offset(self, team_id: str) -> float:
        return self.region.get(self.team_region.get(team_id, ""), 0.0)


@dataclass
class EloRun:
    """Pre-game rating differences (blue minus red), read before each game's result."""
    own: np.ndarray  # team or line-up ratings
    region: np.ndarray  # region offsets
    adv: float  # blue-side bonus
    lane_diff: np.ndarray | None = None  # (games, 5): blue player minus red player, by role

    @property
    def diff(self) -> np.ndarray:
        return self.own + self.region + self.adv


def win_prob(diff: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + 10.0 ** (-np.asarray(diff) / SCALE))


def _targets(games: pd.DataFrame, params: EloParams) -> np.ndarray:
    result = games["blue_win"].to_numpy(dtype=float)
    if params.mov_weight == 0:
        return result
    gd = games["gd15"].to_numpy(dtype=float)
    dominance = 1.0 / (1.0 + np.exp(-gd / params.mov_scale))
    blended = (1 - params.mov_weight) * result + params.mov_weight * dominance
    return np.where(np.isnan(gd), result, blended)


def run_elo(games: pd.DataFrame, params: EloParams, players: bool = False) -> tuple[EloRun, EloState]:
    """Walk the games in date order and return pre-game differences and the final state."""
    n = len(games)
    if players:
        lineups = list(games["blue_players"]) + list(games["red_players"])
        flat = pd.Series([p for lu in lineups for p in lu])
        codes, ids = pd.factorize(flat, use_na_sentinel=True)
        members = codes.reshape(2 * n, -1)  # -1 marks an unknown player
    else:
        codes, ids = pd.factorize(pd.concat([games["blue"], games["red"]]))
        members = codes.reshape(2 * n, 1)
    blue_m, red_m = members[:n], members[n:]
    region_codes, region_names = pd.factorize(pd.concat([games["blue_region"], games["red_region"]]))
    blue_reg, red_reg = region_codes[:n], region_codes[n:]
    years = games["date"].dt.year.to_numpy()
    targets = _targets(games, params)

    # Plain Python lists: this loop runs ~100k times and numpy is slow on 5-element arrays.
    width = blue_m.shape[1]
    if players and params.k_ind:
        stds = np.array(ROLE_GD15_STD)
        z_blue = np.clip(np.array([[np.nan if v is None else v for v in t] for t in games["blue_gd15"]],
                                  dtype=float) / stds, -3, 3)
        z_red = np.clip(np.array([[np.nan if v is None else v for v in t] for t in games["red_gd15"]],
                                 dtype=float) / stds, -3, 3)
    else:
        z_blue = z_red = np.full((n, width), np.nan)
    blue_l = [[(int(t), z) for t, z in zip(row, zr) if t >= 0] for row, zr in zip(blue_m.tolist(), z_blue.tolist())]
    red_l = [[(int(t), z) for t, z in zip(row, zr) if t >= 0] for row, zr in zip(red_m.tolist(), z_red.tolist())]
    blue_reg, red_reg = blue_reg.tolist(), red_reg.tolist()
    years_l, targets = years.tolist(), targets.tolist()
    days = (games["date"].to_numpy().astype("datetime64[s]").astype(np.int64) / 86400.0).tolist()
    mult = np.where(games["playoffs"].to_numpy() == 1, params.k_playoffs, 1.0).tolist()         if "playoffs" in games else [1.0] * n
    rating = [0.0] * len(ids)
    region = [0.0] * len(region_names)
    seen_year = [-1] * len(ids)
    last_day = [0.0] * len(ids)
    own = [0.0] * n
    reg = [0.0] * n
    lane = np.full((n, width), np.nan) if players else None
    k_t, k_r, keep, adv = params.k_team, params.k_region, 1.0 - params.revert, params.blue_adv
    k_ind, hl = params.k_ind, params.half_life

    def touch(t, y, d):
        """Apply the yearly shrink and the daily decay owed since this rating last moved."""
        if seen_year[t] != y:
            if seen_year[t] >= 0:
                rating[t] *= keep ** (y - seen_year[t])
            seen_year[t] = y
        if hl and last_day[t]:
            rating[t] *= 0.5 ** ((d - last_day[t]) / hl)
        last_day[t] = d

    for i in range(n):
        b, r, rb, rr, y, d = blue_l[i], red_l[i], blue_reg[i], red_reg[i], years_l[i], days[i]
        for t, _ in b + r:
            touch(t, y, d)
        rb_own = sum(rating[t] for t, _ in b) / len(b) if b else 0.0
        rr_own = sum(rating[t] for t, _ in r) / len(r) if r else 0.0
        if lane is not None and len(b) == width and len(r) == width:
            lane[i] = [rating[tb] - rating[tr] for (tb, _), (tr, _) in zip(b, r)]
        o = rb_own - rr_own
        g = region[rb] - region[rr]
        own[i], reg[i] = o, g
        step = targets[i] - 1.0 / (1.0 + 10.0 ** (-(o + g + adv) / SCALE))
        k_game = k_t * mult[i] if rb == rr else k_t
        for side, sign in ((b, 1.0), (r, -1.0)):
            for t, _ in side:
                rating[t] += sign * k_game * step
            if k_ind:
                zs = [z for _, z in side if z == z]  # z == z drops NaN
                if len(zs) >= 2:
                    mean_z = sum(zs) / len(zs)
                    for t, z in side:
                        if z == z:
                            rating[t] += k_ind * (z - mean_z)
        if rb != rr:
            region[rb] += k_r * step
            region[rr] -= k_r * step

    # Bring every rating to the end of the history so idle ones are comparable.
    last_year = years.max() if n else 0
    end_day = days[-1] if n else 0.0
    seen = np.array(seen_year)
    rating = np.array(rating) * keep ** np.clip(last_year - seen, 0, None)
    if hl:
        rating = rating * 0.5 ** ((end_day - np.array(last_day)) / hl)
    own, reg = np.array(own), np.array(reg)

    last_rows = pd.DataFrame({
        "team": np.concatenate([games["blue"], games["red"]]),
        "region": np.concatenate([games["blue_region"], games["red_region"]]),
        "date": np.concatenate([games["date"], games["date"]]),
        "lineup": lineups if players else None,
    }).sort_values("date", kind="stable").groupby("team").last()
    state = EloState(
        rating=dict(zip(ids, rating)),
        region=dict(zip(region_names, region)),
        team_region=last_rows["region"].to_dict(),
        last_played=last_rows["date"].to_dict(),
        lineup=last_rows["lineup"].to_dict() if players else {},
    )
    return EloRun(own, reg, params.blue_adv, lane), state
