"""Monte Carlo of the Worlds main event: 16-team Swiss Stage, then an 8-team Bo5 bracket.
Each run starts from the Swiss results known so far and simulates only what is left.

Swiss: three wins advance, three losses go home. Teams meet others with the same record and
no rematches. Matches that decide advancement or elimination are Bo3, the rest Bo1.
Knockouts: the two 3-0 teams go to opposite halves and face 3-2 teams; the other quarterfinals
are drawn from the rest, avoiding same-region pairs when possible. This mirrors the draw rules
of recent Worlds but not their exact procedure.
"""
import numpy as np
import pandas as pd

from .model import series_prob
from .ratings import win_prob
from .knockouts import Match as KnockoutMatch
from .results import SwissState, best_of

STAGES = ["advance", "semifinal", "final", "champion"]


def _pair(group: list[int], played: set, rng: np.random.Generator, avoid=None, tries: int = 200) -> list[tuple[int, int]]:
    """Random pairing within a group, avoiding pairs in `played` (and `avoid`) if possible."""
    best = None
    for attempt in range(tries):
        order = list(rng.permutation(group))
        pairs = list(zip(order[::2], order[1::2]))
        bad = sum((min(a, b), max(a, b)) in played for a, b in pairs)
        if avoid is not None:
            bad += sum(avoid(a, b) for a, b in pairs) * 0.5
        if bad == 0:
            return pairs
        if best is None or bad < best[0]:
            best = (bad, pairs)
    return best[1]


def _play(a: int, b: int, best_of: int, P: np.ndarray, rng: np.random.Generator) -> int:
    return a if rng.random() < series_prob(P[a, b], best_of) else b


def simulate_swiss(state: SwissState, P: np.ndarray, rng: np.random.Generator):
    """Play out the rest of the Swiss Stage from `state` (results so far and drawn pairings)."""
    wins, losses = state.wins.copy(), state.losses.copy()
    played = set(state.played)
    pending = list(state.pending)

    def record(a, b, w):
        played.add((min(a, b), max(a, b)))
        loser = b if w == a else a
        wins[w] += 1
        losses[loser] += 1

    while True:
        alive = [t for t in range(len(wins)) if wins[t] < 3 and losses[t] < 3]
        if not alive:
            break
        # Teams that have played fewer series are still owed a match in the current round.
        fewest = min(wins[t] + losses[t] for t in alive)
        groups: dict[tuple[int, int], list[int]] = {}
        for t in alive:
            if wins[t] + losses[t] == fewest:
                groups.setdefault((wins[t], losses[t]), []).append(t)
        for (w, l), group in groups.items():
            drawn = [p for p in pending if p[0] in group and p[1] in group]
            rest = [t for t in group if not any(t in p for p in drawn)]
            for a, b in drawn + _pair(rest, played, rng):
                record(a, b, _play(a, b, best_of(w, l), P, rng))
            pending = [p for p in pending if p not in drawn]
    return wins, losses, played


def simulate_knockout(wins, losses, regions, P, rng, bracket: list[KnockoutMatch] | None = None,
                      names: list[str] | None = None):
    """Returns (semifinalists, finalists, champion)."""
    if bracket:
        if names is None:
            raise ValueError("team names are required to simulate a fixed knockout bracket")
        idx = {name: i for i, name in enumerate(names)}
        by_id = {match.id: match for match in bracket}
        winners = {}
        semifinalists = []
        finalists = []
        for match_id in ("QF1", "QF2", "QF3", "QF4", "SF1", "SF2", "F1"):
            match = by_id[match_id]
            if match.round == "QF":
                a, b = idx[match.team_a], idx[match.team_b]
            else:
                a, b = winners[match.team_a], winners[match.team_b]
            winner = idx[match.winner] if match.winner else _play(a, b, 5, P, rng)
            winners[match_id] = winner
            if match.round == "QF":
                semifinalists.append(winner)
            elif match.round == "SF":
                finalists.append(winner)
        return semifinalists, finalists, winners["F1"]

    qualified = [t for t in range(len(wins)) if wins[t] == 3]
    by_losses = {k: [t for t in qualified if losses[t] == k] for k in (0, 1, 2)}
    top = list(rng.permutation(by_losses[0]))
    rest_pool = by_losses[1] + by_losses[2]
    same_region = lambda a, b: regions[a] == regions[b]

    # Each 3-0 team draws a 3-2 team (same region avoided when there is a choice).
    opponents = []
    pool = list(rng.permutation(by_losses[2]))
    for t in top:
        choices = [o for o in pool if not same_region(t, o)] or pool
        o = choices[0]
        pool.remove(o)
        opponents.append(o)
    remaining = [t for t in rest_pool if t not in opponents]
    other_qfs = _pair(remaining, set(), rng, avoid=same_region)

    halves = [[(top[0], opponents[0])], [(top[1], opponents[1])]]
    for i, qf in enumerate(rng.permutation(len(other_qfs))):
        halves[i % 2].append(other_qfs[qf])

    semis, finalists = [], []
    for half in halves:
        qf_winners = [_play(a, b, 5, P, rng) for a, b in half]
        semis.extend(qf_winners)
        finalists.append(_play(qf_winners[0], qf_winners[1], 5, P, rng))
    champion = _play(finalists[0], finalists[1], 5, P, rng)
    return semis, finalists, champion


def run(regions: list[str], D: np.ndarray, state: SwissState, n_sims: int, seed: int,
        region_sigma: float = 0.0, bracket: list[KnockoutMatch] | None = None) -> pd.DataFrame:
    """D[i, j]: rating difference of team i over team j (calibrated, neutral side).
    Each run draws one error per region from N(0, region_sigma): nobody knows exactly how strong
    each league is this year, and the same error applies to all of that league's teams."""
    rng = np.random.default_rng(seed)
    names = state.names
    n = len(names)
    region_codes = pd.factorize(pd.Series(regions))[0]
    counts = {s: np.zeros(n) for s in STAGES}
    records = np.zeros((n, 6))  # 3-0, 3-1, 3-2, 2-3, 1-3, 0-3
    record_col = {(3, 0): 0, (3, 1): 1, (3, 2): 2, (2, 3): 3, (1, 3): 4, (0, 3): 5}

    for _ in range(n_sims):
        error = rng.normal(0.0, region_sigma, region_codes.max() + 1)[region_codes] if region_sigma else 0.0
        P = win_prob(D + np.subtract.outer(error, error)) if region_sigma else win_prob(D)
        wins, losses, _ = simulate_swiss(state, P, rng)
        for t in range(n):
            records[t, record_col[(wins[t], losses[t])]] += 1
        if bracket:
            semis, finalists, champion = simulate_knockout(wins, losses, regions, P, rng, bracket, names)
        else:
            semis, finalists, champion = simulate_knockout(wins, losses, regions, P, rng)
        counts["advance"] += wins == 3
        counts["semifinal"][semis] += 1
        counts["final"][finalists] += 1
        counts["champion"][champion] += 1

    out = pd.DataFrame({s: counts[s] / n_sims for s in STAGES}, index=names)
    for col, label in enumerate(["p_3-0", "p_3-1", "p_3-2", "p_2-3", "p_1-3", "p_0-3"]):
        out[label] = records[:, col] / n_sims
    out.insert(0, "region", regions)
    return out.sort_values(["champion", "final", "advance"], ascending=False)
