"""The 8-team knockout bracket: quarterfinal pairings from playoff_results.csv once drawn,
results from Oracle's Elixir or the same CSV."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import TEAMS, TOURNAMENT
from .model import series_prob


# Match -> (round, slot a, slot b). Quarterfinal slots are the teams written in the CSV.
MATCHES = {
    "QF1": ("QF", None, None),
    "QF2": ("QF", None, None),
    "QF3": ("QF", None, None),
    "QF4": ("QF", None, None),
    "SF1": ("SF", "QF1", "QF2"),
    "SF2": ("SF", "QF3", "QF4"),
    "F1": ("F", "SF1", "SF2"),
}


@dataclass(frozen=True)
class Match:
    id: str
    round: str
    team_a: str
    team_b: str
    winner: str | None


def from_games(games: pd.DataFrame, matches: list[Match],
               swiss_completed_at: pd.Timestamp | None) -> dict[str, str]:
    """Find completed Bo5 knockout results in Oracle's Elixir after the Swiss Stage."""
    if swiss_completed_at is None:
        return {}
    short = {team_id: name for team_id, (name, _) in TEAMS.items()}
    qf_teams = {team for match in matches if match.round == "QF"
                for team in (match.team_a, match.team_b)}
    data = games[(games["league"] == TOURNAMENT.league) & (games["date"] > swiss_completed_at)
                 & games["blue"].isin(short) & games["red"].isin(short)].sort_values(["date", "gameid"])
    qf_ids = {frozenset((match.team_a, match.team_b)): match.id
              for match in matches if match.round == "QF"}
    scores: dict[str, dict[str, int]] = {}
    winners: dict[str, str] = {}

    def match_id(a: str, b: str) -> str | None:
        pair = frozenset((a, b))
        if pair in qf_ids:
            return qf_ids[pair]
        for match_id, sources in (("SF1", ("QF1", "QF2")), ("SF2", ("QF3", "QF4")),
                                  ("F1", ("SF1", "SF2"))):
            if all(source in winners for source in sources):
                participants = frozenset(winners[source] for source in sources)
                if pair == participants:
                    return match_id
        return None

    for blue_id, red_id, blue_win in zip(data["blue"], data["red"], data["blue_win"]):
        blue, red = short[blue_id], short[red_id]
        if blue not in qf_teams or red not in qf_teams:
            continue
        current = match_id(blue, red)
        if current is None or current in winners:
            continue
        score = scores.setdefault(current, {})
        winner = blue if blue_win else red
        score[winner] = score.get(winner, 0) + 1
        if score[winner] == 3:
            winners[current] = winner
    return winners


def load(path: Path, names: list[str], qualified: set[str], games: pd.DataFrame | None = None,
         swiss_completed_at: pd.Timestamp | None = None) -> list[Match]:
    if not path.exists():
        return []
    df = pd.read_csv(path, comment="#", dtype=str).fillna("")
    required = {"round", "match", "team_a", "team_b", "winner"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name}: expected columns {', '.join(sorted(required))}")

    rows = {}
    for row in df.itertuples(index=False):
        match_id = row.match.strip()
        if match_id in rows:
            raise ValueError(f"{path.name}: duplicate match {match_id!r}")
        rows[match_id] = (row.round.strip().upper(), row.team_a.strip(), row.team_b.strip(),
                          row.winner.strip() or None)
    if set(rows) != set(MATCHES):
        missing, extra = set(MATCHES) - set(rows), set(rows) - set(MATCHES)
        raise ValueError(f"{path.name}: matches must be QF1-QF4, SF1-SF2 and F1 "
                         f"(missing: {sorted(missing)}, unknown: {sorted(extra)})")

    if not any(rows[f"QF{i}"][1] or rows[f"QF{i}"][2] for i in range(1, 5)):
        return []  # quarterfinals not drawn yet: the simulation draws them

    matches = {}
    for match_id, (expected_round, expected_a, expected_b) in MATCHES.items():
        round_name, team_a, team_b, winner = rows[match_id]
        if expected_a is None:
            expected_a, expected_b = team_a, team_b
        if round_name != expected_round or (team_a, team_b) != (expected_a, expected_b):
            raise ValueError(f"{path.name}: {match_id} must be "
                             f"{expected_round},{match_id},{expected_a},{expected_b},winner")
        matches[match_id] = Match(match_id, round_name, team_a, team_b, winner)

    data_winners = from_games(games, list(matches.values()), swiss_completed_at) if games is not None else {}
    for match_id, match in matches.items():
        winner = match.winner or data_winners.get(match_id)
        if match_id.startswith("QF") and winner is not None and winner not in (match.team_a, match.team_b):
            raise ValueError(f"{path.name}: {winner} is not in {match_id}")
        matches[match_id] = Match(match_id, match.round, match.team_a, match.team_b, winner)

    qf_teams = [matches[f"QF{i}"].team_a for i in range(1, 5)] + [
        matches[f"QF{i}"].team_b for i in range(1, 5)
    ]
    unknown = set(qf_teams) - set(names)
    if unknown:
        raise ValueError(f"{path.name}: unknown teams: {sorted(unknown)}")
    if len(set(qf_teams)) != 8:
        raise ValueError(f"{path.name}: quarterfinals must contain eight different teams")
    if set(qf_teams) != qualified:
        raise ValueError(f"{path.name}: quarterfinal teams must match the Swiss qualifiers "
                         f"(expected {sorted(qualified)})")

    for match_id, source_ids in (("SF1", ("QF1", "QF2")), ("SF2", ("QF3", "QF4")),
                                 ("F1", ("SF1", "SF2"))):
        winner = matches[match_id].winner
        if winner is None:
            continue
        if any(matches[source].winner is None for source in source_ids):
            raise ValueError(f"{path.name}: record both previous-round winners before {match_id}")
        participants = {matches[source].winner for source in source_ids}
        if winner not in participants:
            raise ValueError(f"{path.name}: {winner} did not reach {match_id}")

    return [matches[match_id] for match_id in MATCHES]


def report_matches(matches: list[Match], names: list[str], probabilities) -> list[dict]:
    """Resolve known participants for the report; unresolved slots show their source match."""
    idx = {name: i for i, name in enumerate(names)}
    winners = {match.id: match.winner for match in matches if match.winner}
    out = []
    for match in matches:
        if match.round == "QF":
            team_a, team_b = match.team_a, match.team_b
        else:
            team_a = winners.get(match.team_a, f"Ganador {match.team_a}")
            team_b = winners.get(match.team_b, f"Ganador {match.team_b}")
        p_a = None
        if team_a in idx and team_b in idx:
            p_a = float(series_prob(probabilities[idx[team_a], idx[team_b]], 5))
        out.append({"id": match.id, "round": match.round, "a": team_a, "b": team_b,
                    "winner": match.winner, "p": p_a})
    return out
