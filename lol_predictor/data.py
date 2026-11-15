from collections import Counter
from pathlib import Path

import pandas as pd

from .config import INTERNATIONAL_EVENTS, PCS_TO_LCP_UNTIL, REGION_ALIASES, Config

COLUMNS = ["gameid", "league", "date", "playoffs", "side", "position", "teamname", "teamid", "result",
           "playerid", "playername", "golddiffat15", "champion", "ban1", "ban2", "ban3", "ban4", "ban5"]
BANS = ["ban1", "ban2", "ban3", "ban4", "ban5"]
POSITIONS = ["top", "jng", "mid", "bot", "sup"]


def _oracle_csv_files(cfg: Config) -> list[Path]:
    return sorted(cfg.data_dir.glob("*_LoL_esports_match_data_from_OraclesElixir*.csv"))


def region_of(league: str, year: int) -> str:
    if league == "PCS" and year <= PCS_TO_LCP_UNTIL:
        return "LCP"
    return REGION_ALIASES.get(league, league)


def _read_rows(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Team rows and player rows of every CSV."""
    files = _oracle_csv_files(cfg)
    if not files:
        raise FileNotFoundError(f"No Oracle's Elixir CSVs in {cfg.data_dir}")
    frames = [pd.read_csv(f, usecols=COLUMNS, low_memory=False, encoding_errors="replace") for f in files]
    rows = pd.concat(frames, ignore_index=True)
    is_team = rows["position"] == "team"
    teams, players = rows[is_team].copy(), rows[rows["position"].isin(POSITIONS)].copy()
    # A few rows have no id; fall back to the name so the team or player is still tracked.
    teams["teamid"] = teams["teamid"].fillna("name:" + teams["teamname"].astype(str))
    teams["date"] = pd.to_datetime(teams["date"])
    players["playerid"] = players["playerid"].fillna("name:" + players["playername"].astype(str))
    players.loc[players["playername"].isna() & players["playerid"].eq("name:nan"), "playerid"] = None
    return teams, players


def _lineups(players: pd.DataFrame, value: str) -> pd.DataFrame:
    """Per game and side, the five player ids (or names) in role order (None where unknown)."""
    players = players.drop_duplicates(["gameid", "side", "position"])
    wide = players.pivot(index=["gameid", "side"], columns="position", values=value)
    wide = wide.reindex(columns=POSITIONS)
    wide = wide.astype(object).where(wide.notna(), None)
    return pd.Series([tuple(r) for r in wide.to_numpy()], index=wide.index, name="lineup").unstack("side")


def _to_games(rows: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """One row per game: blue team, red team, whether blue won, blue's gold lead at 15 minutes,
    both line-ups, and each player's gold lead at 15 over their lane opponent."""
    rows = rows.drop_duplicates(["gameid", "side"])
    blue = rows[rows["side"] == "Blue"].set_index("gameid")
    red = rows[rows["side"] == "Red"].set_index("gameid")
    common = blue.index.intersection(red.index)
    blue, red = blue.loc[common], red.loc[common]
    games = pd.DataFrame({
        "gameid": common,
        "date": blue["date"].values,
        "league": blue["league"].values,
        "blue": blue["teamid"].values,
        "red": red["teamid"].values,
        "blue_name": blue["teamname"].values,
        "red_name": red["teamname"].values,
        "blue_win": blue["result"].astype(int).values,
        "red_win": red["result"].astype(int).values,
        "gd15": blue["golddiffat15"].values,
        "playoffs": blue["playoffs"].fillna(0).astype(int).values,
        # Both teams' bans together: what the game's ten bans say about the meta.
        "bans": [tuple(b for b in (*bb, *rb) if isinstance(b, str))
                 for bb, rb in zip(blue[BANS].to_numpy().tolist(), red[BANS].to_numpy().tolist())],
    })
    players = players[players["gameid"].isin(common)]
    empty = (None,) * len(POSITIONS)
    for value, suffix in (("playerid", "players"), ("playername", "player_names"), ("golddiffat15", "gd15"), ("champion", "champs")):
        lineups = _lineups(players, value)
        for side in ("Blue", "Red"):
            found = lineups[side].reindex(games["gameid"])
            games[f"{side.lower()}_{suffix}"] = [lu if isinstance(lu, tuple) else empty for lu in found]
    games = games[(games["blue"] != games["red"]) & (games["blue_win"] + games["red_win"] == 1)]
    return games.drop(columns="red_win").sort_values(["date", "gameid"]).reset_index(drop=True)


def _home_regions(games: pd.DataFrame) -> pd.DataFrame:
    """Home region of each team per calendar year: its most played non-international league."""
    games = games.copy()
    games["year"] = games["date"].dt.year
    domestic = games[~games["league"].isin(INTERNATIONAL_EVENTS)]
    counts: dict[tuple[str, int], Counter] = {}
    for col in ("blue", "red"):
        for (team, year), leagues in domestic.groupby([col, "year"])["league"]:
            counts.setdefault((team, year), Counter()).update(leagues)
    home = {key: region_of(c.most_common(1)[0][0], key[1]) for key, c in counts.items()}

    def lookup(team, year, league):
        # Teams seen only at international events (rare) are placed in that event's "region".
        return home.get((team, year)) or home.get((team, year - 1)) or region_of(league, year)

    games["blue_region"] = [lookup(t, y, l) for t, y, l in zip(games["blue"], games["year"], games["league"])]
    games["red_region"] = [lookup(t, y, l) for t, y, l in zip(games["red"], games["year"], games["league"])]
    games["inter_region"] = games["blue_region"] != games["red_region"]
    return games


def _player_appearances(games: pd.DataFrame) -> pd.DataFrame:
    """One row per player per game: id, name and date, oldest first."""
    frames = [pd.DataFrame({"pid": games[f"{side}_players"].str[i], "name": games[f"{side}_player_names"].str[i],
                            "date": games["date"]})
              for side in ("blue", "red") for i in range(len(POSITIONS))]
    return pd.concat(frames).dropna().sort_values("date", kind="stable")


def latest_player_ids(games: pd.DataFrame) -> dict[str, str]:
    """Lower-case player name -> id of the most recent player with that name."""
    rows = _player_appearances(games)
    return dict(zip(rows["name"].str.lower(), rows["pid"]))


def latest_player_names(games: pd.DataFrame) -> dict[str, str]:
    """Player id -> the name they used in their most recent game."""
    rows = _player_appearances(games)
    return dict(zip(rows["pid"], rows["name"]))


def load_games(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    newest_csv = max(f.stat().st_mtime for f in cfg.data_dir.glob("*.csv"))
    if not refresh and cfg.cache_path.exists() and cfg.cache_path.stat().st_mtime > newest_csv:
        return pd.read_pickle(cfg.cache_path)
    games = _home_regions(_to_games(*_read_rows(cfg)))
    validate(games)
    games.to_pickle(cfg.cache_path)
    return games


def validate(games: pd.DataFrame) -> None:
    assert games["gameid"].is_unique, "duplicate games"
    assert games["blue_win"].isin([0, 1]).all()
    assert games["date"].is_monotonic_increasing
    assert (games["blue"] != games["red"]).all()
