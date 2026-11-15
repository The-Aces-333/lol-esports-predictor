from itertools import product

import numpy as np
import pandas as pd
import pytest

from lol_predictor import knockouts, results, simulate
from lol_predictor.config import ROUND1, TEAMS, Config
from lol_predictor.data import _oracle_csv_files
from lol_predictor.results import Series
from lol_predictor.knockouts import Match as KnockoutMatch
from lol_predictor.model import series_prob
from lol_predictor.ratings import EloParams, run_elo, win_prob

NAMES = [v[0] for v in TEAMS.values()]
REGIONS = [v[1] for v in TEAMS.values()]


def toy_games(n=400, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"t{i}" for i in range(8)]
    regions = {t: "A" if i < 4 else "B" for i, t in enumerate(teams)}
    lineup = {t: tuple(f"{t}p{k}" for k in range(5)) for t in teams}
    rows = []
    for i in range(n):
        b, r = rng.choice(teams, 2, replace=False)
        rows.append({"gameid": f"g{i}", "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
                     "league": "L", "blue": b, "red": r, "blue_region": regions[b], "red_region": regions[r],
                     "blue_win": int(rng.random() < 0.5), "gd15": rng.normal(0, 2000),
                     "blue_players": lineup[b], "red_players": lineup[r]})
    return pd.DataFrame(rows)


def test_config_is_consistent():
    assert len(TEAMS) == 16 and len(set(NAMES)) == 16
    flat = [t for pair in ROUND1 for t in pair]
    assert sorted(flat) == sorted(NAMES)


def test_oracle_csv_discovery_includes_download_suffixes(tmp_path):
    standard = tmp_path / "2025_LoL_esports_match_data_from_OraclesElixir.csv"
    downloaded = tmp_path / "2026_LoL_esports_match_data_from_OraclesElixir (3).csv"
    unrelated = tmp_path / "notes.csv"
    for path in (standard, downloaded, unrelated):
        path.touch()

    assert _oracle_csv_files(Config(data_dir=tmp_path)) == [standard, downloaded]


@pytest.mark.parametrize("players", [False, True])
def test_elo_reads_only_the_past(players):
    games = toy_games()
    params = EloParams(mov_weight=0.5)
    diffs = run_elo(games, params, players=players)[0].diff
    changed = games.copy()
    changed.loc[200:, "blue_win"] = 1 - changed.loc[200:, "blue_win"]
    changed.loc[200:, "gd15"] = -changed.loc[200:, "gd15"]
    diffs2 = run_elo(changed, params, players=players)[0].diff
    np.testing.assert_allclose(diffs[:201], diffs2[:201])
    assert not np.allclose(diffs[201:], diffs2[201:])


def test_player_elo_matches_team_elo_with_fixed_rosters():
    # With one line-up per team, the line-up mean moves exactly like a team rating.
    games = toy_games()
    team = run_elo(games, EloParams(revert=0.3), players=False)[0].diff
    player = run_elo(games, EloParams(revert=0.3), players=True)[0].diff
    np.testing.assert_allclose(team, player)


def test_new_line_up_changes_strength():
    games = toy_games()
    _, state = run_elo(games, EloParams(), players=True)
    before = state.strength("t0")
    state.lineup["t0"] = ("t0p0", "t0p1", "t0p2", "t0p3", "rookie")  # unknown player rated 0
    assert state.strength("t0") != before


def test_margin_of_victory_moves_ratings_more_after_a_stomp():
    games = toy_games(n=1)
    games.loc[0, "blue_win"] = 1
    stomp, close = games.copy(), games.copy()
    stomp.loc[0, "gd15"], close.loc[0, "gd15"] = 6000, -3000
    params = EloParams(mov_weight=0.5, blue_adv=0)
    gain = lambda g: run_elo(g, params)[1].rating[g.loc[0, "blue"]]
    assert gain(stomp) > gain(close) > 0


def test_region_offsets_only_move_on_inter_region_games():
    games = toy_games()
    games["blue_region"] = games["red_region"] = "A"
    _, state = run_elo(games, EloParams(k_region=50))
    assert state.region == {"A": 0.0}


@pytest.mark.parametrize("best_of", [1, 3, 5])
def test_series_prob_matches_brute_force(best_of):
    need = best_of // 2 + 1
    for p in (0.2, 0.5, 0.73):
        total = 0.0
        for seq in product([0, 1], repeat=best_of):
            # Play out every game; the series winner is whoever reaches `need` first.
            wins = losses = 0
            for g in seq:
                wins, losses = wins + g, losses + 1 - g
                if wins == need or losses == need:
                    break
            if wins == need:
                total += np.prod([p if g else 1 - p for g in seq])
        assert series_prob(p, best_of) == pytest.approx(total)


def random_P(seed=1):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0.2, 0.8, (16, 16))
    return np.triu(P, 1) + np.tril(1 - P.T, -1) + np.eye(16) * 0.5


def test_swiss_records():
    rng = np.random.default_rng(1)
    P = random_P()
    state = results.swiss_state([], NAMES)
    for _ in range(200):
        wins, losses, played = simulate.simulate_swiss(state, P, rng)
        assert len(played) == 33
        assert ((wins == 3) ^ (losses == 3)).all()
        assert (wins == 3).sum() == 8
        assert ((wins == 3) & (losses == 0)).sum() == 2
        assert ((wins == 3) & (losses == 1)).sum() == 3
        semis, finalists, champion = simulate.simulate_knockout(wins, losses, REGIONS, P, rng)
        assert len(set(semis)) == 4 and set(finalists) <= set(semis) and champion in finalists
        assert all(wins[t] == 3 for t in semis)


def test_probabilities_add_up():
    out = simulate.run(REGIONS, np.zeros((16, 16)), results.swiss_state([], NAMES), n_sims=500, seed=0,
                       region_sigma=50)
    assert out["advance"].sum() == pytest.approx(8)
    assert out["semifinal"].sum() == pytest.approx(4)
    assert out["final"].sum() == pytest.approx(2)
    assert out["champion"].sum() == pytest.approx(1)
    records = out[[c for c in out.columns if c.startswith("p_")]].sum(axis=1)
    np.testing.assert_allclose(records, 1)


def test_fixed_knockout_bracket_respects_draw_and_results():
    bracket = [
        KnockoutMatch("QF1", "QF", "GEN", "LYON", "GEN"),
        KnockoutMatch("QF2", "QF", "TES", "IG", "TES"),
        KnockoutMatch("QF3", "QF", "KC", "T1", "KC"),
        KnockoutMatch("QF4", "QF", "BLG", "DK", "BLG"),
        KnockoutMatch("SF1", "SF", "QF1", "QF2", "GEN"),
        KnockoutMatch("SF2", "SF", "QF3", "QF4", "BLG"),
        KnockoutMatch("F1", "F", "SF1", "SF2", "GEN"),
    ]
    P = random_P()
    semis, finalists, champion = simulate.simulate_knockout(
        np.zeros(16, int), np.zeros(16, int), REGIONS, P, np.random.default_rng(1), bracket, NAMES)
    assert {NAMES[i] for i in semis} == {"GEN", "TES", "KC", "BLG"}
    assert {NAMES[i] for i in finalists} == {"GEN", "BLG"}
    assert NAMES[champion] == "GEN"


def test_playoff_csv_links_rounds_and_rejects_invalid_winners(tmp_path):
    rows = [
        "round,match,team_a,team_b,winner",
        "QF,QF1,GEN,LYON,GEN",
        "QF,QF2,TES,IG,TES",
        "QF,QF3,KC,T1,KC",
        "QF,QF4,BLG,DK,BLG",
        "SF,SF1,QF1,QF2,GEN",
        "SF,SF2,QF3,QF4,BLG",
        "F,F1,SF1,SF2,GEN",
    ]
    path = tmp_path / "playoff_results.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    qualified = {"GEN", "LYON", "TES", "IG", "KC", "T1", "BLG", "DK"}
    bracket = knockouts.load(path, NAMES, qualified)
    matches = knockouts.report_matches(bracket, NAMES, random_P())
    assert [(m["a"], m["b"]) for m in matches[-3:]] == [
        ("GEN", "TES"), ("KC", "BLG"), ("GEN", "BLG")]
    assert all(0 <= m["p"] <= 1 for m in matches if m["p"] is not None)

    rows[-1] = "F,F1,SF1,SF2,IG"
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="did not reach F1"):
        knockouts.load(path, NAMES, qualified)


def test_playoff_results_are_loaded_from_oracle_games(tmp_path):
    rows = [
        "round,match,team_a,team_b,winner",
        "QF,QF1,GEN,LYON,",
        "QF,QF2,TES,IG,",
        "QF,QF3,KC,T1,",
        "QF,QF4,BLG,DK,",
        "SF,SF1,QF1,QF2,",
        "SF,SF2,QF3,QF4,",
        "F,F1,SF1,SF2,",
    ]
    path = tmp_path / "playoff_results.csv"
    path.write_text("\n".join(rows), encoding="utf-8")
    qualified = {"GEN", "LYON", "TES", "IG", "KC", "T1", "BLG", "DK"}
    expected_winners = [
        ("GEN", "LYON", "GEN"), ("TES", "IG", "IG"), ("KC", "T1", "T1"),
        ("BLG", "DK", "DK"), ("GEN", "IG", "GEN"), ("T1", "DK", "DK"),
        ("GEN", "DK", "GEN"),
    ]
    games = []
    date = pd.Timestamp("2026-11-01")
    game_number = 0
    for team_a, team_b, winner in expected_winners:
        loser = team_b if winner == team_a else team_a
        for game_winner in (winner, loser, winner, winner):
            games.append({
                "gameid": f"knockout-{game_number}", "date": date + pd.Timedelta(minutes=game_number),
                "league": "WLDs", "blue": ID[game_winner], "red": ID[loser if game_winner == winner else winner],
                "blue_win": int(game_winner == winner),
            })
            game_number += 1
    bracket = knockouts.load(path, NAMES, qualified, pd.DataFrame(games), pd.Timestamp("2026-10-31"))
    assert [match.winner for match in bracket] == ["GEN", "IG", "T1", "DK", "GEN", "DK", "GEN"]


# --- Swiss results already played -------------------------------------------------------

ROUND1_RESULTS = [Series(a, b, a) for a, b in ROUND1]  # first-named team wins every Round 1 match
ID = {name: tid for tid, (name, _) in TEAMS.items()}


def test_partial_swiss_keeps_played_results():
    state = results.swiss_state(ROUND1_RESULTS, NAMES)
    assert state.wins.sum() == 8 and state.losses.sum() == 8 and not state.pending
    rng = np.random.default_rng(2)
    P = random_P()
    winners = {NAMES.index(a) for a, _ in ROUND1}
    for _ in range(200):
        wins, losses, played = simulate.simulate_swiss(state, P, rng)
        assert state.played <= played
        assert all(losses[t] >= 1 for t in range(16) if t not in winners)  # R1 losers never go 3-0
        assert len(played) == 33


def test_drawn_pairings_are_respected():
    # Round 2 draw for the 1-0 group: GEN vs TL is fixed, the others still random.
    state = results.swiss_state(ROUND1_RESULTS + [Series("GEN", "TL", None)], NAMES)
    gen, tl = NAMES.index("GEN"), NAMES.index("TL")
    assert state.pending == [(min(gen, tl), max(gen, tl))]
    rng = np.random.default_rng(3)
    for _ in range(50):
        _, _, played = simulate.simulate_swiss(state, random_P(), rng)
        assert (min(gen, tl), max(gen, tl)) in played


def test_finished_swiss_is_not_resimulated():
    rng = np.random.default_rng(4)
    P = random_P()
    wins, losses, played = simulate.simulate_swiss(results.swiss_state([], NAMES), P, rng)
    done = results.SwissState(NAMES, wins, losses, played)
    for _ in range(20):
        w2, l2, _ = simulate.simulate_swiss(done, P, rng)
        np.testing.assert_array_equal(w2, wins)
        np.testing.assert_array_equal(l2, losses)


@pytest.mark.parametrize("bad, message", [
    ([Series("GEN", "TL", "GEN")], "not a Round 1 pairing"),
    (ROUND1_RESULTS + [Series("GEN", "IG", "GEN")], "different records|rematch"),
    (ROUND1_RESULTS + [Series("GEN", "CFO", "GEN")], "different records"),
    ([Series("GEN", "XYZ", "GEN")], "unknown teams"),
])
def test_illegal_results_are_rejected(bad, message):
    with pytest.raises(ValueError, match=message):
        results.swiss_state(bad, NAMES)


def test_manual_rows_override_data():
    data = [Series("GEN", "IG", "IG")]
    manual = [Series("GEN", "IG", "GEN"), Series("TL", "CFO", "TL")]
    merged = results.merge(data, manual)
    assert merged == [Series("GEN", "IG", "GEN"), Series("TL", "CFO", "TL")]


def test_series_found_in_match_data():
    def game(i, blue, red, blue_win, day=24):
        return {"gameid": f"g{i}", "date": pd.Timestamp(f"2026-10-{day} 10:00") + pd.Timedelta(hours=i),
                "league": "WLDs", "blue": ID[blue], "red": ID[red], "blue_win": blue_win}

    rows = [game(i, a, b, 1) for i, (a, b) in enumerate(ROUND1)]  # Round 1: first-named wins
    rows += [game(20, "GEN", "TL", 0), game(21, "HLE", "AL", 1)]  # Round 2, Bo1
    rows += [game(0, "IG", "CFO", 1, day=22)]  # before the Swiss start: ignored
    games = pd.DataFrame(rows).sort_values("date")
    found = results.from_games(games, Config(), pd.Timestamp("2026-11-01"))
    assert len(found) == 10
    assert found[8] == Series("GEN", "TL", "TL")
    state = results.swiss_state(found, NAMES)
    assert state.wins[NAMES.index("TL")] == 2 and state.losses[NAMES.index("GEN")] == 1


def test_unfinished_bo3_is_left_out():
    # GEN and TL reach 2-0 (Round 2: GEN beats HLE, TL beats AL), then play one game of their Bo3.
    assert results.best_of(2, 0) == 3 and results.best_of(1, 1) == 1 and results.best_of(0, 2) == 3
    games = pd.DataFrame([
        {"date": pd.Timestamp("2026-10-24") + pd.Timedelta(hours=i), "league": "WLDs",
         "blue": ID[a], "red": ID[b], "blue_win": 1}
        for i, (a, b) in enumerate(ROUND1 + [("GEN", "HLE"), ("TL", "AL")])
    ] + [{"date": pd.Timestamp("2026-10-25 12:00"), "league": "WLDs",
          "blue": ID["GEN"], "red": ID["TL"], "blue_win": 1}])
    found = results.from_games(games, Config(), pd.Timestamp("2026-11-01"))
    assert len(found) == 10  # the GEN-TL Bo3 is not finished
    assert Series("GEN", "TL", "GEN") not in found


def test_region_uncertainty_pulls_title_odds_towards_the_field():
    strength = np.linspace(400, 0, 16)
    D = np.subtract.outer(strength, strength)
    state = results.swiss_state([], NAMES)
    sure = simulate.run(REGIONS, D, state, n_sims=3000, seed=0)
    unsure = simulate.run(REGIONS, D, state, n_sims=3000, seed=0, region_sigma=150)
    assert unsure.loc[NAMES[0], "champion"] < sure.loc[NAMES[0], "champion"]


def with_lane_gold(games, seed=1):
    rng = np.random.default_rng(seed)
    games = games.copy()
    lanes = rng.normal(0, 1000, (len(games), 5))
    games["blue_gd15"] = [tuple(r) for r in lanes]
    games["red_gd15"] = [tuple(-r) for r in lanes]
    return games


def test_individual_credit_only_splits_the_team_update():
    # With fixed rosters, team strength (the line-up mean) must not depend on individual credit.
    games = with_lane_gold(toy_games())
    plain = run_elo(games, EloParams(), players=True)[0].diff
    split = run_elo(games, EloParams(k_ind=8), players=True)[0].diff
    np.testing.assert_allclose(plain, split, atol=1e-9)


def test_lane_winner_gains_more_than_teammates():
    games = with_lane_gold(toy_games(n=1))
    games.loc[0, "blue_gd15"] = (3000.0, 0.0, 0.0, 0.0, 0.0)
    games.loc[0, "red_gd15"] = (-3000.0, 0.0, 0.0, 0.0, 0.0)
    _, state = run_elo(games, EloParams(k_ind=8), players=True)
    top, jng = games.loc[0, "blue_players"][:2]
    assert state.rating[top] > state.rating[jng]


def test_half_life_pulls_idle_ratings_towards_the_mean():
    games = toy_games()
    _, keep = run_elo(games, EloParams(revert=0.0))
    _, decay = run_elo(games, EloParams(revert=0.0, half_life=30))
    assert np.mean(np.abs(list(decay.rating.values()))) < np.mean(np.abs(list(keep.rating.values())))


def with_champions(games, seed=2):
    rng = np.random.default_rng(seed)
    champs = [f"c{i}" for i in range(30)]
    games = games.copy()
    games["blue_champs"] = [tuple(rng.choice(champs, 5, replace=False)) for _ in range(len(games))]
    games["red_champs"] = [tuple(rng.choice(champs, 5, replace=False)) for _ in range(len(games))]
    games["bans"] = [tuple(rng.choice(champs, 10, replace=False)) for _ in range(len(games))]
    return games


def test_meta_fit_reads_only_the_past():
    from lol_predictor import meta
    games = with_champions(toy_games())
    before, _ = meta.walk(games, window_days=60, pool_games=10)
    changed = games.copy()
    changed.loc[300:, "blue_champs"] = [("c0",) * 5] * (len(games) - 300)
    after, _ = meta.walk(changed, window_days=60, pool_games=10)
    np.testing.assert_array_equal(before[:301], after[:301])


def test_meta_fit_rewards_pools_full_of_meta_champions():
    from lol_predictor import meta
    tracker = meta.MetaTracker(window_days=100, pool_games=10)  # enough games to know the meta
    hot, cold = ("h1", "h2", "h3", "h4", "h5"), ("x1", "x2", "x3", "x4", "x5")
    for day in range(60):  # everyone else picks and bans the "hot" champions
        tracker.add_game(day, (("a1", "a2", "a3", "a4", "a5"), ("b1", "b2", "b3", "b4", "b5")), (hot, hot), hot)
    tracker.add_game(60, (("m1", "m2", "m3", "m4", "m5"), ("o1", "o2", "o3", "o4", "o5")), (hot, cold), ())
    tracker.advance_to(61)
    assert tracker.lineup_fit(("m1", "m2", "m3", "m4", "m5")) > tracker.lineup_fit(("o1", "o2", "o3", "o4", "o5"))


def test_backtest_groups_games_into_series():
    from lol_predictor.backtest import series_of
    t0 = pd.Timestamp("2025-10-20 10:00")
    rows = [  # a Bo3 won 2-1 by A, then a Bo1 the next day won by B, then a Bo5 won 3-0 by A
        ("A", "B", 1, 0), ("B", "A", 1, 1), ("A", "B", 1, 2),
        ("A", "B", 0, 24),
        ("B", "A", 0, 48), ("A", "B", 1, 49), ("B", "A", 0, 50),
    ]
    wg = pd.DataFrame([{"date": t0 + pd.Timedelta(hours=h), "blue": b, "red": r, "blue_win": w}
                       for b, r, w, h in rows])
    sr = series_of(wg)
    assert sr["best_of"].tolist() == [3, 1, 5]
    assert sr["a_won"].tolist() == [1, 0, 1]  # team_a is "A" (sorted names)


# --- tournament files ----------------------------------------------------------------------

def test_tournament_file_loads_teams_draw_and_overrides():
    from lol_predictor.config import load_tournament
    t = load_tournament("worlds_2026")
    assert t.league == "WLDs" and len(t.teams) == 16 and len(t.round1) == 8
    assert t.lineup_overrides["TES"]["top"] == ("369", -20)  # JSON list becomes (name, points)
    assert t.dir.name == "worlds_2026"


def test_template_is_rejected_until_filled_in():
    from lol_predictor.config import load_tournament
    with pytest.raises(ValueError, match="16 teams"):
        load_tournament("_template")


def test_undrawn_quarterfinals_are_left_to_the_simulation(tmp_path):
    from lol_predictor import knockouts
    from lol_predictor.config import TOURNAMENTS_DIR
    path = tmp_path / "playoff_results.csv"
    path.write_text((TOURNAMENTS_DIR / "_template" / "playoff_results.csv").read_text(encoding="utf-8"),
                    encoding="utf-8")
    assert knockouts.load(path, NAMES, set()) == []
