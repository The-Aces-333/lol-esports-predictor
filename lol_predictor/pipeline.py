import argparse
import time

import numpy as np
import pandas as pd

from . import knockouts, logos, report, results, simulate, web
from .config import MODEL_STEPS, ROUND1, TEAMS, TOURNAMENT, Config
from .data import load_games
from .evaluate import scores
from .model import fit, fit_calibration, game_probs, grid_search, region_drift, series_prob, split_masks
from .ratings import EloParams, run_elo, win_prob


def evaluate(games: pd.DataFrame, cfg: Config, model, run, meta_gap: np.ndarray) -> dict:
    """Test scores of the baselines, of each development step and of the forecast model."""
    y = games["blue_win"].to_numpy()
    masks = split_masks(games, cfg)
    blue_rate = y[(games["date"] < cfg.valid_from).to_numpy()].mean()
    preds = {"Coin flip": np.full(len(y), 0.5), "Blue-side rate": np.full(len(y), blue_rate)}
    v = masks["valid_intl"]
    for name, params, players, _ in MODEL_STEPS:
        # Every step gets its own validation calibration, like the forecast model.
        step_run, _ = run_elo(games, params, players=players)
        preds[name] = win_prob(fit_calibration(step_run.diff[v], y[v]) * step_run.diff)
    preds["+ meta fit (champion pools)"] = game_probs(model, run, meta_gap, np.zeros(len(y), bool))
    preds["+ region uncertainty (forecast model)"] = game_probs(model, run, meta_gap, games["inter_region"].to_numpy())
    sets = {"test international": masks["test_intl"], "test domestic": masks["test_dom"]}
    return {name: {s: scores(y[m], p[m]) for s, m in sets.items()} for name, p in preds.items()}


def tune(games: pd.DataFrame, cfg: Config) -> None:
    print("Grid search on validation (a few minutes)...")
    grid = grid_search(games, cfg, cfg.tune_grid, players=cfg.players)
    cfg.output_dir.mkdir(exist_ok=True)
    grid.to_csv(cfg.output_dir / "tuning.csv", index=False)
    cols = list(cfg.tune_grid)
    cfg.params = EloParams(**grid.iloc[0][cols].to_dict())
    cfg.region_sigma = region_drift(games, cfg, cfg.params, cfg.players)
    print(grid.head(5).to_string())
    print(f"Chosen: {cfg.params}, region_sigma={cfg.region_sigma:.1f}. Copy them into config.py to keep them.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=f"{TOURNAMENT.name} forecast")
    parser.add_argument("--tournament", default=None,
                        help="folder under tournaments/ to forecast (read before anything else loads)")
    parser.add_argument("--sims", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--refresh", action="store_true", help="rebuild the games cache from the CSVs")
    parser.add_argument("--tune", action="store_true", help="rerun the grid search instead of using config.py")
    parser.add_argument("--as-of", default=None,
                        help="use only games before this date (YYYY-MM-DD); e.g. the Swiss start for the "
                             "pre-tournament forecast. Default: all data and all of swiss_results.csv")
    args = parser.parse_args(argv)
    cfg = Config()
    if args.sims:
        cfg.n_simulations = args.sims
    if args.seed is not None:
        cfg.seed = args.seed

    t0 = time.time()
    games = load_games(cfg, refresh=args.refresh)
    print(f"{len(games):,} games, {games['date'].min():%Y-%m-%d} to {games['date'].max():%Y-%m-%d}")
    latest = max(games["date"].max() + pd.Timedelta(seconds=1), pd.Timestamp(cfg.tournament_start))
    as_of = pd.Timestamp(args.as_of) if args.as_of else latest
    if as_of < pd.Timestamp(cfg.tournament_start):
        parser.error(f"--as-of must be on or after the Swiss start ({cfg.tournament_start})")
    if args.tune:
        tune(games, cfg)

    model, run, meta_gap = fit(games, cfg, cfg.params, as_of, cfg.players, cfg.region_sigma)
    print(f"Calibration {model.calibration:.3f}, meta-fit weight {model.meta_coef:.0f} rating points per unit")
    metrics = evaluate(games, cfg, model, run, meta_gap)
    print(report.metrics_table(metrics))

    ids = list(TEAMS)
    names = [TEAMS[t][0] for t in ids]
    regions = [TEAMS[t][1] for t in ids]
    missing = [TEAMS[t][0] for t in ids if t not in model.state.team_region]
    assert not missing, f"teams with no games: {missing}"
    strength = np.array([model.strength(t) for t in ids])
    D = np.array([[model.diff(a, b) if a != b else 0.0 for b in ids] for a in ids])
    P = np.array([[model.map_prob(a, b) if a != b else 0.5 for b in ids] for a in ids])

    # The hand-written file has no dates, so it is ignored for a past --as-of.
    if args.as_of:
        state = results.swiss_state(results.from_games(games, cfg, as_of), names)
        swiss_completed_at = None
    else:
        state, swiss_completed_at = results.load_with_completion(games, cfg, as_of, names)
    standings = state.standings()
    bracket = [] if args.as_of else knockouts.load(
        cfg.playoff_path, names, set(standings.index[standings["status"] == "advanced"]),
        games, swiss_completed_at)
    probs = simulate.run(regions, D, state, cfg.n_simulations, cfg.seed,
                         region_sigma=model.calibration * model.region_sigma, bracket=bracket)

    ratings = pd.DataFrame({
        "region": regions,
        "own_rating": strength - [model.state.region_offset(t) for t in ids],
        "region_offset": [model.state.region_offset(t) for t in ids],
        "strength": strength,
        # Mean presence (pick or ban rate) of the line-up's recent champions in the last 60 days, %.
        "meta_fit_pct": [100 * model.team_meta.get(t, np.nan) for t in ids],
        "last_game": [model.state.last_played[t].date() for t in ids],
    }, index=names).sort_values("strength", ascending=False)
    players = report.player_table(model.state, games, ids, names) if model.players else None
    idx = {n: i for i, n in enumerate(names)}
    round1 = pd.DataFrame([{"team_a": a, "team_b": b, "p_a_bo1": P[idx[a], idx[b]],
                            "p_a_bo3": series_prob(P[idx[a], idx[b]], 3)} for a, b in ROUND1])

    masks = split_masks(games, cfg)
    y = games["blue_win"].to_numpy()
    p_all = game_probs(model, run, meta_gap, games["inter_region"].to_numpy())
    played = int(state.wins.sum())
    report.write_all(cfg.output_dir, probs, ratings, players, round1, standings, metrics,
                     {**cfg.params.__dict__, "players": cfg.players, "calibration": model.calibration,
                      "meta_coef": model.meta_coef,
                      "region_sigma": model.region_sigma, "as_of": str(as_of), "swiss_series_played": played},
                     y[masks["test_intl"]], p_all[masks["test_intl"]],
                     subtitle=f"after {played} of 33 Swiss series" if played else "before the Swiss Stage")

    # Web report: next matches are Round 1 before the Swiss starts, then the drawn pairings.
    if played:
        matches = [{"a": names[a], "b": names[b], "bo": results.best_of(state.wins[a], state.losses[a]),
                    "p": float(P[a, b])} for a, b in state.pending]
    else:
        matches = [{"a": a, "b": b, "bo": 1, "p": float(P[idx[a], idx[b]])} for a, b in ROUND1]
    for mt in matches:
        mt["p"] = float(series_prob(mt["p"], mt["bo"]))
    bracket_matches = knockouts.report_matches(bracket, names, P) if bracket else []
    logos.download_missing()
    payload = web.build_payload(
        probs, ratings, players, standings, matches, bracket_matches,
        {r: model.state.region.get(r, 0.0) for r in set(regions)}, model.region_sigma, metrics,
        {"as_of": str(as_of.date()), "data_until": str(games["date"].max().date()), "played": played,
         "sims": cfg.n_simulations, "seed": cfg.seed, "generated": pd.Timestamp.now().isoformat()})
    web.write_html(cfg.output_dir / "index.html", payload)

    if played:
        print(f"\nSwiss standings ({played} series played):")
        for team, r in standings.iterrows():
            print(f"  {team:>5} {r.wins}-{r.losses}  {r.status}")
    else:
        print("\nRound 1 (Bo1):")
        for r in round1.itertuples():
            print(f"  {r.team_a:>5} {r.p_a_bo1:5.1%} - {1 - r.p_a_bo1:5.1%} {r.team_b}")
    if played and state.pending:
        print("\nDrawn, not yet played:")
        for a, b in state.pending:
            p = P[a, b]
            bo = results.best_of(state.wins[a], state.losses[a])
            print(f"  {names[a]:>5} {series_prob(p, bo):5.1%} - {1 - series_prob(p, bo):5.1%} {names[b]}  (Bo{bo})")
    print("\nTitle odds:")
    print((probs[["region", "advance", "semifinal", "final", "champion"]]
           .to_string(formatters={c: "{:.1%}".format for c in ["advance", "semifinal", "final", "champion"]})))
    print(f"\nDone in {time.time() - t0:.0f} s. Outputs in {cfg.output_dir}")
