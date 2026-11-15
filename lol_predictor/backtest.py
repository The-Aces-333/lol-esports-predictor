"""Backtest on past Worlds: the model as it stood the day before each Worlds started, frozen,
scored on every game and series of that Worlds.

Run with `python -m lol_predictor.backtest`. Elo settings are the ones in config.py (chosen on
2018-2023, so Worlds 2018-2023 are not fully out of sample; 2024 and 2025 are). Calibration
and the meta-fit weight are refitted for each Worlds using only games before it.

It also checks whether underdogs should be given more: a "temper" factor t on the logit,
p' = sigmoid(t * logit(p)), fitted on the other Worlds and scored on the left-out one. A factor
that helped would be stable from year to year; so far it is not (see README).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import meta
from .config import Config
from .data import load_games
from .evaluate import log_loss
from .model import FittedModel, fit_with_meta, is_international, series_prob
from .ratings import run_elo, win_prob

YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


@dataclass(frozen=True)
class Variant:
    name: str
    cal_days: int | None  # calibrate on international games of the last N days; None = since valid_from
    use_sigma: bool = True


VARIANTS = [
    Variant("calibrated since 2018", None),
    Variant("calibrated on last 2 years", 730),
    Variant("calibrated on last year", 365),
    Variant("since 2018, no region uncertainty", None, use_sigma=False),
]


def worlds_games(games: pd.DataFrame, year: int) -> pd.DataFrame:
    """Main event and play-ins: Worlds games from the first inter-region one of that year."""
    w = games[(games["league"] == "WLDs") & (games["date"].dt.year == year)]
    start = w.loc[w["inter_region"], "date"].min()
    return w[w["date"] >= start]


def series_of(wg: pd.DataFrame) -> pd.DataFrame:
    """Group a Worlds' games into series: same pair of teams, games less than 8 hours apart."""
    rows, current = [], None
    for g in wg.sort_values("date").itertuples():
        pair = frozenset((g.blue, g.red))
        if current and current["pair"] == pair and (g.date - current["last"]) < pd.Timedelta(hours=8):
            current["last"] = g.date
        else:
            current = {"pair": pair, "last": g.date, "wins": {g.blue: 0, g.red: 0}}
            rows.append(current)
        current["wins"][g.blue if g.blue_win == 1 else g.red] += 1
    out = []
    for s in rows:
        (a, wa), (b, wb) = sorted(s["wins"].items())
        best_of = {1: 1, 2: 3, 3: 5}[max(wa, wb)]
        out.append({"team_a": a, "team_b": b, "best_of": best_of, "a_won": int(wa > wb)})
    return pd.DataFrame(out)


def frozen_model(games: pd.DataFrame, cfg: Config, as_of: pd.Timestamp, run, meta_gap: np.ndarray,
                 variant: Variant) -> FittedModel:
    y = games["blue_win"].to_numpy()
    start = pd.Timestamp(cfg.valid_from) if variant.cal_days is None else as_of - pd.Timedelta(days=variant.cal_days)
    cal = (is_international(games) & (games["date"] >= start) & (games["date"] < as_of)).to_numpy()
    scale, meta_coef = fit_with_meta(run.diff[cal], meta_gap[cal], y[cal])
    history = games[games["date"] < as_of]
    _, state = run_elo(history, cfg.params, players=cfg.players)
    _, tracker = meta.walk(history)
    team_meta = meta.current_fit(tracker, as_of, state.lineup)
    sigma = cfg.region_sigma if variant.use_sigma else 0.0
    return FittedModel(cfg.params, cfg.players, scale, meta_coef, sigma, state, team_meta)


def predict_games(model: FittedModel, wg: pd.DataFrame) -> np.ndarray:
    """Blue-side win probability of each game, with the side bonus."""
    out = []
    for g in wg.itertuples():
        same = model.state.team_region.get(g.blue) == model.state.team_region.get(g.red)
        d = model.diff(g.blue, g.red) + model.calibration * model.params.blue_adv
        out.append(win_prob(d * model.shrink(0.0 if same else model.region_sigma)))
    return np.array(out, dtype=float)


def predict_series(model: FittedModel, sr: pd.DataFrame) -> np.ndarray:
    return np.array([series_prob(model.map_prob(s.team_a, s.team_b), s.best_of) for s in sr.itertuples()])


def underdog_table(p: np.ndarray, y: np.ndarray, bins=(0.0, 0.2, 0.35, 0.5)) -> pd.DataFrame:
    """Turn every prediction into the underdog's view and compare predicted with observed."""
    pu = np.where(p < 0.5, p, 1 - p)
    yu = np.where(p < 0.5, y, 1 - y)
    which = np.digitize(pu, bins[1:-1])
    rows = []
    for b in range(len(bins) - 1):
        m = which == b
        rows.append({"underdog_prob": f"{bins[b]:.0%}-{bins[b + 1]:.0%}", "n": int(m.sum()),
                     "predicted": pu[m].mean() if m.any() else np.nan,
                     "observed": yu[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)


def run_backtest(games: pd.DataFrame, cfg: Config, variants=VARIANTS, years=YEARS):
    run, _ = run_elo(games, cfg.params, players=cfg.players)
    meta_gap, _ = meta.walk(games)
    games_rows, series_rows = [], []
    for year in years:
        wg = worlds_games(games, year)
        sr = series_of(wg)
        as_of = wg["date"].min().normalize()
        for v in variants:
            model = frozen_model(games, cfg, as_of, run, meta_gap, v)
            games_rows.append(pd.DataFrame({"year": year, "variant": v.name, "p": predict_games(model, wg),
                                            "y": wg["blue_win"].to_numpy()}))
            series_rows.append(pd.DataFrame({"year": year, "variant": v.name, "p": predict_series(model, sr),
                                             "y": sr["a_won"].to_numpy(), "best_of": sr["best_of"].to_numpy()}))
    return pd.concat(games_rows, ignore_index=True), pd.concat(series_rows, ignore_index=True)


def summarise(gp: pd.DataFrame, sp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v, gv in gp.groupby("variant", sort=False):
        sv = sp[sp["variant"] == v]
        late_g, late_s = gv[gv["year"] >= 2024], sv[sv["year"] >= 2024]
        rows.append({"variant": v,
                     "games_logloss": log_loss(gv["y"].to_numpy(), gv["p"].to_numpy()),
                     "series_logloss": log_loss(sv["y"].to_numpy(), sv["p"].to_numpy()),
                     "games_logloss_2024_25": log_loss(late_g["y"].to_numpy(), late_g["p"].to_numpy()),
                     "series_logloss_2024_25": log_loss(late_s["y"].to_numpy(), late_s["p"].to_numpy()),
                     "n_games": len(gv), "n_series": len(sv)})
    return pd.DataFrame(rows)


def _logit(p):
    return np.log(p / (1 - p))


def fit_temper(p: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(lambda t: log_loss(y, win_prob_logit(t * _logit(p))), bounds=(0.2, 2.0), method="bounded")
    return float(res.x)


def win_prob_logit(x):
    return 1 / (1 + np.exp(-x))


def temper_check(gp: pd.DataFrame, sp: pd.DataFrame) -> pd.DataFrame:
    """Per Worlds: the factor that would have been ideal, and leave-one-Worlds-out scores."""
    rows = []
    for year in sorted(gp["year"].unique()):
        cur, other = gp[gp["year"] == year], gp[gp["year"] != year]
        cs = sp[sp["year"] == year]
        t = fit_temper(other["p"].to_numpy(), other["y"].to_numpy())
        rows.append({
            "year": year,
            "ideal_t": fit_temper(cur["p"].to_numpy(), cur["y"].to_numpy()),
            "t_from_other_years": t,
            "games_raw": log_loss(cur["y"].to_numpy(), cur["p"].to_numpy()),
            "games_tempered": log_loss(cur["y"].to_numpy(), win_prob_logit(t * _logit(cur["p"].to_numpy()))),
            "series_raw": log_loss(cs["y"].to_numpy(), cs["p"].to_numpy()),
            "series_tempered": log_loss(cs["y"].to_numpy(), win_prob_logit(t * _logit(cs["p"].to_numpy()))),
        })
    return pd.DataFrame(rows)


def main() -> None:
    cfg = Config()
    games = load_games(cfg)
    gp, sp = run_backtest(games, cfg)
    pd.set_option("display.width", 200)
    print(summarise(gp, sp).round(4).to_string(index=False))
    for v in gp["variant"].unique():
        print(f"\n{v}: underdogs, games")
        g = gp[gp["variant"] == v]
        print(underdog_table(g["p"].to_numpy(), g["y"].to_numpy()).round(3).to_string(index=False))
        s = sp[sp["variant"] == v]
        print(f"{v}: underdogs, series")
        print(underdog_table(s["p"].to_numpy(), s["y"].to_numpy()).round(3).to_string(index=False))
    base = VARIANTS[0].name
    tc = temper_check(gp[gp["variant"] == base], sp[sp["variant"] == base])
    print("\nShould underdogs get more? Temper factor per Worlds (t < 1 = yes), left-out scoring:")
    print(tc.round(3).to_string(index=False))
    print("mean:", tc[["games_raw", "games_tempered", "series_raw", "series_tempered"]].mean().round(4).to_dict())
    acc_g = ((gp["p"] > 0.5) == (gp["y"] == 1))[gp["variant"] == base].mean()
    acc_s = ((sp["p"] > 0.5) == (sp["y"] == 1))[sp["variant"] == base].mean()
    print(f"accuracy ({base}): games {acc_g:.1%}, series {acc_s:.1%}")
    cfg.output_dir.mkdir(exist_ok=True)
    tc.to_csv(cfg.output_dir / "backtest_temper.csv", index=False)
    gp.to_csv(cfg.output_dir / "backtest_games.csv", index=False)
    sp.to_csv(cfg.output_dir / "backtest_series.csv", index=False)


if __name__ == "__main__":
    main()
