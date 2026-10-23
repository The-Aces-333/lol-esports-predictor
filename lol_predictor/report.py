import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import POSITIONS

STAGE_LABELS ={"advance": "Leave Swiss", "semifinal": "Semifinal", "final": "Final", "champion": "Champion"}


def heatmap(probs: pd.DataFrame, path: Path, subtitle: str) -> None:
    data = probs[list(STAGE_LABELS)] * 100
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(data) + 1.2))
    ax.imshow(data.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(STAGE_LABELS)), STAGE_LABELS.values())
    ax.set_yticks(range(len(data)), [f"{t} ({r})" for t, r in zip(data.index, probs["region"])])
    ax.xaxis.tick_top()
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            ax.text(j, i, f"{v:.0f}%" if v >= 0.5 else "<1%", ha="center", va="center",
                    color="white" if v > 55 else "black", fontsize=9)
    ax.set_title(f"Worlds 2026: probability of reaching each stage\n{subtitle}", pad=28)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def calibration_plot(y: np.ndarray, p: np.ndarray, path: Path, bins: int = 10) -> None:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = which == b
        if m.sum() >= 10:
            xs.append(p[m].mean()), ys.append(y[m].mean()), ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    ax.scatter(xs, ys, s=np.array(ns) / 2, color="#2a6fbb")
    ax.set_xlabel("Predicted blue-side win probability")
    ax.set_ylabel("Observed win rate")
    ax.set_title("Calibration, international test games")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def metrics_table(metrics: dict) -> str:
    lines = ["| Model | Set | Log loss | Brier | Accuracy | Games |", "|---|---|---|---|---|---|"]
    for model, sets in metrics.items():
        for name, m in sets.items():
            lines.append(f"| {model} | {name} | {m['log_loss']:.4f} | {m['brier']:.4f} | {m['accuracy']:.1%} | {m['n']} |")
    return "\n".join(lines)


def player_table(state, games: pd.DataFrame, ids: list[str], names: list[str]) -> pd.DataFrame:
    """Each team's last line-up with player names and ratings (relative to the region mean)."""
    last_names = {}
    for col_t, col_n in (("blue", "blue_player_names"), ("red", "red_player_names")):
        last = games.groupby(col_t)[[col_n, "date"]].last()
        for team, row in last.iterrows():
            if team not in last_names or row["date"] > last_names[team][1]:
                last_names[team] = (row[col_n], row["date"])
    rows = []
    for tid, short in zip(ids, names):
        for role, pid, pname in zip(POSITIONS, state.lineup.get(tid, ()), last_names.get(tid, ((),))[0]):
            rows.append({"team": short, "role": role, "player": pname, "player_id": pid,
                         "rating": state.rating.get(pid, np.nan)})
    return pd.DataFrame(rows)


def write_all(out_dir: Path, probs: pd.DataFrame, ratings: pd.DataFrame, players: pd.DataFrame | None,
              round1: pd.DataFrame,
              standings: pd.DataFrame, metrics: dict, params: dict, y_test: np.ndarray, p_test: np.ndarray,
              subtitle: str) -> None:
    out_dir.mkdir(exist_ok=True)
    probs.round(4).to_csv(out_dir / "probabilities.csv", index_label="team")
    ratings.round(1).to_csv(out_dir / "ratings.csv", index_label="team")
    if players is not None:
        players.round(1).to_csv(out_dir / "players.csv", index=False)
    round1.round(4).to_csv(out_dir / "round1.csv", index=False)
    standings.to_csv(out_dir / "standings.csv", index_label="team")
    heatmap(probs, out_dir / "progression_heatmap.png", subtitle)
    calibration_plot(y_test, p_test, out_dir / "calibration.png")
    (out_dir / "metrics.json").write_text(json.dumps({"params": params, "metrics": metrics}, indent=2))
    (out_dir / "metrics.md").write_text(metrics_table(metrics) + "\n")
