"""Self-contained HTML report (output/index.html): one file with data and logos inlined."""
import json
from pathlib import Path

import pandas as pd

from . import logos
from .config import PACKAGE_DIR

TEMPLATE = PACKAGE_DIR / "web_template.html"

FULL_NAMES = {
    "GEN": "Gen.G", "HLE": "Hanwha Life Esports", "T1": "T1", "DK": "Dplus KIA",
    "BLG": "Bilibili Gaming", "AL": "Anyone's Legend", "TES": "Top Esports", "IG": "Invictus Gaming",
    "G2": "G2 Esports", "MKOI": "Movistar KOI", "KC": "Karmine Corp", "TL": "Team Liquid",
    "LYON": "LYON", "CFO": "CTBC Flying Oyster", "TSW": "Team Secret Whales", "LOS": "LØS",
}
RECORDS = ["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"]


def build_payload(probs: pd.DataFrame, ratings: pd.DataFrame, players: pd.DataFrame | None,
                  standings: pd.DataFrame, matches: list[dict], bracket: list[dict],
                  region_offsets: dict[str, float],
                  region_sigma: float, metrics: dict, meta: dict) -> dict:
    uris = logos.data_uris()
    teams = []
    for name, row in probs.iterrows():
        roster = []
        if players is not None:
            for p in players[players["team"] == name].itertuples():
                roster.append({"role": p.role, "name": p.player})
        st = standings.loc[name]
        teams.append({
            "id": name, "full": FULL_NAMES.get(name, name), "region": row["region"], "logo": uris.get(name),
            "advance": row["advance"], "semifinal": row["semifinal"], "final": row["final"],
            "champion": row["champion"], "records": {r: row[f"p_{r}"] for r in RECORDS},
            "strength": round(float(ratings.loc[name, "strength"]), 1),
            "own": round(float(ratings.loc[name, "own_rating"]), 1),
            "offset": round(float(ratings.loc[name, "region_offset"]), 1),
            "wins": int(st["wins"]), "losses": int(st["losses"]), "status": st["status"],
            "roster": roster,
        })
    regions = sorted({t["region"] for t in teams}, key=lambda r: -region_offsets.get(r, 0))
    return {
        "meta": meta,
        "teams": teams,
        "matches": matches,
        "bracket": bracket,
        "regions": [{"name": r, "offset": round(region_offsets.get(r, 0.0), 1)} for r in regions],
        "region_sigma": round(region_sigma, 1),
        "metrics": [{"model": m, "intl": v["test international"]["log_loss"],
                     "intl_acc": v["test international"]["accuracy"],
                     "dom": v["test domestic"]["log_loss"], "n_intl": v["test international"]["n"]}
                    for m, v in metrics.items()],
    }


def write_html(path: Path, payload: dict) -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, default=float).replace("</", "<\\/")
    path.write_text(html.replace("/*__DATA__*/null", data), encoding="utf-8")
