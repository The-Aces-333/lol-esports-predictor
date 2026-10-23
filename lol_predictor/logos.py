"""Team logos from Leaguepedia, downloaded once into assets/logos/ for the web report.

The logos are the teams' trademarks: fine for a personal forecast page, but they are kept out
of git and are not part of the project's licence.
"""
import base64
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

from .config import REPO_DIR

LOGO_DIR = REPO_DIR / "assets" / "logos"
LOGO_PX = 160
API = "https://lol.fandom.com/api.php"
USER_AGENT = "lol-worlds-predictor/1.0 (personal forecast project)"

# Short name -> Leaguepedia file name.
LOGO_FILES = {
    "GEN": "Gen.Glogo square.png",
    "HLE": "Hanwha Life Esportslogo square.png",
    "T1": "T1logo square.png",
    "DK": "Dplus KIAlogo square.png",
    "BLG": "Bilibili Gaminglogo square.png",
    "AL": "Anyone's Legendlogo square.png",
    "TES": "Top Esportslogo square.png",
    "IG": "Invictus Gaminglogo square.png",
    "G2": "G2 Esportslogo square.png",
    "MKOI": "Movistar KOIlogo square.png",
    "KC": "Karmine Corplogo square.png",
    "TL": "Team Liquidlogo square.png",
    "LYON": "LYON (2024 American Team)logo square.png",
    "CFO": "CTBC Flying Oysterlogo square.png",
    "TSW": "Team Secret Whaleslogo square.png",
    "LOS": "LØSlogo square.png",
}


def _get(url: str) -> bytes:
    # The image CDN answers 403 without the wiki as referer, as a browser viewing it would send.
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Referer": "https://lol.fandom.com/"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _save_small(raw: bytes, path: Path, size: int = LOGO_PX) -> None:
    """The wiki serves 5000 px WebP files; the page needs small PNGs."""
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    img.thumbnail((size, size), Image.LANCZOS)
    img.save(path, "PNG", optimize=True)


def download_missing() -> list[str]:
    """Fetch the logos not on disk yet. Returns the short names still missing afterwards."""
    LOGO_DIR.mkdir(parents=True, exist_ok=True)
    missing = {s: f for s, f in LOGO_FILES.items() if not (LOGO_DIR / f"{s}.png").exists()}
    if missing:
        titles = "|".join(f"File:{f}" for f in missing.values())
        query = urllib.parse.urlencode({"action": "query", "prop": "imageinfo", "iiprop": "url",
                                        "format": "json", "titles": titles})
        try:
            pages = json.loads(_get(f"{API}?{query}"))["query"]["pages"].values()
            urls = {p["title"][len("File:"):]: p["imageinfo"][0]["url"] for p in pages if p.get("imageinfo")}
            for short, fname in missing.items():
                url = urls.get(fname) or urls.get(fname.replace("_", " "))
                if url:
                    _save_small(_get(url), LOGO_DIR / f"{short}.png")
                    time.sleep(0.5)  # be gentle with the wiki
        except (OSError, KeyError, ValueError) as err:
            print(f"Could not download logos ({err}); the page will show team initials instead.")
    return [s for s in LOGO_FILES if not (LOGO_DIR / f"{s}.png").exists()]


def data_uris() -> dict[str, str]:
    """Logos on disk as data: URIs, so the page is a single self-contained file."""
    out = {}
    for short in LOGO_FILES:
        path: Path = LOGO_DIR / f"{short}.png"
        if path.exists():
            out[short] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    return out
