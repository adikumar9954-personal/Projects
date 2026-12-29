"""
data/download_play_by_play.py
============================
Downloads season play-by-play (NBA live-data feed, archived by the public
shufinskiy/nba_data repo). One file per season, so there is no per-game
scraping and no dependency on stats.nba.com, which blocks many hosts.

Season convention: 2025 means 2025-26. Regular season only.
"""

import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).parent / "cache"
BASE_URL = "https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets"

COLUMNS = [
    "gameId", "orderNumber", "period", "clock", "actionType", "subType",
    "descriptor", "qualifiers", "personId", "playerNameI", "teamId",
    "teamTricode", "shotDistance", "shotResult", "xLegacy", "yLegacy",
    "assistPersonId", "stealPersonId", "blockPersonId", "foulDrawnPersonId",
    "scoreHome", "scoreAway",
]


def load_play_by_play(season: int) -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    archive = CACHE_DIR / f"cdnnba_{season}.tar.xz"
    if not archive.exists():
        print(f"  [fetch] play-by-play {season}")
        partial_download = archive.with_suffix(".partial_download")
        urllib.request.urlretrieve(f"{BASE_URL}/{archive.name}", partial_download)
        partial_download.rename(archive)
    # Read the one expected member as a stream; nothing is unpacked to disk.
    with tarfile.open(archive) as archive_file:
        events = pd.read_csv(archive_file.extractfile(f"cdnnba_{season}.csv"),
                         usecols=COLUMNS, low_memory=False)
    return events.sort_values(["gameId", "orderNumber"], kind="stable").reset_index(drop=True)
