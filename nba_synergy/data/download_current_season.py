"""
data/download_current_season.py
===============================
Lineup results by game from the public pbpstats.com API, for a
season the play-by-play archive does not cover yet. One request per
game day, cached; rerun to pick up new games. The API returns at most 500
lineups a day, so on the busiest days a few of the briefest lineups are missing.

Usage: python data/download_current_season.py 2026      (2026 means 2026-27)

Unlike play-by-play this does not say which lineup faced which, so it feeds
models/current_season_check.py and not the main model.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

CACHE_DIR = Path(__file__).parent / "cache"
API_URL = "https://api.pbpstats.com"
SECONDS_BETWEEN_REQUESTS = 4
KEPT_FIELDS = ("EntityId", "TeamId", "OffPoss", "DefPoss", "Points")


def _request_json(path: str, **parameters) -> dict:
    for attempt in range(6):
        response = requests.get(f"{API_URL}/{path}", params=parameters, timeout=120)
        if response.status_code == 200:
            return response.json()
        if response.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(10 * 2 ** attempt)
    response.raise_for_status()
    raise RuntimeError(f"No data for {path}")


def download_lineup_results(season: int) -> pd.DataFrame:
    """One row per game and five-man lineup."""
    folder = CACHE_DIR / f"lineup_days_{season}"
    folder.mkdir(parents=True, exist_ok=True)
    query = {"Season": f"{season}-{(season + 1) % 100:02d}", "SeasonType": "Regular Season"}
    games_by_day = {}
    for game in _request_json("get-games/nba", **query)["results"]:
        games_by_day.setdefault(game["Date"], []).append(game)

    def is_complete(day):
        path = folder / f"{day}.json"
        return path.exists() and len(json.loads(path.read_text())["games"]) == len(games_by_day[day])

    missing = [day for day in sorted(games_by_day) if not is_complete(day)]
    print(f"{sum(map(len, games_by_day.values()))} finished games, {len(missing)} days to download", flush=True)
    for day in missing:
        lineups = _request_json("get-totals/nba", Type="Lineup", FromDate=day, ToDate=day,
                                **query)["multi_row_table_data"]
        slim = [{field: row.get(field, 0) for field in KEPT_FIELDS} for row in lineups]
        (folder / f"{day}.json").write_text(json.dumps({"games": games_by_day[day], "lineups": slim}))
        time.sleep(SECONDS_BETWEEN_REQUESTS)
    return read_lineup_results(season)


def read_lineup_results(season: int) -> pd.DataFrame:
    rows = []
    for path in sorted((CACHE_DIR / f"lineup_days_{season}").glob("*.json")):
        day = json.loads(path.read_text())
        # A team plays at most once a day, so team + day identifies the game.
        game_of_team = {}
        for game in day["games"]:
            game_of_team[game["HomeTeamId"]] = (int(game["GameId"]), 1, game["HomeTeamAbbreviation"])
            game_of_team[game["AwayTeamId"]] = (int(game["GameId"]), 0, game["AwayTeamAbbreviation"])
        for lineup in day["lineups"]:
            game_id, home, team = game_of_team[str(lineup["TeamId"])]
            rows.append({"game_id": game_id, "home": home, "team": team,
                         "players": tuple(sorted(int(player) for player in lineup["EntityId"].split("-"))),
                         "offensive_possessions": lineup["OffPoss"],
                         "defensive_possessions": lineup["DefPoss"], "points_scored": lineup["Points"]})
    results = pd.DataFrame(rows)
    # The source occasionally lists six players after a missed substitution.
    return results[results.players.map(len) == 5].reset_index(drop=True)


if __name__ == "__main__":
    print(len(download_lineup_results(int(sys.argv[1]))), "lineup rows")
