"""
data/export_archetype_inputs.py
===============================
Writes the lineup-based inputs that nba_player_archetypes needs, from this
project's reconstructed possessions:

  player_game_possessions.parquet   offensive and defensive possessions per player and game
  player_game_starts.parquet        the ten starters of each game
  shared_floor_possessions.parquet  how often each defender faced each offensive player
  player_names.parquet              full names

The archive files (cdnnba_*, matchups_*) are downloaded separately; see
nba_player_archetypes/README.md.

Usage: python data/export_archetype_inputs.py [output folder]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
from nba_api.stats.static import players as player_directory

from data.build_possessions import load_all_seasons
from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS

SEASONS = range(2020, 2026)
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "nba_player_archetypes" / "data" / "cache"


def player_game_possessions(possessions):
    counts = [possessions.melt(["season", "gameId"], columns, value_name="player_id")
              .groupby(["season", "gameId", "player_id"]).size().rename(name)
              for columns, name in ((OFFENSE_COLUMNS, "offensive_possessions"), (DEFENSE_COLUMNS, "defensive_possessions"))]
    table = pd.concat(counts, axis=1).fillna(0).astype(int).reset_index()
    return table.rename(columns={"gameId": "game_id"}).sort_values(["season", "game_id", "player_id"], ignore_index=True)


def player_game_starts(possessions):
    opening = possessions[~possessions.gameId.duplicated()]
    starters = opening[OFFENSE_COLUMNS + DEFENSE_COLUMNS].values
    return pd.DataFrame({"season": np.repeat(opening.season.values, 10),
                         "game_id": np.repeat(opening.gameId.values, 10), "player_id": starters.ravel()})


def shared_floor_possessions(possessions):
    tables = []
    for season, rows in possessions.groupby("season"):
        faced = pd.DataFrame({
            "game_id": np.repeat(rows.gameId.values, 25),
            "defender_id": np.tile(rows[DEFENSE_COLUMNS].values, (1, 5)).ravel(),
            "offensive_player_id": np.repeat(rows[OFFENSE_COLUMNS].values, 5, axis=1).ravel()})
        faced = faced.groupby(["game_id", "defender_id", "offensive_player_id"]).size().rename("shared_possessions").reset_index()
        faced.insert(0, "season", season)
        tables.append(faced)
    return pd.concat(tables, ignore_index=True)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    possessions, _ = load_all_seasons(SEASONS)
    names = pd.DataFrame([(player["id"], player["full_name"]) for player in player_directory.get_players()],
                         columns=["player_id", "full_name"])
    for name, table in {"player_game_possessions": player_game_possessions(possessions),
                        "player_game_starts": player_game_starts(possessions),
                        "shared_floor_possessions": shared_floor_possessions(possessions),
                        "player_names": names}.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
        print(f"{name}: {len(table):,} rows")


if __name__ == "__main__":
    main()
