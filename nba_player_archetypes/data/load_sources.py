"""Stream the CSV inside each archive into a typed table, without unpacking to disk."""
import tarfile

import pandas as pd

from config import SOURCE_DIRECTORY

PLAY_BY_PLAY_COLUMNS = [
    "gameId", "orderNumber", "actionNumber", "actionType", "subType", "descriptor", "qualifiers",
    "personId", "teamId", "xLegacy", "yLegacy", "shotDistance", "shotResult", "assistPersonId",
    "stealPersonId", "blockPersonId", "foulDrawnPersonId", "shotActionNumber",
]
# In this file person_id is the OFFENSIVE player and matchups_person_id the DEFENDER.
# models/validation.py re-checks that against play-by-play attempts and blocks.
MATCHUP_COLUMNS = ["game_id", "home_team_id", "team_id", "person_id", "matchups_person_id", "partial_possessions"]
MATCHUP_DIRECTION_CHECK_COLUMNS = ["matchup_field_goals_attempted", "matchup_blocks"]
# Read always, used only by the style-and-results version.
MATCHUP_RESULT_COLUMNS = ["matchup_field_goals_made", "matchup_three_pointers_made", "matchup_three_pointers_attempted"]


def _stream_csv(archive_path, columns):
    with tarfile.open(archive_path) as archive:
        members = [member for member in archive if member.isfile() and member.name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected one CSV in {archive_path}, found {len(members)}")
        return pd.read_csv(archive.extractfile(members[0]), usecols=columns, low_memory=False)


def load_play_by_play(season):
    events = _stream_csv(SOURCE_DIRECTORY / f"cdnnba_{season}.tar.xz", PLAY_BY_PLAY_COLUMNS)
    events = events.sort_values(["gameId", "orderNumber"], kind="stable").reset_index(drop=True)
    for column in PLAY_BY_PLAY_COLUMNS:
        if column.endswith("PersonId") or column in ("personId", "teamId", "shotActionNumber"):
            events[column] = events[column].fillna(0).astype("int64")
    events.insert(0, "season", season)
    return events


def load_matchups(season):
    matchups = _stream_csv(SOURCE_DIRECTORY / f"matchups_{season}.tar.xz",
                           MATCHUP_COLUMNS + MATCHUP_DIRECTION_CHECK_COLUMNS + MATCHUP_RESULT_COLUMNS
                           + ["switches_on", "matchup_potential_assists"])
    matchups.insert(0, "season", season)
    return matchups.rename(columns={
        "person_id": "offensive_player_id", "matchups_person_id": "defender_id",
        "team_id": "offensive_team_id"})


def load_possessions():
    return pd.read_parquet(SOURCE_DIRECTORY / "player_game_possessions.parquet")


def load_shared_floor_possessions():
    """How often each defender and offensive player were on the floor together, per game."""
    return pd.read_parquet(SOURCE_DIRECTORY / "shared_floor_possessions.parquet")


def load_starts():
    """The ten starters of each game. Used to remove and test starting effects, never as a style."""
    return pd.read_parquet(SOURCE_DIRECTORY / "player_game_starts.parquet")


def load_player_names():
    return pd.read_parquet(SOURCE_DIRECTORY / "player_names.parquet").set_index("player_id").full_name
