"""
data/older_play_by_play.py
==========================
Seasons before 2020-21, from the older stats.nba.com play-by-play (same public
archive, shufinskiy/nba_data). The events are rewritten in the layout of the newer
feed, so data/build_possessions.py reads both in the same way.

What the older feed lacks, and what is done about it:
  * Offensive or defensive rebound: whoever missed last decides.
  * Who starts each period (only substitutions during play are logged): a player
    starts a period if he does anything in it before being substituted in. If that
    does not give five players, that team's possessions are dropped until
    substitutions complete the five.
  * Shot location and kind come from the shot-chart file of the same season.
On two seasons that both feeds cover, 99.9% of possessions have the same five players.
"""

import tarfile
import urllib.request

import numpy as np
import pandas as pd

from data.download_play_by_play import BASE_URL, CACHE_DIR, COLUMNS

MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, VIOLATION, SUBSTITUTION, JUMP_BALL = 1, 2, 3, 4, 5, 6, 7, 8, 10
TECHNICAL_FREE_THROWS = {16, 21, 22}
# Fouls that only a player on the floor can commit (technicals can be charged to the bench).
FOULS_ON_THE_FLOOR = {1, 2, 3, 4, 5, 6, 9, 10, 14, 15, 17, 26, 27, 28, 31}
OFFENSIVE_FOULS = {4, 26}
HOME_TEAM, AWAY_TEAM, HOME_PLAYER, AWAY_PLAYER = 2, 3, 4, 5


def _read_archive(name: str, columns) -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    archive = CACHE_DIR / f"{name}.tar.xz"
    if not archive.exists():
        print(f"  [fetch] {name}")
        partial_download = archive.with_suffix(".partial_download")
        urllib.request.urlretrieve(f"{BASE_URL}/{archive.name}", partial_download)
        partial_download.rename(archive)
    with tarfile.open(archive) as archive_file:
        return pd.read_csv(archive_file.extractfile(f"{name}.csv"), usecols=columns, low_memory=False)


def _shot_labels(action_type: pd.Series):
    """"Driving Reverse Layup Shot" -> kind "Layup", label "driving reverse"."""
    text = action_type.fillna("").str.lower().str.replace("pull-up", "pullup").str.replace("alley oop", "alley-oop")
    kind = np.select([text.str.contains("dunk"), text.str.contains("layup"), text.str.contains("hook")],
                     ["DUNK", "Layup", "Hook"], "Jump Shot")
    label = text.str.replace(r"\b(shot|layup|dunk|hook|jump)\b", "", regex=True).str.split().str.join(" ")
    return kind, label.where(label != "")


def _players_on_the_floor(event):
    """Players (with team) whom this event proves to be on the floor."""
    kind = event.EVENTMSGTYPE
    if kind == FREE_THROW and event.EVENTMSGACTIONTYPE in TECHNICAL_FREE_THROWS:
        return ()
    if kind == FOUL and event.EVENTMSGACTIONTYPE not in FOULS_ON_THE_FLOOR:
        return ()
    if kind not in (MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, VIOLATION, JUMP_BALL):
        return ()
    return [(player, team) for player, team, person in (
        (event.PLAYER1_ID, event.PLAYER1_TEAM_ID, event.PERSON1TYPE), (event.PLAYER2_ID, event.PLAYER2_TEAM_ID, event.PERSON2TYPE),
        (event.PLAYER3_ID, event.PLAYER3_TEAM_ID, event.PERSON3TYPE)) if person in (HOME_PLAYER, AWAY_PLAYER) and team == team]


def period_starters(period_events) -> dict:
    """team -> players on the floor when the period starts."""
    first_seen, came_in_at = {}, {}
    for event in period_events:
        if event.EVENTMSGTYPE == SUBSTITUTION:
            first_seen.setdefault((event.PLAYER1_TEAM_ID, event.PLAYER1_ID), event.PCTIMESTRING)
            key = (event.PLAYER2_TEAM_ID, event.PLAYER2_ID)
            if key not in came_in_at:
                came_in_at[key] = (event.PCTIMESTRING, key in first_seen)
            continue
        for player, team in _players_on_the_floor(event):
            first_seen.setdefault((team, player), event.PCTIMESTRING)
    starters = {}
    for (team, player), clock in first_seen.items():
        entered, seen_before = came_in_at.get((team, player), (None, True))
        # Events of the same second can be logged before the substitution itself.
        if seen_before and entered != clock:
            starters.setdefault(int(team), set()).add(int(player))
    return starters


def _between_period_substitutions(events: pd.DataFrame) -> list:
    """Substitutions that turn the five who ended one period into the five who start the next."""
    needed = ["GAME_ID", "PERIOD", "PCTIMESTRING", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "order"] + [
        f"{field}" for i in (1, 2, 3) for field in (f"PERSON{i}TYPE", f"PLAYER{i}_ID", f"PLAYER{i}_TEAM_ID")]
    rows = []
    for _, game in events[needed].groupby("GAME_ID", sort=False):
        on_floor = {}
        for period, period_table in game.groupby("PERIOD", sort=False):
            period_events = list(period_table.itertuples(index=False))
            starters = period_starters(period_events)
            for team in set(on_floor) | set(starters):
                before, now = on_floor.get(team, set()), starters.get(team, set())
                moves = [("out", player) for player in before - now] + [("in", player) for player in now - before]
                rows += [(period_events[0].GAME_ID, period, period_events[0].PCTIMESTRING, period_events[0].order - .5 + .001 * i,
                          direction, player, team) for i, (direction, player) in enumerate(moves)]
            on_floor = {team: set(players) for team, players in starters.items()}
            for event in period_events:
                if event.EVENTMSGTYPE == SUBSTITUTION and event.PLAYER1_TEAM_ID == event.PLAYER1_TEAM_ID:
                    team = on_floor.setdefault(int(event.PLAYER1_TEAM_ID), set())
                    team.discard(int(event.PLAYER1_ID))
                    team.add(int(event.PLAYER2_ID))
    return rows


def load_older_play_by_play(season: int) -> pd.DataFrame:
    people = [f"{field}" for i in (1, 2, 3) for field in (f"PERSON{i}TYPE", f"PLAYER{i}_ID", f"PLAYER{i}_TEAM_ID")]
    raw = _read_archive(f"nbastats_{season}", ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING",
                                               "HOMEDESCRIPTION", "VISITORDESCRIPTION", "SCORE", "PLAYER1_NAME",
                                               "PLAYER1_TEAM_ABBREVIATION", *people])
    shots = _read_archive(f"shotdetail_{season}", ["GAME_ID", "GAME_EVENT_ID", "ACTION_TYPE", "SHOT_TYPE", "LOC_X", "LOC_Y"])
    raw = raw.drop_duplicates(["GAME_ID", "EVENTNUM"]).reset_index(drop=True)
    raw = raw.merge(shots.drop_duplicates(["GAME_ID", "GAME_EVENT_ID"]).rename(columns={"GAME_EVENT_ID": "EVENTNUM"}),
                    on=["GAME_ID", "EVENTNUM"], how="left")
    raw["order"] = np.arange(len(raw), dtype=float)              # the file is in playing order
    code, detail = raw.EVENTMSGTYPE, raw.EVENTMSGACTIONTYPE
    text = raw.HOMEDESCRIPTION.fillna("") + " " + raw.VISITORDESCRIPTION.fillna("")

    is_player = raw.PERSON1TYPE.isin([HOME_PLAYER, AWAY_PLAYER])
    team = raw.PLAYER1_TEAM_ID.where(is_player, raw.PLAYER1_ID.where(raw.PERSON1TYPE.isin([HOME_TEAM, AWAY_TEAM])))
    score = raw.SCORE.str.split(" - ", expand=True).astype(float).groupby(raw.GAME_ID).ffill().fillna(0)

    missed = code.eq(MISSED) | (code.eq(FREE_THROW) & text.str.contains("MISS "))
    missed_by = team.where(missed).groupby(raw.GAME_ID).ffill()
    is_shot, is_three = code.isin([MADE, MISSED]), raw.SHOT_TYPE.eq("3PT Field Goal") | (raw.SHOT_TYPE.isna() & text.str.contains("3PT"))
    shot_kind, shot_label = _shot_labels(raw.ACTION_TYPE)
    technical = code.eq(FREE_THROW) & detail.isin(TECHNICAL_FREE_THROWS)
    technical_foul = code.eq(FOUL) & ~detail.isin(FOULS_ON_THE_FLOOR)

    events = pd.DataFrame({
        "gameId": raw.GAME_ID, "orderNumber": raw.order, "period": raw.PERIOD, "clock": raw.PCTIMESTRING,
        "actionType": np.select([is_shot & is_three, is_shot, code.eq(FREE_THROW), code.eq(REBOUND), code.eq(TURNOVER), code.eq(FOUL),
                                 code.eq(VIOLATION), code.eq(SUBSTITUTION)],
                                ["3pt", "2pt", "freethrow", "rebound", "turnover", "foul", "violation", "substitution"], "other"),
        "subType": np.select([is_shot, code.eq(REBOUND), technical_foul, code.eq(FOUL) & detail.isin(OFFENSIVE_FOULS), code.eq(SUBSTITUTION)],
                             [shot_kind, np.where(team == missed_by, "offensive", "defensive"), "technical", "offensive", "out"], ""),
        "descriptor": shot_label.where(is_shot, np.where(technical, "technical", None)),
        "qualifiers": np.where(code.eq(REBOUND) & detail.eq(1), "deadball", None),
        "personId": raw.PLAYER1_ID.where(is_player, 0), "playerNameI": raw.PLAYER1_NAME.where(is_player), "teamId": team,
        "teamTricode": raw.PLAYER1_TEAM_ABBREVIATION, "shotDistance": np.hypot(raw.LOC_X, raw.LOC_Y) / 10,
        "shotResult": np.where(is_shot | code.eq(FREE_THROW), np.where(missed, "Missed", "Made"), None),
        "xLegacy": raw.LOC_X, "yLegacy": raw.LOC_Y,
        "assistPersonId": raw.PLAYER2_ID.where(code.eq(MADE) & raw.PERSON2TYPE.isin([HOME_PLAYER, AWAY_PLAYER])),
        "stealPersonId": raw.PLAYER2_ID.where(code.eq(TURNOVER) & raw.PERSON2TYPE.isin([HOME_PLAYER, AWAY_PLAYER])),
        "blockPersonId": raw.PLAYER3_ID.where(code.eq(MISSED) & raw.PERSON3TYPE.isin([HOME_PLAYER, AWAY_PLAYER])),
        "foulDrawnPersonId": raw.PLAYER2_ID.where(code.eq(FOUL) & raw.PERSON2TYPE.isin([HOME_PLAYER, AWAY_PLAYER])),
        "scoreHome": score[1], "scoreAway": score[0]})

    def second_row(mask, number, action, sub_type, offset):
        """The other player of the same event, as the newer feed logs him: on a row of his own."""
        return events[mask].assign(orderNumber=events.orderNumber[mask] + offset, actionType=action, subType=sub_type, descriptor=None,
                                   qualifiers=None, personId=raw[f"PLAYER{number}_ID"][mask], teamId=raw[f"PLAYER{number}_TEAM_ID"][mask],
                                   playerNameI=None, teamTricode=None, shotResult=None, assistPersonId=np.nan)

    came_in = second_row(code.eq(SUBSTITUTION), 2, "substitution", "in", .1)
    steals = second_row(code.eq(TURNOVER) & raw.PERSON2TYPE.isin([HOME_PLAYER, AWAY_PLAYER]), 2, "steal", "", .1)
    blocks = second_row(code.eq(MISSED) & raw.PERSON3TYPE.isin([HOME_PLAYER, AWAY_PLAYER]), 3, "block", "", .1)
    between = pd.DataFrame(_between_period_substitutions(raw), columns=["gameId", "period", "clock", "orderNumber", "subType", "personId", "teamId"])
    between["actionType"] = "substitution"
    events = pd.concat([events, came_in, steals, blocks, between], ignore_index=True)
    events = events[events.teamId.notna() | events.actionType.isin(["other"])]
    events = events.sort_values(["gameId", "orderNumber"], kind="stable").reset_index(drop=True)
    # Rows added at a period's start carry the score that stood then.
    events[["scoreHome", "scoreAway"]] = events.groupby("gameId")[["scoreHome", "scoreAway"]].ffill().fillna(0)
    return events[COLUMNS]
