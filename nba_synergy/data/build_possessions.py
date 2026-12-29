"""
data/build_possessions.py
=========================
Turns play-by-play into one row per possession, with the five offensive and
five defensive players, plus per-player counting stats for the archetypes.

  * Starters are the players whose first substitution is "out" (or who act
    without ever being substituted). The feed logs between-period subs too,
    so lineups can be carried through the whole game.
  * A possession is a run of offensive events by one team within a period.
  * Its lineup is the one on the floor at the last live-ball event, so subs
    made between free throws do not steal credit for the points.
  * Technical free throws are ignored.
  * `margin` is the offense's lead when the possession starts.
  * Points are also split by what created them (see `points_in_parts`): turnovers,
    the looks before any offensive rebound, second chances, and whether shots went in.
    A look is worth what the league scores on such shots that season.
"""

import numpy as np
import pandas as pd
from nba_api.stats.static import players as player_directory   # bundled list, no network

from data.download_play_by_play import CACHE_DIR, load_play_by_play
from data.older_play_by_play import load_older_play_by_play

FIRST_SEASON_OF_NEWER_FEED = 2020
SHOT_COLUMNS = ["possession", "shooter_id", "worth", "style", "distance", "league_value", "made", "assisted"]
SHOTS = {"2pt", "3pt", "heave"}


def _find_starters(events) -> dict:
    """team -> set of starters, from the direction of each player's first substitution."""
    first_substitution, appeared = {}, {}
    for event in events:
        if event.personId <= 0 or event.teamId != event.teamId:
            continue
        key = (event.teamId, event.personId)
        if event.actionType == "substitution":
            first_substitution.setdefault(key, event.subType)
        # Bench players can be charged technicals or ejected without playing.
        elif not (event.subType == "technical" or event.actionType == "ejection"):
            appeared[key] = True
    result = {}
    for key, direction in first_substitution.items():
        if direction == "out":
            result.setdefault(key[0], set()).add(key[1])
    for key in appeared:
        if key not in first_substitution:
            result.setdefault(key[0], set()).add(key[1])
    return result


def _is_technical(event) -> bool:
    return "technical" in str(event.descriptor) or "technical" in str(event.qualifiers)


def shot_style(shots: pd.DataFrame) -> np.ndarray:
    """Coarse kind of shot. Finer labels such as "bank" or "finger roll" are ignored: some are
    recorded mostly when the shot goes in, which would hide luck inside the value of a look."""
    label = shots.descriptor.fillna("").str.lower()
    kind = shots.subType.fillna("").str.lower()
    return np.select(
        [kind == "dunk", label.str.contains("tip"), label.str.contains("alley-oop|cutting|putback"),
         label.str.contains("pullup|step back"), (kind == "hook") | label.str.contains("turnaround|fadeaway"),
         label.str.contains("driving|running")],
        ["dunk", "tip", "cut, lob or putback", "pull-up or step-back", "hook, turnaround or fadeaway", "drive"],
        "other")


def value_of_attempts(events: pd.DataFrame, prior_shots: float = 100.0) -> pd.Series:
    """League-average points of every shot (kind x distance) and free throw; 0 for other events."""
    value = pd.Series(0.0, index=events.index)
    shots = events[events.actionType.isin(SHOTS)]
    worth = np.where(shots.actionType == "2pt", 2, 3)
    made = (shots.shotResult == "Made").values.astype(float)
    distance = shots.shotDistance.fillna(0).clip(0, 40).values // 2
    table = pd.DataFrame({"worth": worth, "distance": distance, "style": shot_style(shots), "made": made})
    by_distance = table.groupby(["worth", "distance"]).made.transform("mean")
    same_kind = table.groupby(["worth", "distance", "style"]).made
    rate = (same_kind.transform("sum") + prior_shots * by_distance) / (same_kind.transform("size") + prior_shots)
    value[shots.index] = worth * rate.values
    free_throws = events[(events.actionType == "freethrow") & ~events.descriptor.astype(str).str.contains("technical")]
    value[free_throws.index] = (free_throws.shotResult == "Made").mean()
    return value


def _parse_game(game_events: pd.DataFrame, season: int, substitutions_are_complete=False):
    """With `substitutions_are_complete` every lineup, the opening ones included, is built from
    substitutions alone (data/older_play_by_play.py writes them)."""
    events = list(game_events.itertuples(index=False))
    if substitutions_are_complete:
        on_floor = {event.teamId: set() for event in events if event.actionType == "substitution"}
    else:
        on_floor = _find_starters(events)
    if len(on_floor) != 2 or any(len(players) != 5 for players in on_floor.values() if not substitutions_are_complete):
        return None
    teams = list(on_floor)

    # Home team: whichever team's scoring moves scoreHome.
    home_team, previous_home_score = None, 0
    for event in events:
        if event.actionType in SHOTS | {"freethrow"} and event.shotResult == "Made":
            home_team = event.teamId if event.scoreHome > previous_home_score else next(t for t in teams if t != event.teamId)
            break

    possessions, current, incomplete_lineups = [], None, 0
    home_lead_before = home_lead_after = 0                       # home margin before / after this event
    for event in events:
        action = event.actionType
        home_lead_before, home_lead_after = home_lead_after, event.scoreHome - event.scoreAway
        if action == "substitution":
            players = on_floor[event.teamId]
            (players.add if event.subType == "in" else players.discard)(event.personId)
            continue
        if action in SHOTS or action == "turnover" or (action == "rebound" and event.subType == "offensive") \
                or (action == "freethrow" and not _is_technical(event)):
            offense_team = event.teamId
            if offense_team not in on_floor:
                continue
            if current is None or current["offense_team"] != offense_team or current["period"] != event.period:
                if current is not None:
                    possessions.append(current)
                current = dict(offense_team=offense_team, period=event.period, pts=0, fga=0, fg3a=0, fg3m=0,
                           rim=0, tov=0, oreb=0, miss=0, fta=0, lineup=None,
                           first_chance_value=0.0, second_chance_value=0.0, first_chance_turnover=0,
                           pullup_shots=0, set_threes=0, second_chance=False, shots=[],
                           margin=home_lead_before if offense_team == home_team else -home_lead_before)
            if action != "freethrow" or current["lineup"] is None:
                defense_team = next(t for t in teams if t != offense_team)
                current["lineup"] = (tuple(sorted(on_floor[offense_team])), tuple(sorted(on_floor[defense_team])))
            made = event.shotResult == "Made"
            current["second_chance_value" if current["second_chance"] else "first_chance_value"] += event.league_value
            if action in SHOTS:
                three = action != "2pt"
                pullup = event.shot_style == "pull-up or step-back"
                current["pullup_shots"] += pullup
                current["set_threes"] += three and not pullup
                current["shots"].append((event.personId, 3 if three else 2, event.shot_style, event.shotDistance,
                                         event.league_value, made, event.assistPersonId == event.assistPersonId))
                current["fga"] += 1
                current["fg3a"] += three
                current["fg3m"] += three and made
                current["rim"] += (not three) and event.shotDistance <= 4
                current["pts"] += (3 if three else 2) * made
                current["miss"] += not made
            elif action == "freethrow":
                current["pts"] += made
                current["fta"] += 1
            elif action == "turnover":
                current["tov"] += 1
                current["first_chance_turnover"] = int(not current["second_chance"])
            else:
                current["oreb"] += 1
                # The feed also logs a "rebound" after a missed first free throw; the ball is dead then.
                current["second_chance"] |= "deadball" not in str(event.qualifiers)
    if current is not None:
        possessions.append(current)

    result, shots = [], []
    for possession in possessions:
        offense, defense = possession.pop("lineup")
        possession.pop("second_chance")
        possession_shots = possession.pop("shots")
        if len(offense) != 5 or len(defense) != 5:
            incomplete_lineups += 1
            continue
        possession.update(home=int(possession["offense_team"] == home_team), **{f"offense_player_{i}": x for i, x in enumerate(offense)},
                 **{f"defense_player_{i}": x for i, x in enumerate(defense)})
        shots += [(len(result), *shot) for shot in possession_shots]
        result.append(possession)
    game_possessions = pd.DataFrame(result)
    game_possessions.insert(0, "gameId", events[0].gameId)
    game_possessions.insert(0, "season", season)
    game_possessions.attrs["incomplete_lineups"] = incomplete_lineups
    game_possessions.attrs["shots"] = pd.DataFrame(shots, columns=SHOT_COLUMNS)
    return game_possessions


def _player_counts(events: pd.DataFrame) -> pd.DataFrame:
    """Counting stats per player from the event rows."""
    is_shot = events.actionType.isin(SHOTS)
    shots = events[is_shot].copy()
    descriptor = shots.descriptor.fillna("").str.lower()
    shot_type = shots.subType.fillna("").str.lower()
    three = shots.actionType != "2pt"
    made = shots.shotResult == "Made"
    rim = ~three & (shots.shotDistance <= 4)
    pullup = descriptor.str.contains("pullup|step back")
    assisted_rim_play = descriptor.str.contains("alley-oop|cutting|putback|tip") | ((shot_type == "dunk") & ~descriptor.str.contains("driving|running"))
    shot_flags = {
        "fga": is_shot[is_shot].astype(int), "fg3a": three, "fg3m": three & made, "fgm": made,
        "rim_attempts": rim, "rim_makes": rim & made,
        "midrange_attempts": ~three & (shots.shotDistance >= 10),
        "corner_threes": three & (shots.xLegacy.abs() >= 218) & (shots.yLegacy <= 92),
        "pullup_threes": three & pullup, "pullup_twos": ~three & pullup,
        "drives": descriptor.str.contains("driving"),
        "cuts_lobs_putbacks": assisted_rim_play,     # rolls, cuts, lobs, putbacks
        "post_up_shots": (shot_type == "hook") | descriptor.str.contains("turnaround|fadeaway|hook"),
        "assisted_makes": made & shots.assistPersonId.notna(),
    }
    counts = pd.DataFrame({k: v.astype(int).values for k, v in shot_flags.items()})
    counts["personId"] = shots.personId.values
    counts = counts.groupby("personId").sum()

    def count(mask, col="personId"):
        x = events.loc[mask, col].dropna().astype("int64")
        return x[x > 0].value_counts()

    is_free_throw = events.actionType == "freethrow"
    counts = counts.join(pd.DataFrame({
        "fta": count(is_free_throw), "ftm": count(is_free_throw & (events.shotResult == "Made")),
        "tov": count(events.actionType == "turnover"),
        "oreb": count((events.actionType == "rebound") & (events.subType == "offensive")),
        "dreb": count((events.actionType == "rebound") & (events.subType == "defensive")),
        "stl": count(events.actionType == "steal"), "blk": count(events.actionType == "block"),
        "ast": count(is_shot & events.assistPersonId.notna(), "assistPersonId"),
        "assists_on_threes": count(is_shot & (events.actionType != "2pt") & events.assistPersonId.notna(), "assistPersonId"),
    }), how="outer").fillna(0)
    named = events[(events.personId > 0) & events.playerNameI.notna()]
    full_names = {p["id"]: p["full_name"] for p in player_directory.get_players()}
    initials = named.groupby("personId").playerNameI.agg(lambda x: x.mode().iloc[0])
    counts["name"] = [full_names.get(i, initials.get(i)) for i in counts.index]
    counts["team"] = named.groupby("personId").teamTricode.agg(lambda x: x.mode().iloc[0])
    return counts.rename_axis("player_id").reset_index()


def build_season_possessions(season: int):
    """Returns (possessions, player_counts), cached as parquet."""
    possessions_path = CACHE_DIR / f"possessions_{season}.parquet"
    counts_path = CACHE_DIR / f"players_{season}.parquet"
    if possessions_path.exists() and counts_path.exists() and _shots_path(season).exists():
        return pd.read_parquet(possessions_path), pd.read_parquet(counts_path)
    older = season < FIRST_SEASON_OF_NEWER_FEED
    events = load_older_play_by_play(season) if older else load_play_by_play(season)
    possessions, counts, shots = possessions_from_events(events, season, substitutions_are_complete=older)
    possessions.to_parquet(possessions_path, index=False)
    counts.to_parquet(counts_path, index=False)
    shots.to_parquet(_shots_path(season), index=False)
    return possessions, counts


def _shots_path(season):
    return CACHE_DIR / f"shots_{season}.parquet"


def load_shots(seasons) -> pd.DataFrame:
    """Every shot, with `possession` = its row in the possessions of the same seasons, loaded in the same order."""
    tables, first_row = [], 0
    for season in seasons:
        possessions, _ = build_season_possessions(season)
        shots = pd.read_parquet(_shots_path(season))
        tables.append(shots.assign(season=season, possession=shots.possession + first_row))
        first_row += len(possessions)
    return pd.concat(tables, ignore_index=True)


def possessions_from_events(events: pd.DataFrame, season: int, substitutions_are_complete=False):
    """(possessions, player_counts, shots) from a season of play-by-play in the live-data format."""
    events = events.assign(league_value=value_of_attempts(events), shot_style=shot_style(events))
    games, shots, first_row, dropped, incomplete_lineups = [], [], 0, 0, 0
    for _, game_events in events.groupby("gameId", sort=False):
        game_possessions = _parse_game(game_events, season, substitutions_are_complete)
        if game_possessions is None:
            dropped += 1
            continue
        incomplete_lineups += game_possessions.attrs["incomplete_lineups"]
        game_shots = game_possessions.attrs["shots"]
        shots.append(game_shots.assign(possession=game_shots.possession + first_row))
        first_row += len(game_possessions)
        game_possessions.attrs = {}
        games.append(game_possessions)
    possessions = pd.concat(games, ignore_index=True)
    counts = _player_counts(events)
    counts.insert(0, "season", season)
    print(f"  [{season}] {len(games)} games ({dropped} dropped), {len(possessions):,} possessions "
          f"({incomplete_lineups} without a clean ten), {possessions.pts.mean()*100:.1f} pts/100, "
          f"{len(possessions)/len(games)/2:.1f} poss/team/game")
    return possessions, counts, pd.concat(shots, ignore_index=True)


def load_all_seasons(seasons):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(build_season_possessions, seasons))
    return (pd.concat([result[0] for result in results], ignore_index=True),
            pd.concat([result[1] for result in results], ignore_index=True))


PARTS = {"turnovers": "losing the ball before getting a look",
         "looks": "how good the first looks were (kind of shot, distance, free throws)",
         "second_chances": "looks after an offensive rebound",
         "shots_going_in": "making or missing compared with the league on the same looks"}


def points_in_parts(possessions: pd.DataFrame) -> pd.DataFrame:
    """Four columns that add up to each possession's points, less a constant per season.

    A turnover costs what an average possession without one gets from its first looks.
    """
    turnover = possessions.first_chance_turnover
    kept_ball = possessions.first_chance_value.where(turnover == 0)
    usual_look = kept_ball.groupby(possessions.season).transform("mean")
    return pd.DataFrame({"turnovers": -usual_look * turnover,
                         "looks": possessions.first_chance_value + usual_look * turnover - usual_look,
                         "second_chances": possessions.second_chance_value,
                         "shots_going_in": possessions.pts - possessions.first_chance_value - possessions.second_chance_value})
