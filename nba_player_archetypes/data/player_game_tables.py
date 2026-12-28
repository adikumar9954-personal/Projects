"""Additive player-by-game tables, so any subset of games can be summed into a profile."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse

from config import SEASONS
from data.event_vocabulary import SHOT_ACTIONS, build_event_words, build_role_events
from data.results import OPPONENT_RESULTS, opponent_result_sums, usual_results
from data.load_sources import (load_matchups, load_play_by_play, load_possessions,
                               load_shared_floor_possessions, load_starts)

OFFENSIVE_ROLES = ("shoots", "assists", "turns_over", "draws_foul")


@dataclass
class SourceTables:
    events: pd.DataFrame
    matchups: pd.DataFrame
    possessions: pd.DataFrame
    shared_floor: pd.DataFrame
    starts: pd.DataFrame


@dataclass
class PlayerGameTables:
    """Rows of every array are player-games; `player_games.unit` points to the player-season."""
    player_games: pd.DataFrame
    player_seasons: pd.DataFrame
    word_names: list
    word_counts: sparse.csr_matrix            # events per possession
    assist_word_names: list
    assist_counts: sparse.csr_matrix          # shares of teammates' made shots
    teammate_made_shots: np.ndarray
    assisted_type_names: list
    own_made_shots: np.ndarray                # by shot type
    own_assisted_made_shots: np.ndarray
    guarded_type_names: list
    guarded_sums: np.ndarray                  # matchup possessions x (opponent - average opponent on the floor)
    guarding_pattern_names: list
    guarding_pattern_sums: np.ndarray
    matchup_possessions: np.ndarray
    result_leakage: pd.DataFrame
    # Filled only in the style-and-results version.
    extra_make_names: list = field(default_factory=list)
    extra_make_sums: sparse.csr_matrix = None        # makes above the league average for the same shot word
    opponent_result_names: list = field(default_factory=list)
    opponent_result_sums: np.ndarray = None          # when guarded, minus what the same shooters usually do


def load_sources(settings):
    workers = min(3, settings.parallel_workers)
    events = pd.concat(Parallel(workers)(delayed(load_play_by_play)(season) for season in SEASONS), ignore_index=True)
    matchups = pd.concat(Parallel(workers)(delayed(load_matchups)(season) for season in SEASONS), ignore_index=True)
    return SourceTables(events, matchups, load_possessions(), load_shared_floor_possessions(), load_starts())


def _row_lookup(player_games):
    index = pd.MultiIndex.from_frame(player_games[["game_id", "player_id"]])
    return lambda games, players: index.get_indexer(pd.MultiIndex.from_arrays([games, players]))


def _count_matrix(rows, words, row_count):
    known = (rows >= 0) & words.notna().values
    codes, names = pd.factorize(words[known], sort=True)
    counts = sparse.csr_matrix((np.ones(known.sum()), (rows[known], codes)), shape=(row_count, len(names)))
    return counts, list(names)


def _player_teams(events):
    acting = events[(events.personId > 0) & (events.teamId > 0)]
    return acting.groupby(["gameId", "personId", "teamId"]).size().reset_index(name="events") \
        .sort_values("events").drop_duplicates(["gameId", "personId"], keep="last") \
        .set_index(["gameId", "personId"]).teamId


def sum_by_player_season(tables, values, game_weights=None):
    unit = tables.player_games.unit.values
    weights = np.ones(len(unit)) if game_weights is None else game_weights
    adder = sparse.csr_matrix((weights, (unit, np.arange(len(unit)))),
                              shape=(len(tables.player_seasons), len(unit)))
    result = adder @ values
    return result.toarray() if sparse.issparse(result) else np.asarray(result)


def _opponent_tendencies(player_games, player_seasons, general_events, rows, prior_possessions):
    """Season rate of each general offensive event type, standardised within season."""
    counts, names = _count_matrix(rows, general_events, len(player_games))
    adder = sparse.csr_matrix((np.ones(len(player_games)), (player_games.unit, np.arange(len(player_games)))),
                              shape=(len(player_seasons), len(player_games)))
    totals = (adder @ counts).toarray()
    enough = totals.sum(0) >= 1000
    totals, names = totals[:, enough], [name for name, keep in zip(names, enough) if keep]
    possessions = player_seasons.possessions.values.astype(float)
    standardised = np.zeros_like(totals)
    for season in player_seasons.season.unique():
        rows_of_season = (player_seasons.season == season).values
        league = totals[rows_of_season].sum(0) / possessions[rows_of_season].sum()
        rate = (totals[rows_of_season] + prior_possessions * league) / (possessions[rows_of_season, None] + prior_possessions)
        root = np.sqrt(rate)
        weight = possessions[rows_of_season]
        mean = np.average(root, axis=0, weights=weight)
        spread = np.sqrt(np.average((root - mean) ** 2, axis=0, weights=weight))
        standardised[rows_of_season] = (root - mean) / np.where(spread > 0, spread, 1)
    return standardised, names


def _guarding_tables(matchups, shared_floor, tendencies, lookup, player_games, row_count):
    """Who each defender guarded, relative to the opponents on the floor with him.

    Starters mostly face starters. Comparing with the opponents actually on the floor,
    rather than with everyone the other team used, keeps that out of the profile.
    """
    unit = player_games.unit.values

    def by_defender(table, weight_column):
        offence = lookup(table.game_id, table.offensive_player_id)
        defence = lookup(table.game_id, table.defender_id)
        usable = (offence >= 0) & (defence >= 0) & (table[weight_column].values > 0)
        return offence[usable], defence[usable], table[weight_column].values[usable].astype(float)

    offence, defence, shared = by_defender(shared_floor, "shared_possessions")
    adder = sparse.csr_matrix((shared, (defence, np.arange(len(defence)))), shape=(row_count, len(defence)))
    faced_total = np.bincount(defence, shared, minlength=row_count)
    faced = (adder @ tendencies[unit[offence]]) / np.maximum(faced_total, 1)[:, None]

    offence, defence, weight = by_defender(matchups, "partial_possessions")
    known = faced_total[defence] > 0
    offence, defence, weight = offence[known], defence[known], weight[known]
    centred = tendencies[unit[offence]] - faced[defence]
    adder = sparse.csr_matrix((weight, (defence, np.arange(len(defence)))), shape=(row_count, len(defence)))
    variety = np.bincount(defence, weight * (centred ** 2).sum(1), minlength=row_count)
    return adder @ centred, variety[:, None], np.bincount(defence, weight, minlength=row_count)


def build_player_game_tables(sources, settings, shuffle_seed=None):
    """With `shuffle_seed`, builds the null: same volumes and league frequencies, no style."""
    player_games = sources.possessions.copy()
    player_games["possessions"] = player_games.offensive_possessions + player_games.defensive_possessions
    player_games = player_games[player_games.possessions > 0]
    teams = _player_teams(sources.events)
    player_games["team_id"] = teams.reindex(pd.MultiIndex.from_frame(player_games[["game_id", "player_id"]])).values
    player_games = player_games.sort_values(["season", "player_id", "game_id"]).reset_index(drop=True)
    started = pd.MultiIndex.from_frame(sources.starts[["game_id", "player_id"]])
    player_games["started"] = pd.MultiIndex.from_frame(player_games[["game_id", "player_id"]]).isin(started)
    # Odd and even are the player's own first, second, third ... games of the season.
    player_games["is_odd_game"] = player_games.groupby(["season", "player_id"]).cumcount() % 2 == 0
    player_games["unit"] = player_games.groupby(["season", "player_id"]).ngroup()
    player_seasons = player_games.groupby("unit").agg(
        season=("season", "first"), player_id=("player_id", "first"), games=("game_id", "size"),
        possessions=("possessions", "sum"))
    main_team = player_games.groupby(["unit", "team_id"]).possessions.sum().reset_index() \
        .sort_values("possessions").drop_duplicates("unit", keep="last").set_index("unit").team_id
    player_seasons["main_team_id"] = main_team.reindex(player_seasons.index)
    lookup, row_count = _row_lookup(player_games), len(player_games)

    roles = build_role_events(sources.events, settings.events)
    tables, leakage = build_event_words(roles, settings.events, len(SEASONS))
    words = pd.concat([table.astype({"word": object, "general_word": object}) for table in tables], ignore_index=True)
    words["row"] = lookup(words.game_id, words.player_id)
    is_assist = (words.role == "assists").values

    if shuffle_seed is not None:
        # Permuting words within season and denominator group keeps each player-game's
        # event total and each word's league frequency, and destroys everything else.
        random = np.random.default_rng(shuffle_seed)
        group = words.season.values * 2 + is_assist
        order = np.argsort(group, kind="stable")
        shuffled = np.lexsort((random.random(len(words)), group))
        for column in ("word", "general_word", "role", *(["extra_makes"] if "extra_makes" in words else [])):
            values = words[column].values.copy()
            values[order] = values[shuffled]
            words[column] = values

    event_rows = words[~is_assist]
    word_counts, word_names = _count_matrix(event_rows.row.values, event_rows.word, row_count)
    assists = words[is_assist]
    assist_counts, assist_word_names = _count_matrix(assists.row.values, assists.word, row_count)

    # Teammates' made shots while the player was on the floor, estimated from his share
    # of the team's possessions. Makes are used only as the bottom of a share.
    shots = roles["shoots"]
    made = shots[shots.shotResult == "Made"]
    made_rows = lookup(made.gameId, made.player_id)
    general = (made.actionType + " | " + made.subType).values
    type_names = [name for name in sorted(set(general)) if (general == name).sum() >= 1000]
    own_made, own_assisted = np.zeros((row_count, len(type_names))), np.zeros((row_count, len(type_names)))
    assisted = made.assistPersonId.values > 0
    if shuffle_seed is not None:
        for name in type_names:
            assisted[general == name] = random.permutation(assisted[general == name])
    for column, name in enumerate(type_names):
        chosen = (general == name) & (made_rows >= 0)
        own_made[:, column] = np.bincount(made_rows[chosen], minlength=row_count)
        own_assisted[:, column] = np.bincount(made_rows[chosen & assisted], minlength=row_count)
    own_total = np.bincount(made_rows[made_rows >= 0], minlength=row_count)
    team_key = [player_games.game_id, player_games.team_id]
    team_made = pd.Series(own_total).groupby([k.values for k in team_key]).transform("sum").values
    team_possessions = player_games.groupby(["game_id", "team_id"]).possessions.transform("sum").values / 5
    floor_share = np.clip(player_games.possessions.values / team_possessions, 0, 1)
    teammate_made = np.nan_to_num((team_made - own_total) * floor_share)

    offensive = words[words.role.isin(OFFENSIVE_ROLES)]
    tendencies, guarded_names = _opponent_tendencies(
        player_games, player_seasons, offensive.general_word, offensive.row.values, settings.prior_possessions)
    matchups, with_results = sources.matchups, settings.events.include_results
    usual = usual_results(matchups) if with_results else None
    if shuffle_seed is not None:
        # Within a game, each defender keeps his matchup sizes but gets random opponents.
        matchups = matchups.copy()
        key = random.random(len(matchups))
        side = pd.factorize(pd.MultiIndex.from_frame(matchups[["game_id", "offensive_team_id"]]))[0]
        order, shuffled = np.argsort(side, kind="stable"), np.lexsort((key, side))
        opponents = matchups.offensive_player_id.values.copy()
        opponents[order] = matchups.offensive_player_id.values[shuffled]
        matchups["offensive_player_id"] = opponents
        matchups = matchups.groupby(["season", "game_id", "offensive_team_id", "offensive_player_id", "defender_id"],
                                    as_index=False).partial_possessions.sum()
    guarded, pattern, matchup_total = _guarding_tables(matchups, sources.shared_floor, tendencies, lookup, player_games, row_count)

    result_tables = {}
    if with_results:
        luck_seed = settings.events.shuffle_results_seed if shuffle_seed is None else shuffle_seed
        luck = None if luck_seed is None else np.random.default_rng([luck_seed, 3])
        result_tables = {"opponent_result_names": list(OPPONENT_RESULTS),
                         "opponent_result_sums": opponent_result_sums(matchups, usual, lookup, row_count, luck)}
        scored = event_rows[(event_rows.extra_makes.fillna(0) != 0) & (event_rows.row >= 0) & event_rows.word.notna()]
        if len(scored):
            codes, names = pd.factorize(scored.word, sort=True)
            result_tables.update(extra_make_names=list(names), extra_make_sums=sparse.csr_matrix(
                (scored.extra_makes.values, (scored.row.values, codes)), shape=(row_count, len(names))))

    return PlayerGameTables(
        player_games, player_seasons, word_names, word_counts, assist_word_names, assist_counts, teammate_made,
        type_names, own_made, own_assisted, guarded_names, guarded,
        ["variety of opponent types guarded"],
        pattern, matchup_total, leakage, **result_tables)
