"""Makes and misses as player-game measures. Used only with `include_results`.

Nothing here chooses which results matter. Every shot word is split by its result, and
opponents' shooting is recorded for twos and threes; the learned distance does the rest.
"""
import numpy as np
import pandas as pd

MADE_AND_MISSED = "made and missed"
ATTEMPTS_AND_EXTRA_MAKES = "attempts and makes above league average"
ENCODINGS = (MADE_AND_MISSED, ATTEMPTS_AND_EXTRA_MAKES)
ROLES_WITH_RESULTS = ("shoots", "shoots_free_throw")
OPPONENT_RESULTS = ("made 2pt", "missed 2pt", "made 3pt", "missed 3pt")


def shuffle_within(values, groups, random):
    """Permute `values` inside each group."""
    codes = pd.factorize(groups)[0]
    order, shuffled = np.argsort(codes, kind="stable"), np.lexsort((random.random(len(codes)), codes))
    result = values.copy()
    result[order] = values[shuffled]
    return result


def result_roles(shots, events, own_rebounds, with_player, shuffle_seed):
    """Events left out of the style-only version because they reveal a shot's result."""
    free_throws = events[events.actionType == "freethrow"]
    free_throws = free_throws[free_throws.shotResult.isin(["Made", "Missed"])]
    blocked = shots[shots.blockPersonId > 0]
    if shuffle_seed is not None:
        random = np.random.default_rng([shuffle_seed, 1])
        misses = shots[(shots.shotResult == "Missed") & (shots.personId > 0)]
        blocked = _give_to_random_misses(blocked, misses, ["season", "actionType", "subType"],
                                         ["season", "actionType", "subType"], random)
        own_rebounds = _give_to_random_misses(own_rebounds, misses, ["season", "missed_actionType", "missed_subType"],
                                              ["season", "actionType", "subType"], random)
    return {"is_blocked": with_player(blocked, "personId", "is_blocked"),
            "rebounds_own_miss": with_player(own_rebounds, "personId", "rebounds_own_miss"),
            "shoots_free_throw": with_player(free_throws, "personId", "shoots_free_throw")}


def _give_to_random_misses(rows, misses, row_keys, miss_keys, random):
    """Hand each event to the shooter of a random miss of the same kind and season."""
    pools = {key: index for key, index in misses.reset_index(drop=True).groupby(miss_keys, sort=False).indices.items()}
    people, games = misses.personId.values, misses.gameId.values
    rows = rows.reset_index(drop=True)
    person, game = np.zeros(len(rows), "int64"), rows.gameId.values.copy()
    for key, index in rows.groupby(row_keys, sort=False).indices.items():
        if key in pools:
            drawn = random.choice(pools[key], len(index), replace=len(index) > len(pools[key]))
            person[index], game[index] = people[drawn], games[drawn]
    return rows.assign(personId=person, gameId=game)


def split_by_result(table, role_events, encoding, shuffle_seed):
    """Add the result to each shot word, or keep the word and count makes above average.

    With `shuffle_seed`, makes are dealt out at random among all shots with the same word and
    season: every player keeps his shots and loses his accuracy.
    """
    word = table.word.astype(object)
    made = (role_events.shotResult.values == "Made").astype(float)
    group = table.season.astype(str) + "~" + word.astype(str)
    if shuffle_seed is not None:
        made = shuffle_within(made, group, np.random.default_rng([shuffle_seed, 2]))
    if encoding == ATTEMPTS_AND_EXTRA_MAKES:
        extra = made - pd.Series(made).groupby(group.values).transform("mean").values
        return table.assign(extra_makes=np.where(word.notna(), extra, 0.0))
    if encoding != MADE_AND_MISSED:
        raise ValueError(f"unknown encoding: {encoding}")
    named = word + np.where(made == 1, " | made", " | missed")
    return table.assign(word=named.where(word.notna()).astype("category"), extra_makes=0.0)


def _shot_results(matchups):
    threes, threes_made = matchups.matchup_three_pointers_attempted.values, matchups.matchup_three_pointers_made.values
    twos_made = matchups.matchup_field_goals_made.values - threes_made
    twos = matchups.matchup_field_goals_attempted.values - threes
    return np.column_stack([twos_made, twos - twos_made, threes_made, threes - threes_made]).astype(float)


def usual_results(matchups):
    """Each shooter's season results per matchup possession, whoever guarded him."""
    counted = matchups[matchups.partial_possessions > 0]
    table = pd.DataFrame(_shot_results(counted), columns=OPPONENT_RESULTS)
    table["possessions"] = counted.partial_possessions.values
    totals = table.groupby([counted.season.values, counted.offensive_player_id.values]).sum()
    return totals[list(OPPONENT_RESULTS)].div(totals.possessions, axis=0)


def opponent_result_sums(matchups, usual, lookup, row_count, random=None):
    """Results of guarded opponents minus what the same shooters usually do, by defender-game.

    With `random`, results are redrawn as pure luck around the shooter's usual rate.
    """
    counted = matchups[matchups.partial_possessions > 0]
    keys = pd.MultiIndex.from_arrays([counted.season, counted.offensive_player_id])
    expected = usual.reindex(keys).fillna(0).values * counted.partial_possessions.values[:, None]
    actual = _shot_results(counted) if random is None else random.poisson(expected).astype(float)
    rows = lookup(counted.game_id, counted.defender_id)
    known = rows >= 0
    return np.column_stack([np.bincount(rows[known], (actual - expected)[known, column], minlength=row_count)
                            for column in range(len(OPPONENT_RESULTS))])
