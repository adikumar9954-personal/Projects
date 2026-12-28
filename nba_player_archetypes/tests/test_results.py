import numpy as np
import pandas as pd
import pytest

from config import Settings
from data.results import (ATTEMPTS_AND_EXTRA_MAKES, MADE_AND_MISSED, OPPONENT_RESULTS, opponent_result_sums,
                          split_by_result, usual_results)


def shot_table(count=2000):
    random = np.random.default_rng(0)
    player = random.integers(0, 20, count)
    table = pd.DataFrame({"season": random.choice([2020, 2021], count), "game_id": 1, "player_id": player,
                          "word": pd.Series(random.choice(["shoots | dunk", "shoots | three", None], count, p=[.4, .5, .1])).astype("category")})
    made = random.random(count) < .3 + .02 * player
    return table, pd.DataFrame({"shotResult": np.where(made, "Made", "Missed")})


def test_made_plus_missed_equals_attempts():
    table, events = shot_table()
    split = split_by_result(table, events, MADE_AND_MISSED, None)
    base = split.word.astype(object).str.replace(r" \| (made|missed)$", "", regex=True)
    before = table.groupby(["player_id", table.word.astype(object)]).size()
    assert before.equals(split.groupby(["player_id", base]).size())
    assert split.word.isna().equals(table.word.isna())


def test_makes_above_average_add_up_to_zero():
    table, events = shot_table()
    split = split_by_result(table, events, ATTEMPTS_AND_EXTRA_MAKES, None)
    assert np.allclose(split.groupby(["season", split.word.astype(object)]).extra_makes.sum(), 0)
    assert split.word.astype(object).equals(table.word.astype(object))


def test_shuffled_makes_keep_style_and_remove_accuracy():
    table, events = shot_table(20000)
    split = split_by_result(table, events, MADE_AND_MISSED, 5)
    word = split.word.astype(object).dropna()
    base, made = word.str.replace(r" \| (made|missed)$", "", regex=True), word.str.endswith("| made")
    assert base.equals(table.word.astype(object).dropna())
    real = (events.shotResult == "Made")[word.index]
    keys = [table.season[word.index], base]
    assert made.groupby(keys).sum().equals(real.groupby(keys).sum().rename(made.name))
    player = table.player_id[word.index]
    assert abs(np.corrcoef(real.groupby(player).mean(), made.groupby(player).mean())[0, 1]) < .5
    assert made.groupby(player).mean().std() < real.groupby(player).mean().std() / 3


def matchup_table():
    random = np.random.default_rng(1)
    rows = 600
    threes, twos = random.integers(0, 4, rows), random.integers(0, 5, rows)
    threes_made, twos_made = random.binomial(threes, .35), random.binomial(twos, .5)
    return pd.DataFrame({"season": 2020, "game_id": 1, "offensive_player_id": random.integers(0, 15, rows),
                         "defender_id": random.integers(0, 30, rows), "partial_possessions": random.uniform(.5, 9, rows),
                         "matchup_field_goals_attempted": twos + threes, "matchup_field_goals_made": twos_made + threes_made,
                         "matchup_three_pointers_attempted": threes, "matchup_three_pointers_made": threes_made})


def test_opponents_results_are_relative_to_the_same_shooters():
    matchups = matchup_table()
    sums = opponent_result_sums(matchups, usual_results(matchups), lambda games, players: np.asarray(players), 30)
    assert sums.shape == (30, len(OPPONENT_RESULTS)) and np.allclose(sums.sum(0), 0)
    luck = opponent_result_sums(matchups, usual_results(matchups), lambda games, players: np.asarray(players), 30,
                                np.random.default_rng(0))
    assert not np.allclose(luck, sums)


def test_style_only_never_uses_results():
    style = Settings().events
    assert not style.include_results and not any("freethrow" in tag or "goaltending" in tag for tag in style.context_tags)
    assert Settings().with_results().events.include_results


def test_unknown_encoding_is_refused():
    with pytest.raises(ValueError):
        split_by_result(*shot_table(50), "points", None)
