import numpy as np
import pandas as pd
import pytest

from export_archetype_profiles import behaviour, distance_by_behaviour, opponents_guarded, plain_rates, splits


def test_parts_add_up_to_the_distance():
    random = np.random.default_rng(0)
    projection, difference = random.normal(size=(6, 4)), random.normal(size=6)
    parts = distance_by_behaviour(difference, projection, np.array(list("aabbcc")))
    assert parts.sum() == pytest.approx(1)
    only_a = difference * [1, 1, 0, 0, 0, 0]
    assert distance_by_behaviour(only_a, projection, np.array(list("aabbcc")))["a"] == pytest.approx(1)


def test_family_tree_needs_one_clean_split_at_a_time():
    clean = {2: np.array([0, 0, 1]), 3: np.array([2, 0, 1])}
    assert [(n, sorted(w)) for n, w, *_ in splits(clean)] == [(2, [0, 1, 2]), (3, [0, 1])]
    with pytest.raises(ValueError):
        splits({2: np.array([0, 0, 1, 1]), 3: np.array([0, 1, 1, 2])})


def test_behaviours():
    assert behaviour("rate: shoots | 3pt | Jump Shot | cell 1 across 2 out") == "Threes"
    assert behaviour("rate: shoots | 2pt | Hook") == "Mid-range and hook shots"
    assert behaviour("guards players who: shoots | 3pt") == "Whom they guard"


def test_rates_use_the_right_possessions():
    counts = pd.DataFrame({name: [10.] for name in ["shots", "rim", "other_twos", "threes", "moving_threes", "made", "assisted", "assists",
                                                   "turnovers", "fouls_drawn", "offensive_rebounds", "defensive_rebounds", "steals", "blocks"]})
    rates = plain_rates(counts, np.array([200.]), np.array([500.]))
    assert rates["Shots"] == 5 and rates["Steals"] == 2 and rates["Threes off the dribble"] == 1


def test_guarding_is_relative_to_who_was_on_the_floor():
    players = pd.DataFrame({"season": 2020, "player_id": [1, 2, 3]})
    blends = np.array([[1., 0], [1, 0], [0, 1]])
    table = lambda column, amounts: pd.DataFrame({"season": 2020, "defender_id": 1, "offensive_player_id": [2, 3], column: amounts})
    sources = type("Sources", (), {"matchups": table("partial_possessions", [30, 10]), "shared_floor": table("shared_possessions", [50, 50])})
    assert np.allclose(opponents_guarded(sources, players, blends, [np.array([0])]), [[1.5, .5]])
