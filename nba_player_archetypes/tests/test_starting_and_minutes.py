import numpy as np
import pandas as pd

from config import EventDefinitions, Settings
from data.player_game_tables import _guarding_tables
from models.player_profiles import _shrunk_rates


def test_jump_balls_are_not_a_style():
    assert not any("jump_ball" in role for role in EventDefinitions().field_order)


def test_rates_ignore_playing_time():
    counts = np.array([[10.0], [100.0]])
    rates = _shrunk_rates(counts, np.array([1000.0, 10000.0]), np.zeros(2), Settings().prior_possessions)
    assert np.allclose(rates, 0.01)


def test_guarding_is_relative_to_opponents_on_the_floor():
    # Opponents 0 and 1 face defender 2; a star (player 3) plays only when defender 2 sits.
    player_games = pd.DataFrame({"unit": range(4)})
    tendencies = np.array([[1.0], [3.0], [0.0], [100.0]])
    shared = pd.DataFrame({"game_id": 1, "defender_id": 2, "offensive_player_id": [0, 1], "shared_possessions": [50, 50]})
    matchups = pd.DataFrame({"game_id": 1, "defender_id": 2, "offensive_player_id": [0, 1], "partial_possessions": [0.0, 10.0]})
    guarded, _, total = _guarding_tables(matchups, shared, tendencies, lambda games, players: np.asarray(players), player_games, 4)
    assert np.isclose(guarded[2, 0] / total[2], 1.0)  # guards the 3 when the floor averages 2
