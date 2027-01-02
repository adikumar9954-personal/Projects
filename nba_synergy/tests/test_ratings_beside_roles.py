"""The rating questions on a small league where the true answers are known."""
import numpy as np
import pandas as pd

from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS, PlayerEffectsModel
from models.ratings_beside_roles import makes_above_expected, question_terms, ratings_before, typical_step, in_steps
from models.role_overlap import GAME_GROUPS, RoleOverlap, estimates_with_covariance


def test_a_rating_never_contains_its_own_season_and_covers_three_before():
    results = pd.DataFrame({"a: attempts": [100., 100, 100, 100, 1000], "a: made above": [1., 2, 4, 8, 500]},
                           index=pd.MultiIndex.from_tuples([(2015, 7), (2016, 7), (2017, 7), (2018, 7), (2019, 7)], names=["season", "player_id"]))
    players = pd.DataFrame({"season": [2019, 2016, 2015], "player_id": 7})
    ratings, known = ratings_before(players, results, [100])
    assert np.allclose(ratings[:, 0], [14 / 400, 1 / 200, 0]) and known.tolist() == [True, True, False]


def test_above_expected_averages_zero_each_season():
    random = np.random.default_rng(0)
    shots = pd.DataFrame({"season": np.repeat([2015, 2016], 500), "shooter_id": random.integers(0, 9, 1000), "worth": random.integers(2, 4, 1000),
                          "distance": random.uniform(0, 25, 1000), "league_value": 1.0, "made": random.random(1000) < .4})
    table = makes_above_expected(shots)
    assert np.allclose(table.groupby("season")[[c for c in table if "above" in c]].sum(), 0)


def test_the_first_and_fourth_questions_split_the_teammates_shooting():
    shares, ratings = np.array([[1., 0], [1, 0], [0, 1], [0, 1], [0, 1]]), np.array([[2., 0], [3, 0], [5, 1], [0, 0], [0, 0]])
    _, amounts = question_terms(np.arange(5)[None], shares, ratings, np.ones(5, bool))
    assert np.allclose(amounts, [[10, 2, 2 * 3 + 2 * 5 + 3 * 5, 5]])


def test_planted_answers_are_found_and_nothing_when_nothing_is_there():
    random = np.random.default_rng(3)
    players = pd.DataFrame({"season": 2020, "player_id": np.arange(120), "possessions": 5000, "archetype_id": 0})
    shares, known = random.dirichlet(np.full(4, .5), 120), np.ones(120, bool)
    ratings = random.normal(size=(120, 2))
    ratings = in_steps(ratings, known, typical_step(ratings, known, players.possessions.values))
    table = pd.DataFrame([random.permutation(120)[:10] for _ in range(6000)], columns=OFFENSE_COLUMNS + DEFENSE_COLUMNS).assign(
        season=2020, home=0, margin_bin=3, game_group=np.arange(6000) % GAME_GROUPS, possessions=1000, points_per_possession=0.0)
    model = PlayerEffectsModel(table, players)
    overlap, rows = RoleOverlap(model, shares, known), model.lineup_rows[0]
    controls, amounts = question_terms(rows, shares, ratings, known)
    controls = np.column_stack([overlap.overlap, overlap.beyond_overlap, controls])
    values, factor = random.normal(0, 1.9, 120), model.factorise()[0]
    for truth in (np.zeros(4), np.array([1.5, -1, .8, -2])):
        # A player's own mix of role and rating also matters here, and must not be mistaken for an answer.
        overlap.player_model = model.with_outcome(115 + (values + 2 * shares[:, 0] * ratings[:, 0])[rows].sum(axis=1) - 6 * overlap.overlap[:, 0]
                                                  + amounts @ truth + random.normal(size=6000) * 118.3 / np.sqrt(1000))
        effects, covariance = estimates_with_covariance(overlap.equations(factor, terms=amounts, extra_controls=controls))
        assert (np.abs(effects - truth) < 3 * np.sqrt(np.diag(covariance))).all()
