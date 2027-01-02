"""Role overlap: amounts, estimates on planted effects, and the rules of the clean test."""
import numpy as np
import pandas as pd
import pytest

from data.build_possessions import PARTS
from models.earlier_season_roles import COLLAPSED_ROLE_FILE, load_roles
from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS, PlayerEffectsModel
from models.role_overlap import (GAME_GROUPS, RoleOverlap, align_roles, estimates_with_covariance, joint_test, playing_time_scale,
                                 slope_on_prediction, survives_holm)
from models.role_overlap_test import judge, predictions_from

ROLES = ["Shot creator", "Spot-up shooter", "Perimeter defender", "Big man"]
PLANTED = np.array([-6.0, -3.0, 0.0, 2.0])


@pytest.fixture(scope="module")
def league():
    """A small league in which duos of the same role really lose or gain points."""
    random = np.random.default_rng(3)
    players = pd.DataFrame({"season": 2020, "player_id": np.arange(1, 81), "possessions": 5000, "archetype_id": 0})
    roles = pd.DataFrame(random.dirichlet(np.full(4, .5), 80), columns=ROLES,
                         index=pd.MultiIndex.from_frame(players[["season", "player_id"]]))
    lineups = np.array([random.permutation(80)[:10] + 1 for _ in range(6000)])
    table = pd.DataFrame(lineups, columns=OFFENSE_COLUMNS + DEFENSE_COLUMNS).assign(
        season=2020, home=random.integers(0, 2, 6000), margin_bin=3, game_group=np.arange(6000) % GAME_GROUPS,
        possessions=400, points_per_possession=0.0)
    model = PlayerEffectsModel(table, players)
    shares, known = align_roles(players, roles)
    overlap = RoleOverlap(model, shares, known)
    value = random.normal(0, 2, 80)
    points = 115 + value[model.lineup_rows[0]].sum(1) + overlap.overlap @ PLANTED + random.normal(size=6000) * 118.3 / np.sqrt(400)
    share_of_each_part = random.dirichlet(np.ones(4), 6000)
    for index, part in enumerate(PARTS):
        model.lineups[part] = points * share_of_each_part[:, index] / 100
    model.points_per_100 = points
    return overlap, model.factorise()[0]


def test_amounts_are_products_of_shares_over_the_ten_pairs(league):
    overlap, _ = league
    model = overlap.player_model
    roles_of_first_lineup = model.lineup_rows[0][0]
    rebuilt = RoleOverlap(model, np.eye(4)[np.arange(80) % 4], np.ones(80, bool))
    kinds = np.bincount(roles_of_first_lineup % 4, minlength=4)
    assert np.allclose(rebuilt.overlap[0], kinds * (kinds - 1) / 2)      # pure roles: number of same-role pairs


def test_planted_overlap_is_recovered_with_honest_margins(league):
    overlap, factor = league
    effects, covariance = estimates_with_covariance(overlap.equations(factor))
    assert np.all(np.abs(effects - PLANTED) < 3.5 * np.sqrt(np.diag(covariance)))
    assert joint_test(effects, covariance) < .01
    slope, error = slope_on_prediction(overlap, factor, PLANTED)
    assert abs(slope - 1) < 3 * error


def test_effects_on_the_parts_add_up_to_the_effect_on_points(league):
    overlap, factor = league
    total, _ = estimates_with_covariance(overlap.equations(factor))
    parts = sum(estimates_with_covariance(overlap.equations(factor, part))[0] for part in PARTS)
    assert np.allclose(parts, total, atol=1e-6)


def test_pairs_of_different_roles_favour_no_role(league):
    overlap, _ = league
    membership = np.array([[role in pair for pair in overlap.mixed_pairs] for role in range(4)], dtype=float)
    assert overlap.mixed_directions.shape == (6, 2) and np.allclose(membership @ overlap.mixed_directions, 0)


def test_holm_correction():
    assert survives_holm([.001, .016, .04, .5]).tolist() == [True, True, False, False]
    assert survives_holm([.02, .02, .02, .02]).tolist() == [False] * 4


def _predictions(effects=(-6., -3., .1, -1.)):
    parts = {part: np.array(effects) / 4 for part in PARTS}
    return predictions_from(ROLES, np.array(effects), np.eye(4), parts, {part: np.full(4, .1) for part in PARTS},
                            np.array([3., 0.]), np.eye(2))


def test_only_effects_that_stood_out_make_predictions():
    predictions = _predictions()
    assert predictions["stands_out"] == [True, True, False, False]
    assert {reason["role"] for reason in predictions["clear_reasons"]} == {"Shot creator", "Spot-up shooter"}


def test_the_clean_test_confirms_same_sign_and_rejects_the_opposite():
    predictions = _predictions()
    parts, margins = {part: np.array([-1.5, .5, 0, 0]) for part in PARTS}, {part: np.full(4, .2) for part in PARTS}
    verdict = judge(predictions, .8, .2, np.array([-5., 2., -4., -4.]), np.ones(4), parts, margins, (.1, .5))
    assert verdict["whole_pattern"]["passes"]
    assert [role["confirmed"] for role in verdict["roles"]] == [True, False, None, None]
    assert all(reason["confirmed"] == (reason["role"] == "Shot creator") for reason in verdict["reasons"])
    assert not verdict["beyond_overlap"]["confirmed"]
    assert not judge(predictions, .3, .2, np.zeros(4), np.ones(4), parts, margins)["whole_pattern"]["passes"]


def test_the_slope_on_playing_time_is_found_and_added_to_the_controls():
    random = np.random.default_rng(11)
    count, lineups = 300, 10000
    playing_time = np.exp(random.normal(0, 1, count))
    shares, known, chance = random.dirichlet(np.full(4, .5), count), np.ones(count, bool), playing_time / playing_time.sum()
    table = pd.DataFrame([random.choice(count, 10, replace=False, p=chance) for _ in range(lineups)], columns=OFFENSE_COLUMNS + DEFENSE_COLUMNS).assign(
        season=2020, home=0, margin_bin=3, game_group=0, possessions=100, points_per_possession=0.0)
    players = pd.DataFrame({"season": 2020, "player_id": np.arange(count), "possessions": 1000 * playing_time, "archetype_id": 0})
    model, scale = PlayerEffectsModel(table, players), playing_time_scale(players.possessions)
    overlap = {"average": RoleOverlap(model, shares, known), "playing time": RoleOverlap(model, shares, known, scale)}
    assert overlap["playing time"].controls.shape[1] == overlap["average"].controls.shape[1] + 2
    value = 2 * scale + random.normal(0, 1, count)
    model.points_per_100 = (110 + value[model.lineup_rows[0]].sum(1)
                            + random.normal(size=lineups) * 118.3 / 10)
    slopes, _ = estimates_with_covariance(overlap["average"].equations(
        model.factorise()[0], terms=np.column_stack([scale[rows].sum(1) for rows in model.lineup_rows])))
    assert abs(slopes[0] - 2) < .3 and abs(slopes[1]) < .3


def test_roles_with_guarding_collapsed_cover_the_same_players():
    """Otherwise a changed overlap could come from different players instead of different mixes."""
    published, collapsed = load_roles(), load_roles(COLLAPSED_ROLE_FILE)
    assert published.index.equals(collapsed.index)
    assert np.allclose(collapsed.sum(axis=1), 1, atol=.001)
    assert all(published[role].corr(collapsed[role]) == collapsed.corrwith(published[role]).max() for role in ROLES)
