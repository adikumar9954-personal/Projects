"""Whole-duo estimates on a small league where every true value is known."""
import numpy as np
import pandas as pd
import pytest

from models.duo_estimates import DuoEstimates, DuosInOneModel, shared_possessions
from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS, PlayerEffectsModel
from models.role_overlap import GAME_GROUPS, RoleOverlap
from models.why_creators_overlap import _within_player

OVERLAP = -6.0


@pytest.fixture(scope="module")
def league():
    random = np.random.default_rng(4)
    players = pd.DataFrame({"season": 2020, "player_id": np.arange(60), "possessions": 5000, "archetype_id": 0})
    shares, known = random.dirichlet(np.full(4, .5), 60), np.ones(60, bool)
    table = pd.DataFrame([random.permutation(60)[:10] for _ in range(5000)], columns=OFFENSE_COLUMNS + DEFENSE_COLUMNS).assign(
        season=2020, home=0, margin_bin=3, game_group=np.arange(5000) % GAME_GROUPS, possessions=1000, points_per_possession=0.0)
    model = PlayerEffectsModel(table, players)
    overlap = RoleOverlap(model, shares, known)
    attack, defend = random.normal(0, 1.9, 60), random.normal(0, 1.7, 60)          # `defend`: points prevented
    rows = model.lineup_rows
    model.points_per_100 = (115 + attack[rows[0]].sum(1) - defend[rows[1]].sum(1) + OVERLAP * overlap.overlap[:, 0]
                            + random.normal(size=5000) * 118.3 / np.sqrt(1000))
    return model, DuoEstimates(overlap, shares, known, (OVERLAP, 1.0)), shares, attack, defend


def test_the_whole_is_the_sum_of_its_five_parts(league):
    model, estimates, *_ = league
    duos = estimates.duos(np.array([0, 5]), np.array([1, 9]), estimates.solve(model.points_per_100))
    parts = duos[["offense_a", "offense_b", "role_overlap", "defense_a", "defense_b"]].sum(axis=1)
    assert np.allclose(parts, duos.whole_duo) and (duos.low < duos.whole_duo).all() and (duos.whole_duo < duos.high).all()


def test_values_match_what_a_lineup_gains_over_average_players(league):
    """Replace two average players beside three typical teammates, with the true numbers of this league."""
    model, estimates, shares, attack, defend = league
    weight = np.bincount(model.lineup_rows[0].ravel(), minlength=60) / model.lineup_rows[0].size
    weight_defense = np.bincount(model.lineup_rows[1].ravel(), minlength=60) / model.lineup_rows[1].size
    creation, average = shares[:, 0], weight @ shares[:, 0]
    first, second = np.triu_indices(60, 1)
    pairs_with_duo = creation[first] * creation[second] + 3 * average * (creation[first] + creation[second]) + 3 * average ** 2
    truth = (attack[first] + attack[second] - 2 * weight @ attack + OVERLAP * (pairs_with_duo - 10 * average ** 2)
             + defend[first] + defend[second] - 2 * weight_defense @ defend)
    duos = estimates.duos(first, second, estimates.solve(model.points_per_100))
    assert np.corrcoef(duos.whole_duo, truth)[0, 1] > .95
    assert ((duos.low < truth) & (truth < duos.high)).mean() > .9


def test_overlap_is_zero_beside_a_player_with_the_average_share(league):
    _, estimates, *_ = league
    assert abs(np.average(estimates.creation_above_average, weights=np.bincount(estimates.lineup_rows[0].ravel()))) < 1e-9


def test_shared_possessions_count_each_pair_once():
    table = shared_possessions(np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 5]]), np.array([10.0, 5.0]), np.array([1.0, 4.0]))
    assert table.possessions[(3, 4)] == 15 and table.average[(3, 4)] == 2 and table.possessions[(1, 5)] == 5


def test_a_player_is_compared_only_with_himself():
    # Player 1 is far better but always loses 2 beside creators, like player 0.
    player, group = np.repeat([0, 1], 4), np.tile(np.arange(4), 2)
    changes, _ = _within_player(player, group, np.array([5., 3, 3, 3, 50, 48, 48, 48]), np.ones(8), 2)
    assert np.allclose(changes, [-2, -2, -2])


def test_duos_in_one_model_match_solving_everything_at_once(league):
    model, estimates, *_ = league
    solution, weight, sizes = estimates.solve(model.points_per_100), estimates.possessions, (1.5, .8)
    fit = DuosInOneModel(estimates, solution, 2020).solve(sizes)
    first, second = np.array([3, 8, 40]), np.array([7, 2, 11])
    found = fit.table(first, second)
    base, count = np.column_stack([estimates.design.toarray(), estimates.terms]), estimates.design.shape[1]
    keys = [(a, b) for a in range(60) for b in range(a + 1, 60)]
    on_floor = np.zeros((2, len(weight), 60), bool)
    for side in (0, 1):
        on_floor[side][np.arange(len(weight))[:, None], model.lineup_rows[side]] = True
    duos = np.column_stack([on_floor[side][:, a] & on_floor[side][:, b] for side in (0, 1) for a, b in keys]).astype(float)
    everything = np.column_stack([base, duos])
    penalty = np.r_[model.penalty(), np.full(estimates.terms.shape[1], 1e-2), np.repeat(118.3 ** 2 / np.square(sizes), len(keys))]
    penalty[base.shape[1] - 1] = 118.3 ** 2 / 1.0 ** 2
    prior = np.zeros(everything.shape[1])
    prior[base.shape[1] - 1] = OVERLAP
    # As one least-squares problem, which avoids the rounding of an explicit inverse.
    rows = np.vstack([everything * np.sqrt(weight)[:, None], np.diag(np.sqrt(penalty))])
    target = np.r_[np.sqrt(weight) * (model.points_per_100 - everything @ prior), np.zeros(len(penalty))]
    orthogonal, triangle = np.linalg.qr(rows)
    effect = prior + np.linalg.solve(triangle, orthogonal.T @ target)
    values = sum(estimates.own_values((effect[:count], effect[count:base.shape[1]])))
    for k, (a, b) in enumerate(zip(first, second)):
        depends = np.zeros(len(effect))
        depends[base.shape[1] - 1] = estimates.creation_above_average[a] * estimates.creation_above_average[b]
        place = base.shape[1] + keys.index((min(a, b), max(a, b)))
        depends[place], depends[place + len(keys)] = 1, -1
        assert np.isclose(found.rating_a[k], values[a], atol=1e-5) and np.isclose(found.rating_b[k], values[b], atol=1e-5)
        assert np.isclose(found.difference[k], depends @ effect, atol=1e-5)
        assert np.isclose(found.combined_rating[k], values[a] + values[b] + depends @ effect, atol=1e-5)
        assert np.isclose(found.difference_error[k], 118.3 * np.linalg.norm(np.linalg.solve(triangle.T, depends)), rtol=1e-4)
