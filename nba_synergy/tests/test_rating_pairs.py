"""Run: python -m pytest tests/test_rating_pairs.py   (no downloads needed)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest

from models import rating_synergy_checks as checks
from models.archetype_blend_pairs import BlendSynergy
from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS, POSSESSION_VARIANCE, PairEquations, PlayerEffectsModel
from models.rating_pairs import (PATTERNS, RATINGS, WITH_ARCHETYPE, WITH_RATING, ArchetypePart, RatingSynergy, combination_effects,
                                 one_pattern, rating_terms, ratings_before_season, shuffle_ratings)

ARCHETYPES = 3
HALF = dict.fromkeys(RATINGS, 100.0)


def results_table(rows):
    """rows: (season, player, attempts, makes above expected), the same for every rating."""
    return pd.DataFrame([[season, player, *[attempts, extra] * len(RATINGS)] for season, player, attempts, extra in rows],
                        columns=["season", "player_id"] + [f"{name}: {what}" for name in RATINGS
                                                           for what in ("attempts", "makes above expected")])


def test_ratings_use_only_the_three_seasons_before():
    seasons = pd.DataFrame({"season": [2020, 2021, 2024, 2025, 2021], "player_id": [1, 1, 1, 1, 2]})
    rows = [(2020, 1, 100, 10), (2021, 1, 300, -5), (2023, 1, 50, 2), (2024, 1, 80, 8), (2025, 1, 90, 9), (2021, 2, 80, 8)]
    ratings, known = ratings_before_season(seasons, results_table(rows), HALF)
    assert known.tolist() == [False, True, True, True, False] and (ratings[[0, 4]] == 0).all()
    assert np.allclose(ratings[1:4, 0], [10 / 200, (-5 + 2) / 450, (2 + 8) / 230])     # 2020 is too old for 2024
    for season in (2024, 2025):                          # the season itself and later ones never matter
        changed = [(s, p, a, 70 if (s, p) == (season, 1) else e) for s, p, a, e in rows]
        after, _ = ratings_before_season(seasons, results_table(changed), HALF)
        assert np.allclose(after[seasons.season <= season], ratings[seasons.season <= season])
    without, _ = ratings_before_season(seasons, results_table(rows), HALF, also_without=2024)
    assert np.isclose(without[3, 0], 2 / 150) and np.allclose(without[2], ratings[2])


def test_amounts_match_a_direct_count():
    rng = np.random.default_rng(0)
    blends, ratings = rng.dirichlet(np.ones(ARCHETYPES), (6, 5)), rng.normal(size=(6, 5, 2))
    _, amounts, rating_amounts, pairs = rating_terms(blends, ratings, np.ones((6, 5), bool))
    teammates = [(i, j) for i in range(5) for j in range(5) if i != j]
    assert np.isclose(amounts[2, 1, 0], sum(blends[2, i, 1] * ratings[2, j, 0] for i, j in teammates))
    assert np.isclose(rating_amounts[2, pairs.index((0, 1))], sum(ratings[2, i, 0] * ratings[2, j, 1] for i, j in teammates))
    assert np.isclose(rating_amounts[2, pairs.index((0, 0))], sum(ratings[2, i, 0] * ratings[2, j, 0] for i, j in teammates) / 2)
    order = [3, 0, 4, 1, 2]
    assert np.allclose(rating_terms(blends[:, order], ratings[:, order], np.ones((6, 5), bool))[1], amounts)


@pytest.fixture(scope="module")
def league():
    """Two seasons of random lineups with 100,000 possessions each, and little luck."""
    rng, players, lineups = np.random.default_rng(0), 90, 4000
    player_seasons = pd.DataFrame({"season": np.repeat([2020, 2021], players), "player_id": np.tile(np.arange(players), 2),
                                   "possessions": 5000, "archetype_id": 0})
    ten = np.array([rng.choice(players, 10, replace=False) for _ in range(lineups)])
    table = pd.DataFrame(ten, columns=OFFENSE_COLUMNS + DEFENSE_COLUMNS).assign(
        season=np.repeat([2020, 2021], lineups // 2), home=rng.integers(0, 2, lineups), margin_bin=0,
        possessions=2000, points_per_possession=0.0)
    model = PlayerEffectsModel(table, player_seasons)
    blends = pd.DataFrame(np.tile(rng.dirichlet(np.full(ARCHETYPES, .5), players), (2, 1)))
    ratings = np.tile(rng.normal(size=(players, len(RATINGS))), (2, 1))
    return model, blends, ratings, np.ones(2 * players, bool)


def fit(model, blends, ratings, known, points):
    model.points_per_100 = points
    archetypes = BlendSynergy(model, blends, known)
    synergy = RatingSynergy(model, blends, ratings, known)
    part = ArchetypePart(model, model.factorise(), archetypes)
    return archetypes, synergy, part, part.add(synergy.controls, synergy.terms)


def noisy(model, signal):
    rng = np.random.default_rng(5)
    return 115 + signal + rng.normal(size=len(signal)) * np.sqrt(POSSESSION_VARIANCE / model.possessions)


def test_prepared_equations_equal_the_direct_ones(league):
    model, blends, ratings, known = league
    archetypes, synergy, _, equations = fit(*league, noisy(model, np.zeros(len(model.possessions))))
    direct = PairEquations(model, model.factorise(), np.column_stack([archetypes.controls, archetypes.terms, synergy.controls]), synergy.terms)
    assert np.allclose(equations.matrix, direct.matrix) and np.allclose(equations.target, direct.target)
    columns = synergy.columns["offense", WITH_RATING]
    reordered = one_pattern(equations, columns)
    plain, errors = equations.plain_estimates()
    alone, alone_errors = reordered.plain_estimates()
    assert np.allclose(alone, plain[columns], atol=1e-3) and np.allclose(alone_errors, errors[columns], rtol=1e-3)


def test_planted_effects_are_recovered_and_plus_is_good_on_defense(league):
    model, blends, ratings, known = league
    synergy = RatingSynergy(model, blends, ratings, known)
    planted = {pattern: np.zeros(len(synergy.columns[pattern])) for pattern in PATTERNS}
    planted["offense", WITH_RATING][3] = 4.0
    planted["defense", WITH_RATING][0] = 4.0
    signal = sum(synergy.predicted(pattern, effect) for pattern, effect in planted.items())
    defenders = ratings[model.lineup_rows[1]][:, :, 4]
    good_pairs = (defenders.sum(1) ** 2 - (defenders ** 2).sum(1)) / 2
    assert np.corrcoef(synergy.predicted(("defense", WITH_RATING), planted["defense", WITH_RATING]), good_pairs)[0, 1] < -.999
    _, synergy, _, equations = fit(*league, noisy(model, signal))
    effects = combination_effects(synergy, equations)
    ratings_only = effects[effects.kind == WITH_RATING]
    truth = np.r_[planted["offense", WITH_RATING], planted["defense", WITH_RATING]]
    assert (np.abs(ratings_only.effect - truth) < 4 * ratings_only.standard_error).all()
    assert (effects[effects.kind == WITH_ARCHETYPE].effect.abs() < 4 * effects[effects.kind == WITH_ARCHETYPE].standard_error).all()


def test_shuffled_ratings_fit_worse_and_rules_apply(league):
    model, blends, ratings, known = league
    synergy = RatingSynergy(model, blends, ratings, known)
    signal = synergy.terms[:, synergy.columns["offense", WITH_ARCHETYPE]] @ np.full(len(synergy.columns["offense", WITH_ARCHETYPE]), 6.0)
    archetypes, synergy, part, equations = fit(*league, noisy(model, signal))
    sizes = {pattern: 2.0 for pattern in PATTERNS}
    real = checks.fit_improvements(synergy, equations, sizes)["offense", WITH_ARCHETYPE]
    for seed in range(3):
        other = checks._shuffled(part, model.player_seasons, blends, ratings, known, sizes, seed)["offense", WITH_ARCHETYPE]
        assert other < real
    effects = combination_effects(synergy, equations)
    seasons = pd.concat([effects] * 6)
    passed = {pattern: {"passes": pattern == ("offense", WITH_ARCHETYPE)} for pattern in PATTERNS}
    judged = checks.judge_combinations(effects, seasons, passed)
    assert judged.is_finding.any() and set(judged[judged.is_finding].kind) == {WITH_ARCHETYPE}
    assert (judged.seasons_with_same_sign == 6).all()


def test_shuffling_moves_whole_careers():
    seasons = pd.DataFrame({"season": [2020, 2021] * 3, "player_id": [1, 1, 2, 2, 3, 3]})
    ratings = np.arange(6.0)[:, None] * np.ones(5)
    shuffled = shuffle_ratings(seasons, ratings, np.ones(6, bool), np.random.default_rng(0))
    assert sorted(shuffled[:, 0]) == list(range(6)) and (shuffled[1::2, 0] - shuffled[::2, 0] == 1).all()
