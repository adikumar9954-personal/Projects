"""Run: python -m pytest tests/test_archetype_blend_pairs.py   (no downloads needed)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd

from models.archetype_blend_pairs import (add_duo_uncertainty, centre_effects, centred_directions, effect_matrix, false_discovery_threshold,
                                          lineup_terms, load_blends, predict_duos, usual_amounts)

ARCHETYPES = 4


def random_lineups(lineup_count=400, player_count=60):
    rng = np.random.default_rng(0)
    blends = rng.dirichlet(np.full(ARCHETYPES, .5), player_count)
    lineups = np.array([rng.choice(player_count, 5, replace=False) for _ in range(lineup_count)])
    return blends, lineups, rng.integers(1, 30, lineup_count).astype(float)


def test_amounts_match_a_direct_count_and_add_up_to_ten():
    blends, lineups, _ = random_lineups()
    _, amounts, pairs = lineup_terms(lineups, blends, np.ones(len(blends), bool))
    assert np.allclose(amounts.sum(axis=1), 10)
    direct = np.zeros(len(pairs))
    for i in range(5):
        for j in range(i + 1, 5):
            one, two = blends[lineups[7, i]], blends[lineups[7, j]]
            direct += [one[a] * two[b] + (one[b] * two[a] if a != b else 0) for a, b in pairs]
    assert np.allclose(amounts[7], direct)


def test_centring_keeps_the_meaning_and_averages_to_zero():
    blends, lineups, possessions = random_lineups()
    controls, amounts, pairs = lineup_terms(lineups, blends, np.ones(len(blends), bool))
    average = usual_amounts(amounts, possessions)
    effects = np.random.default_rng(1).normal(size=len(pairs))
    centred = centre_effects(effects, average, pairs)
    # What was removed is explained by how much of each archetype is on the floor.
    removed, totals = amounts @ (effects - centred), controls[:, :ARCHETYPES]
    assert np.allclose(totals @ np.linalg.lstsq(totals, removed, rcond=None)[0], removed)
    for archetype in range(ARCHETYPES):
        assert np.isclose(sum(average[k] * centred[k] * ((a == archetype) + (b == archetype))
                              for k, (a, b) in enumerate(pairs)), 0)
    assert centred_directions(average, pairs).shape == (len(pairs), len(pairs) - ARCHETYPES)


def test_duo_prediction_agrees_with_lineup_amounts():
    blends, lineups, _ = random_lineups()
    _, amounts, pairs = lineup_terms(lineups, blends, np.ones(len(blends), bool))
    values = np.random.default_rng(2).normal(size=len(pairs))
    matrix = effect_matrix(pd.DataFrame({"side": "offense", "first": [a for a, _ in pairs], "second": [b for _, b in pairs],
                                         "effect": values}), "offense", ARCHETYPES)
    first, second = np.triu_indices(5, 1)
    duos = predict_duos(blends[lineups[3][first]], blends[lineups[3][second]], matrix)
    assert np.isclose(duos.sum(), amounts[3] @ values)


def test_false_discovery_correction():
    assert false_discovery_threshold([.001, .2, .5, .9]).tolist() == [True, False, False, False]
    assert not false_discovery_threshold([.04] + [.5] * 9).any()


def test_blends_match_player_and_season():
    seasons = pd.DataFrame({"season": [2025, 2022, 2020, 2025], "player_id": [201939, 203552, 201939, 1]})
    blends, measured = load_blends(seasons)
    assert measured[[0, 1, 2]].all() and not measured[3]                 # Stephen and Seth Curry; nobody
    assert blends.loc[0].idxmax() == "Pull-up shooting lead guard"
    assert blends.loc[1].idxmax() == "Spot-up three-point shooter"
    assert np.allclose(blends.sum(axis=1), [1, 1, 1, 0], atol=1e-3)


def test_duo_uncertainty_follows_the_amounts():
    blends = np.eye(ARCHETYPES)
    pairs = list(zip(*np.triu_indices(ARCHETYPES)))
    duos = pd.DataFrame({"predicted_points_per_100": [3.0]})
    result = add_duo_uncertainty(duos, blends[[0]], blends[[1]], np.diag(np.arange(1.0, len(pairs) + 1)))
    assert np.isclose(result.uncertainty[0], np.sqrt(pairs.index((0, 1)) + 1)) and result.clearly_not_zero[0]
