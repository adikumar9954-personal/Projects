import numpy as np

from check_guarding_overlap import combinations_of, share_of_distance


def test_repeated_measures_collapse_into_what_they_repeat():
    random = np.random.default_rng(0)
    real = random.normal(size=(2000, 2))
    columns = np.hstack([real[:, [0]] * scale for scale in (1, 5, 2)] + [real[:, [1]] * 3])
    directions, held = combinations_of(columns, np.ones(2000, bool))
    assert held[:2].sum() > .999
    kept = (columns - columns.mean(0)) @ directions[:, :2]
    fit = np.linalg.lstsq(kept, real - real.mean(0), rcond=None)
    assert fit[1].max() < 1e-6


def test_share_of_distance():
    features, projection = np.random.default_rng(1).normal(size=(5000, 4)), np.diag([1., 1, 1, 3])
    pairs = np.random.default_rng(2).integers(0, 5000, (2, 5000))
    assert abs(share_of_distance(features, projection, np.arange(4) == 3, pairs) - 9 / 12) < .03
