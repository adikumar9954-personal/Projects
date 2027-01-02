import numpy as np
from scipy.spatial.distance import cdist

from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes, project_to_simplex


def _triangle_players():
    random = np.random.default_rng(0)
    corners = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0.0]])
    mixtures = np.vstack([np.eye(3), random.dirichlet([0.5] * 3, 200)])
    return mixtures, mixtures @ corners


def test_simplex_projection():
    rows = project_to_simplex(np.random.default_rng(1).normal(size=(50, 6)))
    assert (rows >= 0).all() and np.allclose(rows.sum(1), 1)


def test_recovers_known_blends_from_distances_alone():
    mixtures, points = _triangle_players()
    fit, _ = fit_archetypes(DistanceSpace(cdist(points, points, "sqeuclidean")), 3, 5, 0)
    order, correlations = match_archetypes(mixtures, fit.blends)
    assert fit.explained_share > 0.999 and correlations.min() > 0.999
    assert np.abs(fit.blends[:, order] - mixtures).max() < 0.02


def test_new_players_are_placed_from_distances():
    _, points = _triangle_players()
    space = DistanceSpace(cdist(points[:150], points[:150], "sqeuclidean"))
    placed = space.place(cdist(points[150:], points[:150], "sqeuclidean"))
    assert np.allclose(cdist(placed, space.coordinates), cdist(points[150:], points[:150]), atol=1e-6)
