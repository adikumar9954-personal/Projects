"""Kernel archetypal analysis that sees nothing but a squared-distance matrix."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls


def project_to_simplex(rows):
    """Closest non-negative weights summing to one, for every row."""
    ordered = -np.sort(-rows, axis=1)
    excess = np.cumsum(ordered, axis=1) - 1
    positions = np.arange(1, rows.shape[1] + 1)
    size = (ordered - excess / positions > 0).sum(1)
    offset = excess[np.arange(len(rows)), size - 1] / size
    return np.maximum(rows - offset[:, None], 0)


class DistanceSpace:
    """Double-centres a squared-distance matrix so blends of players have distances."""

    def __init__(self, squared_distances):
        self.row_means = squared_distances.mean(1)
        self.grand_mean = squared_distances.mean()
        kernel = -0.5 * (squared_distances - self.row_means[:, None] - self.row_means[None] + self.grand_mean)
        values, vectors = np.linalg.eigh(kernel)
        kept = values > values.max() * 1e-9
        self.coordinates = vectors[:, kept] * np.sqrt(values[kept])
        self.inverse = vectors[:, kept] / np.sqrt(values[kept])

    def place(self, squared_distances_to_fitted):
        """Coordinates of new players from their distances to the fitted ones."""
        cross = -0.5 * (squared_distances_to_fitted - squared_distances_to_fitted.mean(1, keepdims=True)
                        - self.row_means[None] + self.grand_mean)
        return cross @ self.inverse


@dataclass
class ArchetypeFit:
    archetype_coordinates: np.ndarray
    archetype_recipes: np.ndarray       # archetypes x players, rows sum to one
    blends: np.ndarray                  # players x archetypes, rows sum to one
    explained_share: float


def solve_blends(points, archetypes, iterations=300, start=None):
    """Best mixture of archetypes for each point (accelerated projected gradient)."""
    gram, cross = archetypes @ archetypes.T, points @ archetypes.T
    step = 1 / max(np.linalg.eigvalsh(gram)[-1], 1e-12)
    blends = np.full((len(points), len(archetypes)), 1 / len(archetypes)) if start is None else start
    momentum, pace = blends, 1.0
    for _ in range(iterations):
        updated = project_to_simplex(momentum - step * (momentum @ gram - cross))
        next_pace = (1 + np.sqrt(1 + 4 * pace ** 2)) / 2
        momentum = updated + (pace - 1) / next_pace * (updated - blends)
        if np.abs(updated - blends).max() < 1e-6:
            return updated
        blends, pace = updated, next_pace
    return blends


def _furthest_starts(points, count, random):
    chosen = [random.integers(len(points))]
    nearest = ((points - points[chosen[0]]) ** 2).sum(1)
    for _ in range(count - 1):
        chosen.append(random.choice(len(points), p=nearest / nearest.sum()))
        nearest = np.minimum(nearest, ((points - points[chosen[-1]]) ** 2).sum(1))
    return chosen


def _nearest_blend_of_players(points, target, recipe, added_per_pass=15, passes=60):
    """Project one target onto the hull of the players.

    Solves a small non-negative least-squares problem on the players in use, then adds
    any player who would still shorten the distance, until nobody would. The extra row,
    weighted heavily, makes the weights sum to one.
    """
    scale = np.sqrt((points ** 2).sum(1).max())
    weight = 10 * scale
    working = np.flatnonzero(recipe > 0)
    for _ in range(passes):
        system = np.vstack([points[working].T, np.full(len(working), weight)])
        solution = nnls(system, np.append(target, weight))[0]
        working, solution = working[solution > 0], solution[solution > 0]
        solution = solution / solution.sum()
        projected = solution @ points[working]
        gain = (points - projected) @ (target - projected)
        gain[working] = 0
        candidates = np.argsort(-gain)[:added_per_pass]
        candidates = candidates[gain[candidates] > 1e-5 * scale ** 2]
        if len(candidates) == 0:
            break
        working = np.concatenate([working, candidates])
    full = np.zeros(len(points))
    full[working[:len(solution)]] = solution
    return full


def _fit_once(points, count, random, rounds, tolerance):
    recipes = np.zeros((count, len(points)))
    recipes[np.arange(count), _furthest_starts(points, count, random)] = 1
    archetypes = recipes @ points
    blends = solve_blends(points, archetypes)
    total, previous = (points ** 2).sum(), np.inf
    for _ in range(rounds):
        residual = points - blends @ archetypes
        for index in range(count):
            use = blends[:, index]
            size = use @ use
            if size < 1e-9:   # an archetype nobody uses restarts at the worst-fitted player
                worst = (residual ** 2).sum(1).argmax()
                recipe = np.zeros(len(points))
                recipe[worst] = 1
            else:
                target = archetypes[index] + use @ residual / size
                recipe = _nearest_blend_of_players(points, target, recipes[index])
            updated = recipe @ points
            residual -= np.outer(use, updated - archetypes[index])
            recipes[index], archetypes[index] = recipe, updated
        blends = solve_blends(points, archetypes, 40, blends)
        error = ((points - blends @ archetypes) ** 2).sum()
        if previous - error < tolerance * total:
            break
        previous = error
    blends = solve_blends(points, archetypes)
    return ArchetypeFit(archetypes, recipes, blends, 1 - ((points - blends @ archetypes) ** 2).sum() / total)


def fit_archetypes(space, count, starts, seed, rounds=150, tolerance=2e-6):
    """Best of many random starts. Returns the best fit and every start's explained share."""
    fits = [_fit_once(space.coordinates, count, np.random.default_rng([seed, count, start]), rounds, tolerance)
            for start in range(starts)]
    best = max(fits, key=lambda fit: fit.explained_share)
    return best, [fit.explained_share for fit in fits]


def match_archetypes(reference_blends, other_blends):
    """Pair archetypes one to one by correlation; returns order and matched correlations."""
    count = reference_blends.shape[1]
    correlations = np.nan_to_num(np.corrcoef(reference_blends.T, other_blends.T)[:count, count:])
    rows, columns = linear_sum_assignment(-correlations)
    return columns, correlations[rows, columns]
