"""Candidate player-to-player distances, learned from odd/even-game differences."""
import numpy as np
from scipy.spatial.distance import cdist


def _shrunk_whitener(noise, shrinkage):
    target = np.diag(np.maximum(np.diag(noise), 1e-10))
    values, vectors = np.linalg.eigh((1 - shrinkage) * noise + shrinkage * target)
    return vectors / np.sqrt(np.maximum(values, 1e-10)) @ vectors.T


def candidate_projections(odd, even, shrinkages):
    """Each candidate is a matrix; distance is Euclidean after multiplying by it.

    `odd` and `even` are season-centred half profiles of the learning players only.
    Noise is the covariance of the half differences. Signal is what the two halves share.
    """
    noise = np.cov((odd - even).T) / 2
    signal = (odd.T @ even + even.T @ odd) / (2 * len(odd))
    noise_variance = np.maximum(np.diag(noise), 1e-10)
    signal_variance = np.maximum(np.diag(signal), 0)
    total_variance = noise_variance + signal_variance
    candidates = {
        "unweighted": np.eye(len(noise)),
        "each feature scaled to unit variance": np.diag(1 / np.sqrt(total_variance)),
        "each feature weighted by signal over noise": np.diag(np.sqrt(signal_variance / total_variance / noise_variance)),
    }
    for shrinkage in shrinkages:
        whitener = _shrunk_whitener(noise, shrinkage)
        candidates[f"whitened by noise covariance, shrinkage {shrinkage}"] = whitener
        values, vectors = np.linalg.eigh(whitener @ signal @ whitener)
        kept = values > 0
        reliability = np.sqrt(values[kept] / (1 + values[kept]))
        candidates[f"whitened, then weighted by reliability, shrinkage {shrinkage}"] = whitener @ vectors[:, kept] * reliability
    return candidates


def self_identification(odd, even, projection, seasons, chosen, cosine=False, groups=None):
    """How often a player's odd-game profile is closest to his own even-game profile.

    The gallery is every eligible player of the same season (or same season and group).
    """
    a, b = odd @ projection, even @ projection
    hits, chance, tested = [], [], []
    keys = seasons if groups is None else np.array([f"{s}-{g}" for s, g in zip(seasons, groups)])
    for key in np.unique(keys):
        gallery = np.flatnonzero(keys == key)
        asked = np.flatnonzero(chosen[gallery])
        if len(asked) == 0 or len(gallery) < 2:
            continue
        distances = cdist(a[gallery[asked]], b[gallery], "cosine" if cosine else "euclidean")
        hits += list(distances.argmin(1) == asked)
        chance += [1 / len(gallery)] * len(asked)
    return {"rate": float(np.mean(hits)), "chance": float(np.mean(chance)), "player_seasons": len(hits),
            "standard_error": float(np.std(hits) / np.sqrt(len(hits)))}


def squared_distances(points, others=None):
    return cdist(points, points if others is None else others, "sqeuclidean")


def half_reliability(odd_points, even_points):
    """Share of a half-season profile that repeats in the other half."""
    shared = (odd_points * even_points).sum()
    return shared / np.sqrt((odd_points ** 2).sum() * (even_points ** 2).sum())


def possessions_needed(odd_points, even_points, possessions, required, window=300, step=25):
    """Smallest season total whose full-season reliability reaches `required` and stays there."""
    order = np.argsort(possessions)
    centres, reliabilities = [], []
    for start in range(0, len(order) - window + 1, step):
        rows = order[start:start + window]
        half = half_reliability(odd_points[rows], even_points[rows])
        centres.append(float(np.median(possessions[rows])))
        reliabilities.append(float(2 * half / (1 + half)))
    below = [index for index, value in enumerate(reliabilities) if value < required]
    first = 0 if not below else below[-1] + 1
    if first == len(centres):
        raise ValueError("no possession total reaches the required reliability")
    return centres[first], list(zip(centres, reliabilities))
