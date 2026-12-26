"""
models/player_archetypes.py
===========================
One archetype label per player-season, kept as the comparison for the
several-skills-per-player approach in player_skills.py.

Labels come from playing *style*, never from on/off impact, so a synergy found
later cannot have been baked in by the grouping. Every rate is shrunk toward
the league mean by sample size, z-scored within season, and clustered with
k-means on scaled principal components.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROTATION_POSSESSIONS = 1000   # offensive possessions needed to help define the archetypes
MINIMUM_POSSESSIONS = 300     # below this a player-season gets no label or skills
LOW_MINUTES = -1              # archetype id for those players

# style rate -> (numerator, denominator, shrinkage in denominator units)
STYLE_RATES = {
    "usage":                     (lambda c: c.fga + .44 * c.fta + c.tov, "possessions", 200),
    "assists":                   (lambda c: c.ast,                "possessions", 200),
    "three_point_attempts":      (lambda c: c.fg3a,               "possessions", 200),
    "pullup_threes":             (lambda c: c.pullup_threes,      "possessions", 200),
    "pullup_twos":               (lambda c: c.pullup_twos,        "possessions", 200),
    "drives":                    (lambda c: c.drives,             "possessions", 200),
    "rim_attempts":              (lambda c: c.rim_attempts,       "possessions", 200),
    "cuts_lobs_putbacks":        (lambda c: c.cuts_lobs_putbacks, "possessions", 200),
    "post_up_shots":             (lambda c: c.post_up_shots,      "possessions", 200),
    "corner_threes":             (lambda c: c.corner_threes,      "possessions", 200),
    "three_point_share_of_shots": (lambda c: c.fg3a,              "fga", 40),
    "free_throw_attempts":       (lambda c: c.fta,                "possessions", 200),
    "unassisted_share_of_makes": (lambda c: c.fgm - c.assisted_makes, "fgm", 30),
    "offensive_rebounds":        (lambda c: c.oreb,               "possessions", 300),
    "defensive_rebounds":        (lambda c: c.dreb,               "possessions", 300),
    "steals":                    (lambda c: c.stl,                "possessions", 800),
    "blocks":                    (lambda c: c.blk,                "possessions", 500),
}

# Archetype name -> the style rates (z-score weights) that identify it.
ARCHETYPE_SIGNATURES = {
    "Pull-Up Shot Creator":      {"pullup_threes": 2, "usage": 1, "unassisted_share_of_makes": 1},
    "Midrange Shot Creator":     {"pullup_twos": 2, "usage": 1, "post_up_shots": .5},
    "Rim-Attacking Driver":      {"drives": 2, "rim_attempts": 1, "free_throw_attempts": 1,
                                  "pullup_threes": -1, "defensive_rebounds": -.5},
    "High-Usage Post Big":       {"post_up_shots": 2, "defensive_rebounds": 1, "usage": 1},
    "Rim-Running Big":           {"cuts_lobs_putbacks": 2, "offensive_rebounds": 1.5, "blocks": 1,
                                  "three_point_share_of_shots": -1},
    "Pass-First Ball Handler":   {"assists": 2, "usage": -1, "unassisted_share_of_makes": 1, "pullup_threes": -.5},
    "Spot-Up Shooter":           {"three_point_share_of_shots": 2, "corner_threes": 1, "rim_attempts": -1},
    "High-Steals Role Player":   {"steals": 3, "usage": -.5},
    "Balanced Role Player":      {},
}
ARCHETYPE_COUNT = len(ARCHETYPE_SIGNATURES)


def build_player_seasons(possessions: pd.DataFrame, player_counts: pd.DataFrame) -> pd.DataFrame:
    """One row per player-season with counting stats and shrunken style rates."""
    on_offense = possessions.melt("season", [f"offense_player_{i}" for i in range(5)], value_name="player_id")
    on_defense = possessions.melt("season", [f"defense_player_{i}" for i in range(5)], value_name="player_id")
    possession_counts = on_offense.groupby(["season", "player_id"]).size().rename("possessions")
    # A few garbage-time players only ever appear on defense; keep them at 0.
    defenders = pd.MultiIndex.from_frame(on_defense[["season", "player_id"]].drop_duplicates())
    possession_counts = possession_counts.reindex(possession_counts.index.union(defenders), fill_value=0).reset_index()
    player_seasons = possession_counts.merge(player_counts, on=["season", "player_id"], how="left")
    numeric = player_seasons.select_dtypes("number").columns
    player_seasons[numeric] = player_seasons[numeric].fillna(0)
    for rate, (numerator, denominator, shrinkage) in STYLE_RATES.items():
        amount, opportunities = numerator(player_seasons), player_seasons[denominator]
        season = player_seasons.season
        league_rate = amount.groupby(season).transform("sum") / opportunities.groupby(season).transform("sum")
        player_seasons[rate] = (amount + shrinkage * league_rate) / (opportunities + shrinkage)
    return player_seasons


def _style_z_scores(player_seasons: pd.DataFrame) -> np.ndarray:
    z_scores = np.zeros((len(player_seasons), len(STYLE_RATES)))
    for season in player_seasons.season.unique():
        in_season = (player_seasons.season == season).values
        rotation = player_seasons[in_season & (player_seasons.possessions >= ROTATION_POSSESSIONS).values]
        rotation = rotation[list(STYLE_RATES)]
        z_scores[in_season] = (player_seasons.loc[in_season, list(STYLE_RATES)] - rotation.mean()) / rotation.std()
    return np.clip(z_scores, -4, 4)


def _style_coordinates(player_seasons: pd.DataFrame, component_count: int = 7):
    z_scores = _style_z_scores(player_seasons)
    is_rotation = (player_seasons.possessions >= ROTATION_POSSESSIONS).values
    pca = PCA(component_count, random_state=0).fit(z_scores[is_rotation])
    # Half-whitening: keeps major axes important without letting them dominate.
    return pca.transform(z_scores) / np.sqrt(np.sqrt(pca.explained_variance_)), is_rotation


def compare_archetype_counts(player_seasons, archetype_counts=range(4, 13), bootstrap_count=20) -> pd.DataFrame:
    """Silhouette plus bootstrap stability (adjusted Rand index) for each count."""
    coordinates, is_rotation = _style_coordinates(player_seasons)
    coordinates = coordinates[is_rotation]
    rng = np.random.default_rng(0)
    results = []
    for count in archetype_counts:
        labels = KMeans(count, n_init=20, random_state=0).fit(coordinates).labels_
        agreement = []
        for seed in range(bootstrap_count):
            resample = coordinates[rng.integers(0, len(coordinates), len(coordinates))]
            refit = KMeans(count, n_init=5, random_state=seed).fit(resample)
            agreement.append(adjusted_rand_score(labels, refit.predict(coordinates)))
        results.append((count, silhouette_score(coordinates, labels), np.mean(agreement), np.bincount(labels).min()))
    return pd.DataFrame(results, columns=["archetype_count", "silhouette", "stability", "smallest_group"])


def assign_archetypes(player_seasons: pd.DataFrame) -> pd.DataFrame:
    """Adds `archetype_id` (LOW_MINUTES = none) and a readable `archetype`."""
    coordinates, is_rotation = _style_coordinates(player_seasons)
    clusters = KMeans(ARCHETYPE_COUNT, n_init=50, random_state=0).fit(coordinates[is_rotation])
    player_seasons = player_seasons.copy()
    has_minutes = player_seasons.possessions >= MINIMUM_POSSESSIONS
    player_seasons["archetype_id"] = np.where(has_minutes, clusters.predict(coordinates), LOW_MINUTES)

    # Name each cluster by its best one-to-one match with the signatures.
    z_scores = pd.DataFrame(_style_z_scores(player_seasons), columns=list(STYLE_RATES))[is_rotation]
    cluster_styles = z_scores.groupby(player_seasons.archetype_id.values[is_rotation]).mean()
    signatures = pd.DataFrame(ARCHETYPE_SIGNATURES).T.reindex(columns=list(STYLE_RATES)).fillna(0).values
    lengths = np.linalg.norm(signatures, axis=1, keepdims=True)
    match_scores = cluster_styles.values @ (signatures / np.where(lengths == 0, 1, lengths)).T
    cluster_rows, signature_rows = linear_sum_assignment(-match_scores)
    names = {cluster_styles.index[c]: list(ARCHETYPE_SIGNATURES)[s] for c, s in zip(cluster_rows, signature_rows)}
    player_seasons["archetype"] = player_seasons.archetype_id.map(names).fillna("Low Minutes")
    return player_seasons
