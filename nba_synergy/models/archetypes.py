"""
models/archetypes.py
====================
Groups player-seasons into archetypes from *style*, never from on/off impact,
so a synergy found later cannot have been baked in by the grouping.

Every rate is shrunk toward the league mean by sample size and z-scored within
season (so "high-volume shooter" means the same in 2020-21 and 2025-26), then
clustered with k-means on whitened principal components.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

MIN_POSS = 1000     # offensive possessions needed to help define the archetypes
FRINGE_POSS = 300   # below this a player-season is "Fringe": no archetype at all

# feature -> (numerator, denominator, shrinkage in denominator units)
RATES = {
    "usage":     (lambda c: c.fga + .44 * c.fta + c.tov, "poss", 200),
    "ast":       (lambda c: c.ast,     "poss", 200),
    "fg3a_rate": (lambda c: c.fg3a,    "poss", 200),
    "pull3":     (lambda c: c.pull3,   "poss", 200),
    "pull2":     (lambda c: c.pull2,   "poss", 200),
    "drive":     (lambda c: c.drive,   "poss", 200),
    "rim":       (lambda c: c.rim,     "poss", 200),
    "finish":    (lambda c: c.finish,  "poss", 200),
    "post":      (lambda c: c.post,    "poss", 200),
    "corner3":   (lambda c: c.corner3, "poss", 200),
    "fg3_share": (lambda c: c.fg3a,    "fga", 40),
    "fta_rate":  (lambda c: c.fta,     "poss", 200),
    "selfmade":  (lambda c: c.fgm - c.astd, "fgm", 30),
    "oreb":      (lambda c: c.oreb,    "poss", 300),
    "dreb":      (lambda c: c.dreb,    "poss", 300),
    "stl":       (lambda c: c.stl,     "poss", 800),
    "blk":       (lambda c: c.blk,     "poss", 500),
}


def build_features(poss: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    long = poss.melt("season", [f"o{i}" for i in range(5)], value_name="player_id")
    n = long.groupby(["season", "player_id"]).size().rename("poss")
    # A few garbage-time players only ever appear on defense; keep them at 0.
    dfn = poss.melt("season", [f"d{i}" for i in range(5)], value_name="player_id")
    n = n.reindex(n.index.union(pd.MultiIndex.from_frame(
        dfn[["season", "player_id"]].drop_duplicates())), fill_value=0).reset_index()
    c = n.merge(counts, on=["season", "player_id"], how="left")
    c[c.select_dtypes("number").columns] = c.select_dtypes("number").fillna(0)
    for f, (num, den, k) in RATES.items():
        x = num(c)
        league = x.groupby(c.season).transform("sum") / c[den].groupby(c.season).transform("sum")
        c[f] = (x + k * league) / (c[den] + k)
    return c


def _zscore(c: pd.DataFrame) -> np.ndarray:
    Z = np.zeros((len(c), len(RATES)))
    for s in c.season.unique():
        m = (c.season == s).values
        core = c[m & (c.poss >= MIN_POSS).values][list(RATES)]
        Z[m] = (c.loc[m, list(RATES)] - core.mean()) / core.std()
    return np.clip(Z, -4, 4)


def embed(c: pd.DataFrame, n_pc: int = 7):
    Z = _zscore(c)
    core = (c.poss >= MIN_POSS).values
    pca = PCA(n_pc, random_state=0).fit(Z[core])
    # Half-whitening: keeps major axes important without letting them dominate.
    return pca.transform(Z) / np.sqrt(np.sqrt(pca.explained_variance_)), core, pca


def choose_k(c: pd.DataFrame, ks=range(4, 13), n_boot: int = 20) -> pd.DataFrame:
    """Silhouette plus bootstrap stability (adjusted Rand index) for each k."""
    E, core, _ = embed(c)
    E = E[core]
    rng = np.random.default_rng(0)
    rows = []
    for k in ks:
        base = KMeans(k, n_init=20, random_state=0).fit(E)
        ari = [adjusted_rand_score(base.labels_, KMeans(k, n_init=5, random_state=b)
               .fit(E[rng.integers(0, len(E), len(E))]).predict(E)) for b in range(n_boot)]
        rows.append((k, silhouette_score(E, base.labels_), np.mean(ari), np.bincount(base.labels_).min()))
    return pd.DataFrame(rows, columns=["k", "silhouette", "stability", "smallest"])


def fit_archetypes(c: pd.DataFrame, k: int, seed: int = 0):
    """Adds integer `arch` (-1 = Fringe). Returns (table, z-scored centroids)."""
    E, core, _ = embed(c)
    km = KMeans(k, n_init=50, random_state=seed).fit(E[core])
    c = c.copy()
    c["arch"] = np.where(c.poss >= FRINGE_POSS, km.predict(E), -1)
    c["dist"] = np.linalg.norm(E - km.cluster_centers_[km.predict(E)], axis=1)
    Z = pd.DataFrame(_zscore(c), columns=list(RATES))
    return c, Z[core].groupby(c.arch.values[core]).mean()


# Archetype names, matched to centroids by signature (z-score weights).
SIGNATURES = {
    "Pull-Up Creator":   {"pull3": 2, "usage": 1, "selfmade": 1},
    "Midrange Creator":  {"pull2": 2, "usage": 1, "post": .5},
    "Downhill Slasher":  {"drive": 2, "rim": 1, "fta_rate": 1, "pull3": -1, "dreb": -.5},
    "Hub Big":           {"post": 2, "dreb": 1, "usage": 1},
    "Rim-Running Big":   {"finish": 2, "oreb": 1.5, "blk": 1, "fg3_share": -1},
    "Table-Setter":      {"ast": 2, "usage": -1, "selfmade": 1, "pull3": -.5},
    "Spot-Up Shooter":   {"fg3_share": 2, "corner3": 1, "rim": -1},
    "Disruptor":         {"stl": 3, "usage": -.5},
    "Connector Forward": {},
}
ORDER = list(SIGNATURES)


def name_archetypes(centroids: pd.DataFrame) -> dict:
    """cluster id -> name, by best one-to-one match (9 clusters only)."""
    from scipy.optimize import linear_sum_assignment
    W = pd.DataFrame(SIGNATURES).T.reindex(columns=centroids.columns).fillna(0).values
    norm = np.linalg.norm(W, axis=1, keepdims=True)
    score = centroids.values @ (W / np.where(norm == 0, 1, norm)).T
    r, c = linear_sum_assignment(-score)
    return {int(centroids.index[i]): ORDER[j] for i, j in zip(r, c)}
