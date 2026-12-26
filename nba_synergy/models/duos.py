"""
models/duos.py
==============
Named duos: what the skill model expects, plus what is left over.

A duo's own residual is mostly noise (two teammates with 2,000 shared
possessions still carry a +/-2.6 pts/100 standard error), so it is measured on
odd and even games separately and shrunk by how well the halves agree.
"""

import numpy as np
import pandas as pd

from models.synergy import DEF, I5, J5, OFF, SIGMA2, TAU, PlayerModel, aggregate
import scipy.linalg as sla


def fit_residual(m, Z, beta_z, mask):
    """Per-cell residual after player effects and skill terms, plus effects."""
    L, c = m.factor(TAU, SIGMA2, mask)
    # Refit players against y with the skill prediction already removed.
    adj = Z @ beta_z
    X, w = m.X[mask], m.w[mask]
    b = X.T @ (w * (m.y[mask] - adj[mask]))
    u = sla.cho_solve((L, True), b, check_finite=False)
    return m.y[mask] - adj[mask] - X @ u, u


def pair_table(m, values, mask, side):
    """Possession-weighted mean of `values` for each same-season duo."""
    R, w = m.row[side][mask], m.w[mask]
    a, b = R[:, I5], R[:, J5]
    lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
    d = pd.DataFrame({"i": lo, "j": hi, "n": np.repeat(w, 10), "v": np.repeat(w * values, 10)})
    g = d.groupby(["i", "j"]).sum()
    g["v"] /= g.n
    return g


def split_half(h1, h2, min_n):
    """Correlation between halves and the implied true SD of the quantity."""
    j = h1.join(h2, lsuffix="1", rsuffix="2", how="inner")
    j = j[(j.n1 >= min_n) & (j.n2 >= min_n)]
    w = np.sqrt(j.n1 * j.n2)
    c = np.cov(j.v1, j.v2, aweights=w)
    return c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]), np.sqrt(max(c[0, 1], 0)), len(j)
