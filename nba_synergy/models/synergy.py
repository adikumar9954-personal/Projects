"""
models/synergy.py
=================
Joint model of points per possession:

    y = season x home x score margin
        + sum of 5 offensive player effects + sum of 5 defensive player effects
        + archetype counts
        + PAIR TERMS (10 offensive pairs, 10 defensive pairs)

Player effects have a career part and a season part, both ridge-shrunk (a
mixed model). Because all ten players are controlled for, a pair term only
picks up what the two do *together* beyond their individual impact.

The player block is factorised once; pair terms are then tested through its
Schur complement, which makes hundreds of permutation refits cheap.
All effects are in points per 100 possessions.
"""

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp

OFF = [f"o{i}" for i in range(5)]
DEF = [f"d{i}" for i in range(5)]
I5, J5 = np.triu_indices(5, 1)


MARGIN_BINS = [-np.inf, -15.5, -5.5, 5.5, 15.5, np.inf]

# Player effect SDs (career off, season off, career def, season def) and
# residual SD per possession, in points per 100. From estimate_variances().
TAU = (1.65, 1.05, 1.55, .78)
SIGMA2 = 118.3 ** 2


def aggregate(poss: pd.DataFrame, extra=()) -> pd.DataFrame:
    """Collapse possessions to (season, home, score margin, 10 players) cells.

    Margin is controlled because teams ease off with a lead: without it, good
    duos would look worse than they are simply for being ahead.
    """
    poss = poss.assign(mbin=np.digitize(poss.margin, MARGIN_BINS))
    g = poss.groupby(["season", "home", "mbin", *extra, *OFF, *DEF], sort=False).pts
    return g.agg(["size", "mean"]).reset_index().rename(columns={"size": "n", "mean": "y"})


class PlayerModel:
    """Nuisance design: season x home x margin + player effects."""

    def __init__(self, cells: pd.DataFrame, table: pd.DataFrame):
        self.cells, self.table = cells, table
        key = pd.MultiIndex.from_frame(table[["season", "player_id"]])
        n = len(cells)
        s = np.repeat(cells.season.values, 5)
        self.row = np.stack([                                   # index into `table`
            key.get_indexer(pd.MultiIndex.from_arrays([s, cells[c].values.ravel()])).reshape(n, 5)
            for c in (OFF, DEF)])
        assert (self.row >= 0).all()
        arch = table.arch.values
        # Fringe player-seasons share one season-level column.
        ps = np.where(arch >= 0, np.arange(len(table)), len(table) + table.season.values)
        ps = np.unique(ps, return_inverse=True)[1]
        pl = np.unique(table.player_id.values, return_inverse=True)[1]
        self.n_pl, self.n_ps = pl.max() + 1, ps.max() + 1
        self.pl, self.ps = pl, ps
        fix = np.unique(cells.season.values * 100 + cells.home.values * 10 + cells.mbin.values, return_inverse=True)[1]
        self.n_fix = fix.max() + 1
        r = np.repeat(np.arange(n), 5)
        blocks = [sp.csr_matrix((np.ones(n), (np.arange(n), fix)), (n, self.n_fix))]
        self.groups = [slice(0, self.n_fix)]
        for side in (0, 1):
            for ids, m in ((pl, self.n_pl), (ps, self.n_ps)):
                blocks.append(sp.csr_matrix((np.ones(5 * n), (r, ids[self.row[side]].ravel())), (n, m)))
                a = self.groups[-1].stop
                self.groups.append(slice(a, a + m))
        self.X = sp.hstack(blocks).tocsr()
        self.w = cells.n.values.astype(float)
        self.y = cells.y.values * 100.0

    def penalty(self, tau, sigma2):
        lam = np.zeros(self.X.shape[1]) + 1e-6
        for g, t in zip(self.groups[1:], tau):
            lam[g] = sigma2 / t ** 2
        return lam

    def gram(self, mask=None):
        X, w, y = (self.X, self.w, self.y) if mask is None else (self.X[mask], self.w[mask], self.y[mask])
        XW = X.multiply(w[:, None]).tocsr()
        return (XW.T @ X).toarray(), XW.T @ y

    def factor(self, tau, sigma2, mask=None):
        A, b = self.gram(mask)
        A[np.diag_indices_from(A)] += self.penalty(tau, sigma2)
        L = sla.cholesky(A, lower=True, overwrite_a=True, check_finite=False)
        return L, sla.solve_triangular(L, b, lower=True, check_finite=False)


def pair_design(m: PlayerModel, arch: np.ndarray, K: int):
    """Archetype counts then pair counts, offense then defense. Fringe = K."""
    a = np.where(arch < 0, K, arch)
    iu = np.triu_indices(K + 1)
    idx = np.zeros((K + 1, K + 1), int)
    idx[iu] = np.arange(len(iu[0]))
    idx = np.maximum(idx, idx.T)
    n, P = len(m.w), len(iu[0])
    mains, pairs = [], []
    for side in (0, 1):
        A = a[m.row[side]]
        mains.append(sp.csr_matrix((np.ones(5 * n), (np.repeat(np.arange(n), 5), A.ravel())), (n, K + 1)))
        pairs.append(sp.csr_matrix((np.ones(10 * n), (np.repeat(np.arange(n), 10),
                                    idx[A[:, I5], A[:, J5]].ravel())), (n, P)))
    return sp.hstack(mains).tocsr(), sp.hstack(pairs).tocsr(), iu


def schur(m, L, c, Z, mask=None):
    """Normal equations for Z after absorbing the player block."""
    X, w, y = (m.X, m.w, m.y) if mask is None else (m.X[mask], m.w[mask], m.y[mask])
    if mask is not None:
        Z = Z[mask]
    if not sp.issparse(Z):
        ZW = Z * w[:, None]
        M = sla.solve_triangular(L, X.T @ ZW, lower=True, check_finite=False)
        return ZW.T @ Z - M.T @ M, ZW.T @ y - M.T @ c
    ZW = sp.csr_matrix(Z).multiply(w[:, None]).tocsr()
    M = sla.solve_triangular(L, (X.T @ ZW).toarray(), lower=True, check_finite=False)
    return (ZW.T @ Z).toarray() - M.T @ M, ZW.T @ y - M.T @ c


def solve_pairs(Sz, bz, n_main, tau_pair, sigma2):
    """Posterior for pair terms. Returns (mean, cov, gain).

    gain = 2 x log-likelihood improvement over a model with no pair terms.
    """
    lam = np.r_[np.full(n_main, 1e-2), np.full(len(bz) - n_main, sigma2 / tau_pair ** 2)]
    C = np.linalg.inv(Sz + np.diag(lam))
    beta = C @ bz
    sm, bm = Sz[:n_main, :n_main] + 1e-2 * np.eye(n_main), bz[:n_main]
    gain = (bz @ beta - bm @ np.linalg.solve(sm, bm)) / sigma2
    return beta[n_main:], sigma2 * C[n_main:, n_main:], gain


def estimate_variances(m: PlayerModel, mains, pairs, n_iter=12, tau=(1.5, 1, 1.2, .8), tau_pair=.3):
    """EM for player and pair standard deviations and the residual variance."""
    tau = list(tau)
    p, N = m.X.shape[1], len(m.y)
    Z = sp.hstack([mains, pairs]).tocsr()
    full = sp.hstack([m.X, Z]).tocsr()
    FW = full.multiply(m.w[:, None]).tocsr()
    G0, b = (FW.T @ full).toarray(), FW.T @ m.y
    yy = (m.w * m.y ** 2).sum()
    nm = mains.shape[1]
    gs = m.groups[1:] + [slice(p + nm, full.shape[1])]
    # Cell means carry variance sigma2/n, so residual SS / N cells estimates sigma2.
    sigma2 = np.average((m.y - np.average(m.y, weights=m.w)) ** 2 * m.w)
    hist = []
    for _ in range(n_iter):
        lam = np.r_[m.penalty(tau, sigma2), np.full(nm, 1e-2),
                    np.full(pairs.shape[1], sigma2 / tau_pair ** 2)]
        A = G0.copy()
        A[np.diag_indices_from(A)] += lam
        c = sla.cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
        beta = sla.cho_solve(c, b, check_finite=False)
        inv, _ = sla.lapack.dpotri(c[0], lower=1, overwrite_c=1)
        diag = np.diag(inv).copy()
        del A, inv, c
        new = [float(np.sqrt(np.mean(beta[g] ** 2 + sigma2 * diag[g]))) for g in gs]
        edf = len(beta) - (lam * diag).sum()
        sigma2 = float((yy - 2 * beta @ b + beta @ (G0 @ beta)) / (N - edf))
        tau, tau_pair = new[:4], new[4]
        hist.append([*new, sigma2 ** .5])
    return tau, tau_pair, sigma2, hist


def heldout_test(m, Z, n_main, tau, tau_pair, sigma2, seasons):
    """Train pair terms on the other seasons, then regress the held-out season
    on the predicted synergy with that season's own player effects refitted.
    A real pattern has slope near 1; noise has slope 0."""
    s = m.cells.season.values
    rows = []
    for t in seasons:
        tr, te = s != t, s == t
        L, c = m.factor(tau, sigma2, tr)
        beta, _, _ = solve_pairs(*schur(m, L, c, Z, tr), n_main, tau_pair, sigma2)
        score = Z[:, n_main:] @ beta
        L, c = m.factor(tau, sigma2, te)
        Zt = (sp.hstack([Z[:, :n_main], sp.csr_matrix(score[:, None])]).tocsr() if sp.issparse(Z)
              else np.column_stack([Z[:, :n_main], score]))
        Sz, bz = schur(m, L, c, Zt, te)
        C = np.linalg.inv(Sz + np.diag(np.r_[np.full(n_main, 1e-2), 1e-9]))
        rows.append((t, (C @ bz)[-1], np.sqrt(sigma2 * C[-1, -1]), score[te].std()))
    df = pd.DataFrame(rows, columns=["season", "slope", "se", "score_sd"])
    w = 1 / df.se ** 2
    pooled = (df.slope * w).sum() / w.sum(), w.sum() ** -.5
    return df, pooled


def tune_tau_pair(Sz, bz, n_main, sigma2, grid=np.r_[1e-3, np.arange(.05, 1.55, .05)]):
    """Marginal likelihood of the pair-effect SD (0 = no archetype synergy)."""
    sm = Sz[:n_main, :n_main] + 1e-2 * np.eye(n_main)
    R = Sz[n_main:, :n_main] @ np.linalg.inv(sm)
    S = Sz[n_main:, n_main:] - R @ Sz[:n_main, n_main:]
    b = bz[n_main:] - R @ bz[:n_main]
    ev, U = np.linalg.eigh(S)
    ev, q = np.maximum(ev, 0), (U.T @ b) ** 2
    ll = [.5 * (q / (ev + sigma2 / t ** 2)).sum() / sigma2 - .5 * np.log1p(ev * t ** 2 / sigma2).sum() for t in grid]
    return pd.DataFrame({"tau": grid, "loglik": ll})


def unshrunk(Sz, bz, n_main, sigma2=SIGMA2):
    """Plain (unpenalised) pair estimates and standard errors."""
    C = np.linalg.inv(Sz + np.diag(np.r_[np.full(n_main, 1e-2), np.full(len(bz) - n_main, 1e-9)]))
    return (C @ bz)[n_main:], np.sqrt(sigma2 * np.diag(C)[n_main:])
