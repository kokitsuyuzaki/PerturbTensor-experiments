"""Methods compared in the benchmarks. Everything works on pseudo-bulk data:
X (C x P binary CSR), Y (C x G condition means), n (C cell counts)."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import scipy.sparse as sp
from perturbtensor import PerturbTensor
from perturbtensor._init import estimate_additive_effects

FACTOR_METHODS = ("lowrank_additive", "independent", "shared")
N_INIT = 5


def n_perts(X) -> np.ndarray:
    return np.diff(sp.csr_matrix(X).indptr)


def additive_fit(X, Y, n):
    """Intercept and full-rank main effects from controls and single perturbations."""
    return estimate_additive_effects(sp.csr_matrix(X), Y, n)


def additive_predict(mu, A, X):
    return mu[None, :] + np.asarray(sp.csr_matrix(X) @ A.T)


def fit_factor_model(kind, X, Y, n, rank, l2, seed, device="cpu", n_init=N_INIT):
    if kind not in FACTOR_METHODS:
        raise ValueError(kind)
    rank = int(min(rank, X.shape[1], Y.shape[1]))
    kwargs = dict(rank=rank, l2=l2, n_init=n_init, random_state=seed, device=device,
                  tol=1e-5, patience=3)
    if kind == "lowrank_additive":
        kwargs.update(max_order=1)
    else:
        kwargs.update(max_order=2, shared_gene_factors=(kind == "shared"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PerturbTensor(**kwargs).fit(X, Y, sample_weight=n)


def weighted_mse(pred, Y, n):
    return float((n[:, None] * (pred - Y) ** 2).sum() / (n.sum() * Y.shape[1]))


def cv_folds(X, n_folds, seed):
    """Folds over the rows with >= 2 perturbations; all other rows are always in training."""
    multi = np.flatnonzero(n_perts(X) >= 2)
    rng = np.random.default_rng(seed)
    multi = rng.permutation(multi)
    k = min(n_folds, len(multi))
    return [np.sort(part) for part in np.array_split(multi, k)] if k >= 2 else []


def select_and_fit(kind, X, Y, n, grid, seed, n_folds=3, device="cpu"):
    """Choose (rank, l2) by cross-validation over the training combinations, then refit.

    Returns (model, chosen, table) where table lists the CV error of every grid point."""
    X = sp.csr_matrix(X)
    folds = cv_folds(X, n_folds, seed)
    table = []
    for rank, l2 in grid:
        errs = []
        for held in folds:
            keep = np.setdiff1d(np.arange(X.shape[0]), held)
            m = fit_factor_model(kind, X[keep], Y[keep], n[keep], rank, l2, seed, device)
            errs.append(weighted_mse(m.predict(X[held]), Y[held], n[held]))
        table.append(dict(rank=rank, l2=l2, cv_mse=float(np.mean(errs)) if errs else np.nan))
    if folds:
        best = min(table, key=lambda r: r["cv_mse"])
    else:
        best = table[0]
    model = fit_factor_model(kind, X, Y, n, best["rank"], best["l2"], seed, device)
    return model, best, table


def make_grid(ranks, l2s):
    return list(itertools.product(ranks, l2s))


class RowSpace:
    """Exact compression of the genes for Gaussian fits.

    With C training conditions and G >> C genes, the optimal intercept and gene factors of
    the L2-penalised Gaussian objective lie in the row space of the training matrix Y
    (any component outside it increases both the loss and the penalty).  Fitting
    Z = Y B with an orthonormal basis B (G x C) of that row space therefore gives the same
    objective and the same solution as fitting Y, at a fraction of the cost.
    """

    def __init__(self, Y_train):
        _, s, vt = np.linalg.svd(np.asarray(Y_train, dtype=np.float64), full_matrices=False)
        keep = s > s[0] * 1e-10
        self.B = vt[keep].T

    def compress(self, Y):
        return np.asarray(Y, dtype=np.float64) @ self.B

    def expand(self, Z):
        return np.asarray(Z, dtype=np.float64) @ self.B.T
