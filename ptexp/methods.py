"""Methods compared in the benchmarks. Everything works on pseudo-bulk data:
X (C x P binary CSR), Y (C x G condition means), n (C cell counts)."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import scipy.sparse as sp
from perturbtensor import PerturbTensor
from perturbtensor._init import estimate_additive_effects

FACTOR_METHODS = ("lowrank_additive", "fm", "independent", "shared")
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
                  tol=1e-5, patience=3, dtype="float64")
    if kind == "lowrank_additive":
        kwargs.update(max_order=1)
    elif kind == "fm":
        # multi-output factorization machine: unrestricted (full-rank) linear term plus
        # low-rank pairwise term with its own gene loadings
        full = int(min(X.shape[1], Y.shape[1]))
        kwargs.update(max_order=2, shared_gene_factors=False, rank=[full, rank])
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
            try:
                m = fit_factor_model(kind, X[keep], Y[keep], n[keep], rank, l2, seed, device)
                errs.append(weighted_mse(m.predict(X[held]), Y[held], n[held]))
            except FloatingPointError:  # every restart diverged: this grid point is unusable
                errs.append(np.inf)
        table.append(dict(rank=rank, l2=l2, cv_mse=float(np.mean(errs)) if errs else np.nan))
    order = sorted(table, key=lambda r: r["cv_mse"]) if folds else list(table)
    for best in order:  # fall back to the next-best grid point if the refit diverges
        try:
            model = fit_factor_model(kind, X, Y, n, best["rank"], best["l2"], seed, device)
            return model, best, table
        except FloatingPointError:
            continue
    raise FloatingPointError(f"{kind}: all grid points diverged")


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


# --------------------------------------------------------------------------- linear baselines
def _cv_pick(fit_predict, X, Y, n, grid, seed, n_folds):
    """Generic version of the selection in `select_and_fit` for closed-form baselines.
    `fit_predict(Xtr, Ytr, ntr, Xte, *params)` returns predictions for Xte."""
    X = sp.csr_matrix(X)
    folds = cv_folds(X, n_folds, seed)
    best, best_err = grid[0], np.inf
    for params in grid:
        errs = []
        for held in folds:
            keep = np.setdiff1d(np.arange(X.shape[0]), held)
            pred = fit_predict(X[keep], Y[keep], n[keep], X[held], *params)
            errs.append(weighted_mse(pred, Y[held], n[held]))
        if errs and np.mean(errs) < best_err:
            best, best_err = params, float(np.mean(errs))
    return best, best_err


def _pair_features(X, pairs=None):
    """Indicator columns for the pairs present in X (or for a given list of pairs)."""
    X = sp.csr_matrix(X)
    rows = [tuple(X.indices[X.indptr[r]:X.indptr[r + 1]]) for r in range(X.shape[0])]
    if pairs is None:
        pairs = sorted({c for c in rows if len(c) == 2})
    col = {c: k for k, c in enumerate(pairs)}
    hit = [(r, col[c]) for r, c in enumerate(rows) if c in col]
    F = sp.csr_matrix((np.ones(len(hit)), tuple(zip(*hit)) if hit else ([], [])),
                      shape=(X.shape[0], len(pairs)))
    return F, pairs


def quadratic_ridge(Xtr, Ytr, ntr, Xte, alpha):
    """Second-order regression with ridge: Y ~ mu + X A + (pair indicators) C.

    The structure of MIMOSCA's interaction model (free coefficient per pair), with a ridge
    instead of an elastic-net penalty.  A pair absent from the training data has no
    coefficient, so its prediction is mu + A_i + A_j."""
    Xtr, Xte = sp.csr_matrix(Xtr), sp.csr_matrix(Xte)
    F, pairs = _pair_features(Xtr)
    D = sp.hstack([np.ones((Xtr.shape[0], 1)), Xtr, F]).toarray()
    w = ntr / ntr.mean()
    pen = np.full(D.shape[1], alpha)
    pen[0] = 0.0
    coef = np.linalg.solve(D.T @ (w[:, None] * D) + np.diag(pen), D.T @ (w[:, None] * Ytr))
    Fte, _ = _pair_features(Xte, pairs)
    Dte = sp.hstack([np.ones((Xte.shape[0], 1)), Xte, Fte]).toarray()
    return Dte @ coef


def factorize_recover(Xtr, Ytr, ntr, Xte, rank, alpha):
    """Simplified factorize-recover in the spirit of FR-Perturb (NOT the official code):
    truncated SVD of the control-centred condition means ("factorize"), then a LASSO
    regression of the factor scores on the design ("recover").  Additive in the perturbations.
    The official implementation uses sparse dictionary learning on single cells and has no
    prediction function."""
    from sklearn.linear_model import Lasso

    Xtr, Xte = sp.csr_matrix(Xtr), sp.csr_matrix(Xte)
    control = n_perts(Xtr) == 0
    mu = (ntr[control, None] * Ytr[control]).sum(0) / ntr[control].sum()
    Yc = Ytr - mu
    w = ntr / ntr.mean()
    _, s, vt = np.linalg.svd(np.sqrt(w)[:, None] * Yc, full_matrices=False)
    r = int(min(rank, (s > s[0] * 1e-10).sum()))
    L = vt[:r].T
    scores = Yc @ L
    scale = scores.std(axis=0, keepdims=True) + 1e-12
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=5000)
    model.fit(Xtr.toarray(), scores / scale, sample_weight=w)
    B = model.coef_.T * scale  # (P, r)
    return mu + (Xte @ B) @ L.T


def select_baseline(name, X, Y, n, Xte, seed, n_folds=2):
    if name == "quadratic_ridge":
        fn, grid = quadratic_ridge, [(a,) for a in (1e-3, 1e-2, 1e-1, 1.0, 10.0)]
    elif name == "factorize_recover":
        fn = factorize_recover
        grid = list(itertools.product((10, 20, 40, 80), (1e-3, 1e-2, 1e-1)))
    else:
        raise ValueError(name)
    best, err = _cv_pick(fn, X, Y, n, grid, seed, n_folds)
    return fn(X, Y, n, Xte, *best), dict(params=str(best), cv_mse=err)
