"""Bilinear regression with fixed embeddings (Ahlmann-Eltze, Huber & Anders 2025).

Orientation used here: rows are conditions.

    Y_hat = 1 b^T + P W^T G^T        Y: (N, n_genes)   P: (N, L)   G: (n_genes, K)   W: (K, L)

G and P are fixed; W and the intercept b are estimated.  G=None means the identity.

penalty="gram" (the original): ridge terms on the two Gram matrices,

    W = (G^T G + lam_g I)^-1  G^T Yc^T Pc  (Pc^T Pc + lam_p I)^-1 ,

which is the minimiser of
    ||Yc - Pc W^T G^T||^2 + lam_p ||G W||^2 + lam_g ||W Pc^T||^2 + lam_g lam_p ||W||^2 .
penalty="frobenius": the ordinary ridge  ||Yc - Pc W^T G^T||^2 + lam_p ||W||^2  (lam_g unused).
The two agree when G has orthonormal columns and lam_g = 0.

intercept="rowmean" (the original): b = unweighted mean of Y over the training conditions,
    Yc = Y - b, Pc = P; no weights.
intercept="joint" (extension used in the benchmark): b is estimated jointly with W and is not
    penalised; with weights w = n / sum(n) this gives b = ybar - G W pbar and
    Yc = sqrt(w) (Y - ybar), Pc = sqrt(w) (P - pbar), as in ptexp.additive.
"""
from __future__ import annotations

import numpy as np


def _ridge_factor(M, lam):
    """V, f such that (M^T M + lam I)^-1 M^T = V diag(f) U^T; pseudo-inverse if lam = 0."""
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    ok = s > s[0] * 1e-10 if s.size and s[0] > 0 else np.zeros(s.size, bool)
    f = np.zeros_like(s)
    f[ok] = s[ok] / (s[ok] ** 2 + lam)
    return u, s, vt, f


def centre(Y, P, n=None, intercept="joint"):
    Y, P = np.asarray(Y, dtype=np.float64), np.asarray(P, dtype=np.float64)
    if intercept == "rowmean":
        ybar = Y.mean(axis=0)
        return Y - ybar, P, ybar, np.zeros(P.shape[1])
    w = np.full(Y.shape[0], 1 / Y.shape[0]) if n is None else np.asarray(n, float) / np.sum(n)
    ybar, pbar = w @ Y, w @ P
    s = np.sqrt(w)[:, None]
    return s * (Y - ybar), s * (P - pbar), ybar, pbar


def fit(Y, P, G=None, n=None, lam_g=0.0, lam_p=0.0, intercept="joint", penalty="gram"):
    """Returns (b, W) with W of shape (K, L)."""
    Yc, Pc, ybar, pbar = centre(Y, P, n, intercept)
    up, sp, vpt, fp = _ridge_factor(Pc, lam_p if penalty == "gram" else 0.0)
    if penalty == "gram":
        right = (Yc.T @ up) * fp @ vpt  # Yc^T Pc (Pc^T Pc + lam_p I)^-1, (n_genes, L)
        if G is None:
            W = right / (1.0 + lam_g)
        else:
            ug, sg, vgt, fg = _ridge_factor(np.asarray(G, dtype=np.float64), lam_g)
            W = vgt.T @ (fg[:, None] * (ug.T @ right))
    elif penalty == "frobenius":
        if G is None:
            ug, sg, vgt = None, np.ones(Yc.shape[1]), None
            core = Yc.T @ up
        else:
            ug, sg, vgt = np.linalg.svd(np.asarray(G, dtype=np.float64), full_matrices=False)
            core = ug.T @ (Yc.T @ up)
        core = core * (sg[:, None] * sp[None, :]) / (sg[:, None] ** 2 * sp[None, :] ** 2 + lam_p)
        W = core @ vpt if vgt is None else vgt.T @ core @ vpt
    else:
        raise ValueError(penalty)
    GW = W if G is None else np.asarray(G, dtype=np.float64) @ W
    return ybar - GW @ pbar, W


def predict(b, W, P, G=None):
    eff = np.asarray(P, dtype=np.float64) @ W.T
    return b[None, :] + (eff if G is None else eff @ np.asarray(G, dtype=np.float64).T)


def objective(b, W, Y, P, G=None, n=None, lam_g=0.0, lam_p=0.0, intercept="joint",
              penalty="gram"):
    """The function minimised by `fit` (for checks)."""
    Y, P = np.asarray(Y, dtype=np.float64), np.asarray(P, dtype=np.float64)
    if intercept == "rowmean":
        w, Pc = np.ones(Y.shape[0]), P
    else:
        w = np.full(Y.shape[0], 1 / Y.shape[0]) if n is None else np.asarray(n, float) / np.sum(n)
        Pc = np.sqrt(w)[:, None] * (P - w @ P)
    GW = W if G is None else np.asarray(G, dtype=np.float64) @ W
    loss = float((w[:, None] * (Y - predict(b, W, P, G)) ** 2).sum())
    if penalty == "frobenius":
        return loss + lam_p * float((W ** 2).sum())
    return (loss + lam_p * float((GW ** 2).sum()) + lam_g * float(((W @ Pc.T) ** 2).sum())
            + lam_g * lam_p * float((W ** 2).sum()))


# --------------------------------------------------------------------------- fast path
# With the Gram penalty the two sides separate:
#     effects = (P_new - pbar) C(lam_p),   C = (Pc^T Pc + lam_p I)^-1 Pc^T Yc    (ridge on P)
#     Y_hat   = ybar + effects S_G,        S_G = G (G^T G + lam_g I)^-1 G^T      (gene smoother)
class PertPath:
    """Ridge regression on the perturbation features for many lam_p (one SVD)."""

    def __init__(self, Y, P, n):
        self.Yc, self.Pc, self.ybar, self.pbar = centre(Y, P, n, "joint")
        u, self.s, self.vt, _ = _ridge_factor(self.Pc, 0.0)
        self.ok = self.s > self.s[0] * 1e-10
        self.uty = u.T @ self.Yc

    def effects(self, P_new, lam_p):
        f = np.where(self.ok, self.s / (self.s ** 2 + lam_p), 0.0)
        return ((np.asarray(P_new, dtype=np.float64) - self.pbar) @ self.vt.T) * f @ self.uty


def compress_rows(H):
    """H (P, L) with L >> P -> (P, r) with the same Gram matrix H H^T (exact for the Gram
    penalty: predictions depend on the features only through inner products)."""
    u, s, _ = np.linalg.svd(np.asarray(H, dtype=np.float64), full_matrices=False)
    keep = s > s[0] * 1e-10
    return u[:, keep] * s[keep]
