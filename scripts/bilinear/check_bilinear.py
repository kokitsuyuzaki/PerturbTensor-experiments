"""Correctness checks of ptexp.bilinear on small synthetic data (run before the real data).

Includes a comparison with the official R function `solve_y_axb` of
const-ae/linear_perturbation_prediction-Paper (benchmark/src/run_linear_pretrained_model.R)
and with tfactprofiler.train_W, when they are available:

    --official  path to a clone of the official repository
    --rscript   Rscript with the Matrix package
    --tfact     path to tfactprofiler/train_perturbation.py
"""
import argparse
import importlib.util
import os
import re
import subprocess
import tempfile

import numpy as np
import scipy.optimize as so

from ptexp import additive as A
from ptexp import bilinear as BL

ap = argparse.ArgumentParser()
ap.add_argument("--official", default="data/bilinear/official/repo")
ap.add_argument("--rscript", default=os.path.expanduser("~/anaconda3/envs/r_4.3/bin/Rscript"))
ap.add_argument("--tfact", default="data/bilinear/tfact_src/tfactprofiler/train_perturbation.py")
a = ap.parse_args()

rng = np.random.default_rng(0)
NP, NG, K, L = 8, 30, 4, 3
rows = [()] + [(i,) for i in range(NP)] + [(0, 1), (1, 2), (2, 5), (3, 4), (5, 6), (6, 7), (0, 7),
                                           (2, 3), (4, 6), (1, 5)]
X = np.zeros((len(rows), NP))
for r, c in enumerate(rows):
    X[r, list(c)] = 1
N = len(rows)
Y = 2 + X @ rng.standard_normal((NP, NG)) + 0.3 * rng.standard_normal((N, NG))
n = rng.integers(20, 400, N).astype(float)
G = rng.standard_normal((NG, K))
H = rng.standard_normal((NP, L))
P = X @ H
LG, LP = 0.3, 0.02
results = []


def check(name, x, y, tol=1e-8):
    dev = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
    results.append((name, dev, tol))
    print(f"{'ok  ' if dev <= tol else 'FAIL'} {name}: max |diff| = {dev:.2e} (tol {tol:.0e})")


def skip(name, why):
    print(f"SKIP {name}: {why}")
    results.append((name + " [skipped]", 0.0, 0.0))


# 1 closed form = generic numerical optimisation of the stated objective
for pen, inter in (("gram", "joint"), ("frobenius", "joint"), ("gram", "rowmean")):
    b, W = BL.fit(Y, P, G, n, LG, LP, inter, pen)
    best = BL.objective(b, W, Y, P, G, n, LG, LP, inter, pen)

    def f(theta):
        if inter == "rowmean":  # the original fixes b at the row means
            return BL.objective(b, theta.reshape(K, L), Y, P, G, n, LG, LP, inter, pen)
        return BL.objective(theta[:NG], theta[NG:].reshape(K, L), Y, P, G, n, LG, LP, inter, pen)

    size = K * L + (0 if inter == "rowmean" else NG)
    found = min(so.minimize(f, rng.standard_normal(size), method="L-BFGS-B",
                            options=dict(maxiter=50000, maxfun=10 ** 7, ftol=1e-15, gtol=1e-10)).fun
                for _ in range(3))
    print(f"     {pen}/{inter}: closed form {best:.10f}, numerical optimisation {found:.10f}")
    check(f"{pen}/{inter}: closed form is not worse than numerical optimisation",
          max(best - found, 0), 0, 1e-9)
    check(f"{pen}/{inter}: numerical optimisation reaches the closed form", found - best, 0, 1e-6)

# 2 identity on both sides, no penalty = existing OLS
mu, coef = A.fit(X, Y, n)
b, W = BL.fit(Y, X, None, n)
check("G = I, H = I, no penalty vs existing OLS (coefficients)", W.T, coef)
check("G = I, H = I, no penalty vs existing OLS (intercept)", b, mu)

# 3 identity on both sides = existing ridge when the penalty is defined in the same way
mu, coef = A.fit(X, Y, n, lam=LP)
for pen, lg in (("gram", 0.0), ("frobenius", 0.0)):
    b, W = BL.fit(Y, X, None, n, lg, LP, "joint", pen)
    check(f"G = I, H = I, {pen} (lam_g = 0, lam_p = lam) vs existing ridge", W.T, coef)
    check(f"G = I, H = I, {pen}: intercept vs existing ridge", b, mu)
b, W = BL.fit(Y, X, None, n, LG, LP, "joint", "gram")
check("G = I, lam_g > 0: the gene-side ridge only rescales by 1 / (1 + lam_g)",
      W.T, coef / (1 + LG))
Q = np.linalg.qr(rng.standard_normal((NG, K)))[0]
check("orthonormal G, lam_g = 0: Gram penalty = Frobenius penalty",
      BL.fit(Y, P, Q, n, 0, LP, "joint", "gram")[1], BL.fit(Y, P, Q, n, 0, LP, "joint",
                                                           "frobenius")[1])

# 4 cell-count weights
k = rng.integers(1, 5, N)
rep = np.repeat(np.arange(N), k)
Xq = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0]], float)
for pen in ("gram", "frobenius"):
    p1 = BL.predict(*BL.fit(Y, P, G, k, LG, LP, "joint", pen), Xq @ H, G)
    p2 = BL.predict(*BL.fit(Y[rep], P[rep], G, None, LG, LP, "joint", pen), Xq @ H, G)
    check(f"{pen}: weights k vs rows replicated k times", p1, p2)
    p3 = BL.predict(*BL.fit(Y, P, G, 7 * n, LG, LP, "joint", pen), Xq @ H, G)
    check(f"{pen}: weights n vs 7 n (scale-free)",
          BL.predict(*BL.fit(Y, P, G, n, LG, LP, "joint", pen), Xq @ H, G), p3)

# 5 intercept
shift = rng.standard_normal(NG) * 50
for inter in ("joint", "rowmean"):
    b0, W0 = BL.fit(Y, P, G, n, LG, LP, inter)
    b1, W1 = BL.fit(Y + shift, P, G, n, LG, LP, inter)
    check(f"{inter}: Y + const leaves W unchanged", W1, W0)
    check(f"{inter}: Y + const shifts the intercept by const", b1 - b0, shift, 1e-7)
check("rowmean: intercept = unweighted mean over conditions",
      BL.fit(Y, P, G, n, LG, LP, "rowmean")[0], Y.mean(0))
b, W = BL.fit(Y, P, G, n, 1e12, 1e12)
check("joint, lam -> inf: prediction -> weighted mean of Y", BL.predict(b, W, Xq @ H, G),
      np.tile((n / n.sum()) @ Y, (3, 1)), 1e-6)
b, W = BL.fit(Y, P, G, n, LG, LP)
check("joint: weighted mean residual is zero (intercept is unpenalised)",
      (n / n.sum()) @ (Y - BL.predict(b, W, P, G)), 0)

# 6 additivity of the predictions, zero non-additive interaction
E1 = np.eye(NP)
for pen, inter in (("gram", "joint"), ("frobenius", "joint"), ("gram", "rowmean")):
    b, W = BL.fit(Y, P, G, n, LG, LP, inter, pen)
    pr = lambda x: BL.predict(b, W, np.atleast_2d(x) @ H, G)[0]  # noqa: E731
    worst = max(np.max(np.abs(pr(E1[i] + E1[j]) - pr(E1[i]) - pr(E1[j]) + pr(np.zeros(NP))))
                for i in range(NP) for j in range(i + 1, NP))
    check(f"{pen}/{inter}: interaction pred(ij) - pred(i) - pred(j) + pred(0) = 0", worst, 0, 1e-10)

# 7 fast path (perturbation ridge, then gene smoother) = generic fit
path = BL.PertPath(Y, P, n)
SG = G @ np.linalg.solve(G.T @ G + LG * np.eye(K), G.T)
fast = path.ybar + path.effects(Xq @ H, LP) @ SG
check("fast path vs generic fit", fast, BL.predict(*BL.fit(Y, P, G, n, LG, LP), Xq @ H, G))

# 8 wide perturbation features: compression to the row space is exact
Hw = rng.standard_normal((NP, 200))
Hc = BL.compress_rows(Hw)
for lp in (LP, 0.0):
    check(f"wide H (200 features) vs compressed H ({Hc.shape[1]}), lam_p = {lp}",
          BL.predict(*BL.fit(Y, X @ Hw, G, n, LG, lp), Xq @ Hw, G),
          BL.predict(*BL.fit(Y, X @ Hc, G, n, LG, lp), Xq @ Hc, G), 1e-7)
check("H of full rank, lam_p = 0: same predictions as H = I",
      BL.predict(*BL.fit(Y, X @ Hc, None, n), Xq @ Hc), BL.predict(*BL.fit(Y, X, None, n), Xq),
      1e-7)

# 9 a lossless change of the gene basis (row space of Y) does not change the predictions
_, _, vt = np.linalg.svd(Y, full_matrices=False)
B = vt.T
p_full = BL.predict(*BL.fit(Y, P, G, n, LG, LP), Xq @ H, G)
pz = BL.PertPath(Y @ B, P, n)
check("fit in the row-space basis vs fit on the genes",
      pz.ybar @ B.T + pz.effects(Xq @ H, LP) @ B.T @ SG, p_full, 1e-7)

# 10 official R implementation (genes x conditions orientation, row-mean intercept)
src = os.path.join(a.official, "benchmark/src/run_linear_pretrained_model.R")
if os.path.exists(src) and os.path.exists(a.rscript):
    code = re.search(r"solve_y_axb <- function.*?\n}\n", open(src).read(), re.S).group(0)
    with tempfile.TemporaryDirectory() as tmp:
        np.savetxt(f"{tmp}/Y.csv", Y.T, delimiter=",")
        np.savetxt(f"{tmp}/A.csv", G, delimiter=",")
        np.savetxt(f"{tmp}/B.csv", P.T, delimiter=",")
        open(f"{tmp}/run.R", "w").write(
            "suppressMessages(library(Matrix))\n" + code + f"""
rd <- function(f) as.matrix(read.csv(file.path("{tmp}", f), header = FALSE))
Y <- rd("Y.csv"); A <- rd("A.csv"); B <- rd("B.csv")
r <- solve_y_axb(Y, A, B, A_ridge = {LG}, B_ridge = {LP})
write.table(r$K, file.path("{tmp}", "K.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write.table(r$center, file.path("{tmp}", "c.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
r <- solve_y_axb(Y, A = NULL, B = B, B_ridge = {LP})
write.table(r$K, file.path("{tmp}", "K2.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
r <- solve_y_axb(Y, A = A, B = NULL, A_ridge = {LG})
write.table(r$K, file.path("{tmp}", "K3.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
""")
        out = subprocess.run([a.rscript, "--vanilla", f"{tmp}/run.R"], capture_output=True,
                             text=True)
        if out.returncode:
            skip("official R solve_y_axb", out.stderr.strip()[-300:])
        else:
            b, W = BL.fit(Y, P, G, None, LG, LP, "rowmean", "gram")
            check("official R solve_y_axb: K (both embeddings)",
                  np.loadtxt(f"{tmp}/K.csv", delimiter=","), W, 1e-8)
            check("official R solve_y_axb: center", np.loadtxt(f"{tmp}/c.csv", delimiter=","), b)
            check("official R solve_y_axb: K (perturbation embedding only, A = NULL)",
                  np.loadtxt(f"{tmp}/K2.csv", delimiter=","),
                  BL.fit(Y, P, None, None, 0.0, LP, "rowmean")[1], 1e-8)
            check("official R solve_y_axb: K (gene embedding only, B = NULL)",
                  np.loadtxt(f"{tmp}/K3.csv", delimiter=","),
                  BL.fit(Y, np.eye(N), G, None, LG, 0.0, "rowmean")[1], 1e-8)
else:
    skip("official R solve_y_axb", "repository or Rscript not found")

# 11 tfactprofiler.train_W / predict_withW (same model, G from PCA inside the function)
if os.path.exists(a.tfact):
    import pandas as pd

    spec = importlib.util.spec_from_file_location("tfact_train", a.tfact)
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)
    Wt, bt, Gt, _ = tf.train_W(pd.DataFrame(Y.T), pd.DataFrame(P), K=K, lambda_ridge=LP)
    b, W = BL.fit(Y, P, Gt, None, LP, LP, "rowmean", "gram")
    check("tfactprofiler.train_W: W (given its PCA gene embedding)", Wt, W, 1e-8)
    check("tfactprofiler.predict_withW vs predict", tf.predict_withW(Gt, Wt, Xq @ H, bt).T,
          BL.predict(b, W, Xq @ H, Gt), 1e-8)
else:
    skip("tfactprofiler.train_W", "source not found")

bad = [r for r in results if not r[1] <= r[2]]
print(f"\n{len(results) - len(bad)}/{len(results)} checks passed "
      f"({sum('[skipped]' in r[0] for r in results)} skipped)")
raise SystemExit(1 if bad else 0)
