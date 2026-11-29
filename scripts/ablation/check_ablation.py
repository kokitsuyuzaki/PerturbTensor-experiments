"""Correctness checks of ptexp.additive on small synthetic data (run before the real data).

Every check prints the largest absolute deviation and fails above the tolerance.
"""
import numpy as np
import scipy.optimize as so
from sklearn.linear_model import LinearRegression, Ridge

from ptexp import additive as A

rng = np.random.default_rng(0)
P, G, R = 8, 30, 3
# design in the shape of the benchmark: control, singles, some doubles
rows = [()] + [(i,) for i in range(P)] + [(0, 1), (1, 2), (2, 5), (3, 4), (5, 6), (6, 7), (0, 7),
                                         (2, 3), (4, 6), (1, 5)]
X = np.zeros((len(rows), P))
for r, c in enumerate(rows):
    X[r, list(c)] = 1
C = len(rows)
Y = 2 + X @ (rng.standard_normal((P, R)) @ rng.standard_normal((R, G))) \
    + 0.3 * rng.standard_normal((C, G))
n = rng.integers(20, 400, C).astype(float)
w = n / n.sum()
LAM = 0.02
results = []


def check(name, a, b, tol=1e-8):
    dev = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    results.append((name, dev, tol))
    print(f"{'ok  ' if dev <= tol else 'FAIL'} {name}: max |diff| = {dev:.2e} (tol {tol:.0e})")


Xq = rng.integers(0, 2, (12, P)).astype(float)

# 1 OLS = standard weighted least squares
mu, B = A.fit(X, Y, n)
ref = LinearRegression().fit(X, Y, sample_weight=n)
check("OLS vs sklearn LinearRegression (coef)", B, ref.coef_.T)
check("OLS vs sklearn LinearRegression (intercept)", mu, ref.intercept_)
D = np.hstack([np.ones((C, 1)), X]) * np.sqrt(w)[:, None]
ls = np.linalg.lstsq(D, Y * np.sqrt(w)[:, None], rcond=None)[0]
check("OLS vs numpy lstsq on sqrt(w)-scaled data", np.vstack([mu, B]), ls)

# 2 ridge = sklearn Ridge (sklearn minimises sum_c s_c ||.||^2 + alpha ||A||^2 with s = w)
mu_r, B_r = A.fit(X, Y, n, lam=LAM)
ref = Ridge(alpha=LAM, solver="cholesky").fit(X, Y, sample_weight=w)
check("Ridge vs sklearn Ridge (coef)", B_r, ref.coef_.T)
check("Ridge vs sklearn Ridge (intercept)", mu_r, ref.intercept_)

# 3 / 4 maximal rank
check("RRR at maximal rank vs OLS", A.fit(X, Y, n, rank=P)[1], B)
check("Reduced rank ridge at maximal rank vs Ridge", A.fit(X, Y, n, lam=LAM, rank=P)[1], B_r)

# 5 cell-count weights = replicating the rows (integer weights)
k = rng.integers(1, 5, C)
rep = np.repeat(np.arange(C), k)
for lam, rank, name in ((0, None, "OLS"), (LAM, None, "Ridge"), (0, R, "RRR"),
                        (LAM, R, "Reduced rank ridge")):
    a = A.predict(*A.fit(X, Y, k, lam, rank), Xq)
    b = A.predict(*A.fit(X[rep], Y[rep], np.ones(rep.size), lam, rank), Xq)
    check(f"{name}: weights k vs rows replicated k times", a, b)
    check(f"{name}: weights n vs 7 n (scale-free)", A.predict(*A.fit(X, Y, n, lam, rank), Xq),
          A.predict(*A.fit(X, Y, 7 * n, lam, rank), Xq))

# 6 the intercept is not penalised: adding a constant to Y moves only the intercept
shift = rng.standard_normal(G) * 50
for lam, rank, name in ((LAM, None, "Ridge"), (LAM, R, "Reduced rank ridge"), (0, R, "RRR")):
    m0, b0 = A.fit(X, Y, n, lam, rank)
    m1, b1 = A.fit(X, Y + shift, n, lam, rank)
    check(f"{name}: Y + const leaves coefficients unchanged", b1, b0)
    check(f"{name}: Y + const shifts the intercept by const", m1 - m0, shift, 1e-7)
m_big = A.fit(X, Y, n, lam=1e12)
check("Ridge, lam -> inf: coefficients -> 0", m_big[1], 0, 1e-6)
check("Ridge, lam -> inf: intercept -> weighted mean of Y", m_big[0], w @ Y, 1e-6)

# 7 the rank-constrained solutions are optimal: no better point is found by a generic optimiser
for lam, name in ((0.0, "RRR"), (LAM, "Reduced rank ridge")):
    mu_k, B_k = A.fit(X, Y, n, lam, R)
    check(f"{name}: rank of the solution", np.linalg.matrix_rank(B_k), R, 0)
    best = A.objective(mu_k, B_k, X, Y, n, lam)

    def f(theta):
        m = theta[:G]
        V = theta[G:G + P * R].reshape(P, R)
        U = theta[G + P * R:].reshape(R, G)
        return A.objective(m, V @ U, X, Y, n, lam)

    found = min(so.minimize(f, rng.standard_normal(G + P * R + R * G), method="L-BFGS-B",
                            options=dict(maxiter=20000, maxfun=10 ** 7, ftol=1e-15, gtol=1e-10)).fun
                for _ in range(5))
    print(f"     {name}: closed form {best:.10f}, best of 5 numerical optimisations {found:.10f}")
    check(f"{name}: closed form is not worse than numerical optimisation", max(best - found, 0), 0,
          1e-9)
    check(f"{name}: numerical optimisation reaches the closed form", found - best, 0, 1e-5)

# 8 singles only: OLS is "single mean minus control mean" whatever the weights
single = [r for r, c in enumerate(rows) if len(c) <= 1]
mu_s, B_s = A.fit(X[single], Y[single], n[single])
check("OLS on control + singles: intercept = control", mu_s, Y[0])
check("OLS on control + singles: effect = single - control", B_s, Y[1:P + 1] - Y[0])

# 9 a lossless change of the gene basis does not change the predictions
_, _, vt = np.linalg.svd(Y, full_matrices=False)
for lam, rank, name in ((0, None, "OLS"), (LAM, None, "Ridge"), (0, R, "RRR"),
                        (LAM, R, "Reduced rank ridge")):
    a = A.predict(*A.fit(X, Y, n, lam, rank), Xq)
    b = A.predict(*A.fit(X, Y @ vt.T, n, lam, rank), Xq) @ vt
    check(f"{name}: fit in the row-space basis vs fit on the genes", a, b, 1e-7)

bad = [r for r in results if not r[1] <= r[2]]
print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
raise SystemExit(1 if bad else 0)
