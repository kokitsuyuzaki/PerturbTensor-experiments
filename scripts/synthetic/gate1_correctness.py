"""Gate 1: recovery of interaction coefficients on low-noise synthetic data.

The agreement with the naive reference (predictions and gradients) is checked by the
package test-suite (tests/test_reference_equivalence.py); this script records the result of
that suite and runs the recovery check: true model, all pairs observed, noise SD 0.01.
"""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import subprocess  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from perturbtensor import PerturbTensor, pseudobulk, simulate_data  # noqa: E402
from perturbtensor.simulate import all_combos  # noqa: E402

warnings.simplefilter("ignore")
PKG = os.path.expanduser("~/dev/PerturbTensor")
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_reference_equivalence.py"],
                   cwd=PKG, capture_output=True, text=True)
print("reference equivalence tests:", r.stdout.strip().splitlines()[-1])
rows = []
for G, P, R in [(20, 6, 2), (200, 12, 4)]:
    for seed in range(10):
        d = simulate_data(n_genes=G, n_perturbations=P, rank=R, noise=0.01, seed=seed,
                          signed_weights=True)
        X, Y, n = pseudobulk(d.X, d.Y)
        m = PerturbTensor(rank=R, l2=1e-4, random_state=seed).fit(X, Y, sample_weight=n)
        pairs = all_combos(P, 2)
        f = d.factors
        i, j = np.asarray(pairs).T
        truth = (f["perturbation"][2][i] * f["perturbation"][2][j] * f["weight"][2]) @ f["gene"][2].T
        est = m.interaction_effect(pairs)
        rows.append(dict(G=G, P=P, R=R, seed=seed,
                         pearson=np.corrcoef(est.ravel(), truth.ravel())[0, 1],
                         rel_err=np.linalg.norm(est - truth) / np.linalg.norm(truth)))
d = pd.DataFrame(rows)
d.to_csv("results/synthetic/gate1_recovery.csv", index=False)
print(d.groupby(["G", "P", "R"]).agg(min_pearson=("pearson", "min"),
                                     max_rel_err=("rel_err", "max")).to_string())
ok = r.returncode == 0 and (d.pearson >= 0.95).all()
print("Gate 1:", "PASS" if ok else "FAIL")
