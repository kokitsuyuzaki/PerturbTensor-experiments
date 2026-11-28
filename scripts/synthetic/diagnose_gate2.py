"""Cause analysis for the Gate 2 result: is the shared model limited by optimisation
(local minima), by identifiability, or by the data?

For the `aligned` scenario (truth = shared model) we compare, on held-out pairs,
  * shared, 5 restarts (as in the benchmark; rank 5, l2 1e-3)
  * shared, started from the true factors ("oracle start": the best the optimiser could find)
  * independent gene factors, 5 restarts
  * oracle-U least squares: U fixed at the truth, i.e. the information-theoretic benefit of
    knowing the gene programs (only W2 is estimated)
"""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from perturbtensor import PerturbTensor  # noqa: E402
from perturbtensor.design import padded_indices  # noqa: E402
from perturbtensor.factors import FactorModule  # noqa: E402
from perturbtensor.losses import get_loss  # noqa: E402
from perturbtensor.model import _TrainingData  # noqa: E402

from ptexp import synthetic as S  # noqa: E402

G, P, R, L2 = 500, 20, 5, 1e-3


def rel(est, t2):
    return float(((est - t2) ** 2).sum() / (t2 ** 2).sum())


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    frac, noise, seed = job
    d = S.make_dataset(G, P, R, "aligned", frac, noise, seed)
    X, Y, n, f, test = d["X"], d["Y"], d["n"], d["factors"], d["test_pairs"]
    t2 = S.interaction(f, test)
    out = dict(frac=frac, noise=noise, seed=seed, n_train_pairs=len(d["train_pairs"]),
               pairs_per_perturbation=2 * len(d["train_pairs"]) / P)
    kw = dict(rank=R, l2=L2, random_state=seed, tol=1e-5, patience=3, dtype="float64")
    for name, shared in (("shared", True), ("independent", False)):
        m = PerturbTensor(shared_gene_factors=shared, **kw).fit(X, Y, sample_weight=n)
        out[name] = rel(m.interaction_effect(test), t2)
        out[name + "_objective"] = m.objective_
    # shared model started at the true factors
    est = PerturbTensor(**kw)
    mod = FactorModule(G, P, {1: R, 2: R}, dtype=torch.float64)
    with torch.no_grad():
        mod.intercept.copy_(torch.as_tensor(f["mu"]))
        mod.gene_factor(1).copy_(torch.as_tensor(f["U"]))
        mod.pert_factor(1).copy_(torch.as_tensor(f["V"]))
        mod.pert_factor(2).copy_(torch.as_tensor(f["W"]))
        mod.order_weight(2).copy_(torch.as_tensor(f["lam"]))
    data = _TrainingData(csr=X, Y=Y, weights=n, idx=torch.from_numpy(padded_indices(X)),
                         y=torch.as_tensor(Y), w=torch.as_tensor(n))
    final, *_ = est._optimize(mod, data, get_loss("gaussian"), L2, {1: L2, 2: L2}, "lbfgs",
                              None, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        u = (mod.gene_factor(2) * mod.order_weight(2)).numpy()
        w = mod.pert_factor(2).numpy()
    i, j = np.asarray(test).T
    out["shared_oracle_start"] = rel((w[i] * w[j]) @ u.T, t2)
    out["shared_oracle_start_objective"] = final
    return out


if __name__ == "__main__":
    jobs = [(fr, nz, s) for fr in (0.05, 0.10, 0.20, 0.40) for nz in (0.3, 1.0) for s in range(10)]
    with Pool(28) as pool:
        d = pd.DataFrame(pool.map(run, jobs))
    d.to_csv("results/synthetic/gate2_diagnosis.csv", index=False)
    d["stuck"] = d["shared_objective"] > d["shared_oracle_start_objective"] * 1.001
    print(d.groupby(["frac", "noise"]).agg(
        pairs_per_pert=("pairs_per_perturbation", "first"),
        shared=("shared", "median"), shared_oracle_start=("shared_oracle_start", "median"),
        independent=("independent", "median"), stuck_in_worse_minimum=("stuck", "mean"),
    ).round(3).to_string())
