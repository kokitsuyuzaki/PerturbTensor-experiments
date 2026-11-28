"""Phase 2: held-out pairs on synthetic data (Gate 2 cells and descriptive scenarios)."""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse  # noqa: E402
import itertools  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from perturbtensor import combos_to_design  # noqa: E402

from ptexp import methods as M  # noqa: E402
from ptexp import synthetic as S  # noqa: E402

G, P, R = 500, 20, 5
FRACS = (0.05, 0.10, 0.20, 0.40, 0.80)
NOISES = (0.3, 1.0)
GRID = M.make_grid((5, 10), (1e-3, 1e-2, 1e-1))


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    scenario, frac, noise, seed = job
    d = S.make_dataset(G, P, R, scenario, frac, noise, seed)
    X, Y, n, f = d["X"], d["Y"], d["n"], d["factors"]
    test = d["test_pairs"]
    Xte = combos_to_design(test, P)
    t2 = S.interaction(f, test)
    truth = S.condition_means(f, test)
    base = dict(scenario=scenario, frac=frac, noise=noise, seed=seed,
                n_train_pairs=len(d["train_pairs"]), n_test_pairs=len(test),
                t2_ms=float((t2 ** 2).mean()))
    mu, A = M.additive_fit(X, Y, n)
    add = M.additive_predict(mu, A, Xte)
    rows = [dict(base, method="additive", pred_mse=float(((add - truth) ** 2).mean()),
                 inter_mse=float((t2 ** 2).mean()))]
    rs = M.RowSpace(Y)
    Z = rs.compress(Y)
    for kind in M.FACTOR_METHODS:
        t0 = time.time()
        model, best, _ = M.select_and_fit(kind, X, Z, n, GRID, seed, n_folds=2)
        pred = rs.expand(model.predict(Xte))
        if kind == "lowrank_additive":
            inter = np.zeros_like(t2)
        else:
            inter = rs.expand(model.interaction_effect(test))
        rows.append(dict(base, method=kind, pred_mse=float(((pred - truth) ** 2).mean()),
                         inter_mse=float(((inter - t2) ** 2).mean()),
                         rank=best["rank"], l2=best["l2"], seconds=time.time() - t0))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic/heldout_pairs.csv")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    # Gate 2 cells: aligned scenario, 10 seeds. Other scenarios: 3 seeds (descriptive).
    # (rank, l2) are chosen by 2-fold cross-validation over the training pairs.
    jobs = list(itertools.product(["aligned"], FRACS, NOISES, range(10)))
    jobs += list(itertools.product([s for s in S.SCENARIOS if s != "aligned"], FRACS, NOISES,
                                   range(3)))
    if a.quick:
        jobs = [("aligned", 0.1, 0.3, 0), ("fullrank", 0.4, 1.0, 0), ("none", 0.2, 0.3, 0)]
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for k, rs in enumerate(pool.imap_unordered(run, jobs)):
            rows += rs
            if k % 10 == 0:  # keep partial results on disk
                pd.DataFrame(rows).to_csv(a.out + ".partial", index=False)
    pd.DataFrame(rows).sort_values(["scenario", "frac", "noise", "seed", "method"]).to_csv(
        a.out, index=False)
    os.remove(a.out + ".partial")
    print(f"{len(jobs)} data sets, {time.time() - t0:.0f} s -> {a.out}")
