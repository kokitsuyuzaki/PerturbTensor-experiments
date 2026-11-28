"""Stage A: shared vs independent gene factors on synthetic data (see PROTOCOL.md)."""
import argparse
import itertools
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from perturbtensor import combos_to_design

from ptexp import methods as M
from ptexp import synthetic as S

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
                n_train_pairs=len(d["train_pairs"]), n_test_pairs=len(test))
    rows = []
    mu, A = M.additive_fit(X, Y, n)
    pred = M.additive_predict(mu, A, Xte)
    rows.append(dict(base, method="additive", inter_err=1.0,
                     pred_mse=float(((pred - truth) ** 2).mean())))
    for kind in M.FACTOR_METHODS:
        t0 = time.time()
        model, best, _ = M.select_and_fit(kind, X, Y, n, GRID, seed)
        pred = model.predict(Xte)
        if kind == "lowrank_additive":
            err = 1.0
        else:
            err = float(((model.interaction_effect(test) - t2) ** 2).sum() / (t2 ** 2).sum())
        rows.append(dict(base, method=kind, inter_err=err,
                         pred_mse=float(((pred - truth) ** 2).mean()),
                         rank=best["rank"], l2=best["l2"], seconds=time.time() - t0))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic.csv")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    jobs = list(itertools.product(S.SCENARIOS, FRACS, NOISES, range(a.seeds)))
    if a.quick:
        jobs = [("aligned", 0.1, 0.3, 0), ("unrelated", 0.4, 1.0, 0)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = [r for rs in pool.imap_unordered(run, jobs) for r in rs]
    pd.DataFrame(rows).sort_values(["scenario", "frac", "noise", "seed", "method"]).to_csv(
        a.out, index=False)
    print(f"{len(jobs)} data sets, {time.time() - t0:.0f} s -> {a.out}")
