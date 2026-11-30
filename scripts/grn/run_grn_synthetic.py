"""Synthetic check of the feature-restricted interaction model (W = H B) before the real data.

Generative model: the PoC model (ptexp.synthetic, scenario "aligned": shared gene factors)
with the pairwise perturbation factors W placed relative to the feature basis H:

    A  in_span   W = H B0                       (W lies in span(H))
    B  partial   W = sqrt(.5) W_in + sqrt(.5) W_out   (half of the energy outside span(H))
    C  unrelated W Gaussian, independent of H   (a share d/P of its energy is in span(H))
    D  none      W = 0                          (no interaction)

In every scenario the entries of W have mean square interaction_scale^2.  A set of
"isolated" perturbations occurs in no training pair; a fraction of the pairs among the other
perturbations is observed.  All singles and the control are observed.

Fixed settings (no selection): rank = true R, L2 = 1e-3, two-stage + refine (100 stage-2
starts); for the feature model also joint and two-stage alone.

Criterion fixed before running (docs/grn_PoC_criteria.md): scenario A, noise 0.05, all pairs among
the non-isolated perturbations observed, 25% isolated -> median relative squared error of the
interaction on pairs that contain an isolated perturbation < 0.05 (zero prediction = 1).
"""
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
from perturbtensor.features import feature_basis  # noqa: E402
from perturbtensor.simulate import all_combos  # noqa: E402

from ptexp import featint as FI  # noqa: E402
from ptexp import methods as M  # noqa: E402
from ptexp import synthetic as S  # noqa: E402

G, P, R, D, Q = 200, 20, 3, 5, 30
SCALE = 0.5
L2 = 1e-3
SCENARIOS = ("in_span", "partial", "unrelated", "none")
FRACS = (0.2, 0.5, 1.0)       # share of the pairs among non-isolated perturbations observed
ISOLATED = (0.0, 0.25, 0.5)   # share of perturbations that occur in no training pair
NOISES = (0.05, 0.3, 1.0)
SEEDS = range(5)


def make(scenario, frac, iso, noise, seed):
    rng = np.random.default_rng(seed)
    f = S.make_factors(G, P, R, "aligned", SCALE, rng)
    F = rng.standard_normal((P, Q))  # features; H = leading D left singular vectors
    H = feature_basis(F, P, rank=D).basis
    w_in = np.sqrt(P / D) * H @ rng.standard_normal((D, R))
    out = rng.standard_normal((P, R))
    w_out = np.sqrt(P / (P - D)) * (out - H @ (H.T @ out))
    f["W"] = SCALE * {"in_span": w_in, "partial": np.sqrt(0.5) * (w_in + w_out),
                      "unrelated": rng.standard_normal((P, R)),
                      "none": np.zeros((P, R))}[scenario]
    isolated = set(rng.permutation(P)[: int(round(iso * P))].tolist())
    pairs = all_combos(P, 2)
    inner = [c for c in pairs if not (set(c) & isolated)]
    perm = rng.permutation(len(inner))
    train = [inner[k] for k in perm[: max(3, int(round(frac * len(inner))))]]
    seen = set(train)
    test = [c for c in pairs if c not in seen]
    combos = [()] + all_combos(P, 1) + train
    Y = S.condition_means(f, combos) + noise * rng.standard_normal((len(combos), G))
    return dict(X=combos_to_design(combos, P), Y=Y, n=np.ones(len(combos)), f=f, F=F, H=H,
                train=train, test=test, isolated=isolated, rng=rng)


def rel(est, ref):
    return float(((est - ref) ** 2).sum() / (ref ** 2).sum()) if (ref ** 2).sum() > 0 else np.nan


def run(job):
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    scenario, frac, iso, noise, seed = job
    d = make(scenario, frac, iso, noise, seed)
    X, Y, n, f = d["X"], d["Y"], d["n"], d["f"]
    rs = M.RowSpace(Y)
    Z = rs.compress(Y)
    test = d["test"]
    with_iso = np.array([bool(set(c) & d["isolated"]) for c in test])
    truth = S.interaction(f, test)
    feats = {"none": None, "features": FI.leading(d["F"], D),
             "shuffled": FI.leading(d["F"], D)[d["rng"].permutation(P)],
             "random": np.linalg.qr(d["rng"].standard_normal((P, D)))[0]}
    ident = FI.local_identifiability(d["H"], d["train"], test, R, np.random.default_rng(seed))
    base = dict(scenario=scenario, frac=frac, isolated=iso, noise=noise, seed=seed,
                n_train_pairs=len(d["train"]), n_test_pairs=len(test),
                n_test_isolated=int(with_iso.sum()), truth_ms=float((truth ** 2).mean()),
                jac_rank=ident["jac_rank"], n_free=ident["n_free"],
                locally_determined=float(np.nanmean(ident["share"] > 1 - 1e-6)))
    rows = []
    for name, F in feats.items():
        t0 = time.time()
        fits = FI.fit("two_stage", X, Z, n, R, L2, seed, F)
        if name == "features":
            fits.update(FI.fit("shared", X, Z, n, R, L2, seed, F))
        for variant, m in fits.items():
            if name != "features" and variant != "pt_two_stage_refine":
                continue
            est = rs.expand(m.interaction_effect(test))
            err = ((est - truth) ** 2).mean(axis=1)
            rows.append(dict(
                base, method=name, variant=variant, seconds=time.time() - t0,
                rel_all=rel(est, truth),
                rel_isolated=rel(est[with_iso], truth[with_iso]) if with_iso.any() else np.nan,
                rel_seen=rel(est[~with_iso], truth[~with_iso]) if (~with_iso).any() else np.nan,
                mse_all=float(err.mean()),
                mse_isolated=float(err[with_iso].mean()) if with_iso.any() else np.nan,
                mse_seen=float(err[~with_iso].mean()) if (~with_iso).any() else np.nan,
                pred_ms_isolated=(float((est[with_iso] ** 2).mean()) if with_iso.any()
                                  else np.nan)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/grn/synthetic.csv")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    jobs = list(itertools.product(SCENARIOS, FRACS, ISOLATED, NOISES, SEEDS))
    # with every pair observed and no isolated perturbation nothing is held out
    jobs = [j for j in jobs if not (j[1] == 1.0 and j[2] == 0.0)]
    if a.quick:
        jobs = [("in_span", 1.0, 0.25, 0.05, 0), ("unrelated", 0.5, 0.25, 0.3, 0)]
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run, jobs):
            rows += r
    df = pd.DataFrame(rows).sort_values(["scenario", "frac", "isolated", "noise", "seed",
                                         "method", "variant"])
    if a.quick:
        print(df.drop(columns=["truth_ms", "seconds"]).round(4).to_string(index=False))
    else:
        df.to_csv(a.out, index=False)
    print(f"{len(jobs)} data sets, {time.time() - t0:.0f} s")
