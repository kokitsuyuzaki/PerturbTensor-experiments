"""Identifiability of the feature-restricted interaction model on the Norman training graphs.

Uses the training/test split only as a list of pairs (no expression of the held-out doubles;
single_svd uses training expression).  For every seed, feature basis H, dimension d and rank R:

    n_free        d R + R^2 - R   (coefficients B, free basis M of the gene space, minus the
                                  R scale gauges);  unrestricted model: P R + R^2 - R
    n_equations   (training pairs) x R latent coordinates
    jac_rank      rank of the Jacobian of (B, M) -> {M ((H_i B) * (H_j B))} over the training
                  pairs at a generic point
    determined    share of test pairs whose interaction is fixed to first order by the
                  training pairs (ptexp.featint.local_identifiability), by stratum

Local, generic-point statements only: they say nothing about distant alternative solutions,
about the fitted solution, or about whether H is the right space.
"""
import os

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import collections  # noqa: E402
import itertools  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import run_grn as RG  # noqa: E402

from ptexp import featint as FI  # noqa: E402
from ptexp.two_stage import graph_stats  # noqa: E402

RF = RG.RF
KINDS = ("unrestricted", "tfact", "shuffle1", "random1", "single_svd")
OUT = "results/grn"


def split(seed):
    D = RF.seed_data(seed)
    N = RF.N
    tp = [N.combo(c, RF.DATA["index"]) for c in D["train_d"]]
    deg = collections.Counter(v for p in tp for v in p)
    stratum = np.array(["isolated" if min(deg[a], deg[b]) == 0 else
                        "degree1" if min(deg[a], deg[b]) == 1 else "degree2+"
                        for a, b in D["pairs"]])
    return D, tp, deg, stratum


def job(args):
    seed, kind, d, R = args
    D, tp, deg, stratum = split(seed)
    P = D["P"]
    if kind == "unrestricted":
        H = np.eye(P)
    else:
        H = np.linalg.qr(RG.features(kind, d, D["X"], D["Z"], D["n"]))[0] if kind != "tfact" \
            else None
        if kind == "tfact":
            F = RG.features(kind, d, D["X"], D["Z"], D["n"])
            u, s, _ = np.linalg.svd(F, full_matrices=False)
            H = u * (s > s[0] * 1e-10)
            H[~np.any(F != 0, axis=1)] = 0.0
    out = FI.local_identifiability(H, tp, D["pairs"], R, np.random.default_rng(1000 * seed + R))
    det = out["share"] > 1 - 1e-6
    no_int = np.isnan(out["share"])  # pairs with a zero-feature gene: interaction fixed at 0
    row = dict(seed=seed, kind=kind, d=d if kind != "unrestricted" else P, rank=R,
               n_pair_factor_parameters=H.shape[1] * R, n_free=out["n_free"],
               n_equations=out["n_equations"], jac_rank=out["jac_rank"],
               deficiency=out["n_free"] - out["jac_rank"],
               n_test=len(det), determined_all=float(det.mean()),
               test_pairs_fixed_at_zero=int(no_int.sum()))
    for s in ("isolated", "degree1", "degree2+"):
        row[f"n_{s}"] = int((stratum == s).sum())
        row[f"determined_{s}"] = float(det[stratum == s].mean())
    return row


if __name__ == "__main__":
    RG.init()
    graphs = []
    zero = [g for g, z in zip(RF.DATA["genes"], ~np.any(RG.EXT["tfact"] != 0, axis=1)) if z]
    for seed in RG.SEEDS:
        D, tp, deg, stratum = split(seed)
        zi = {RF.DATA["index"][g] for g in zero}
        g = graph_stats(tp, D["P"])
        g.update(seed=seed, n_train_pairs=len(tp),
                 **{f"test_{s}": int((stratum == s).sum()) for s in
                    ("isolated", "degree1", "degree2+")},
                 zero_feature_genes="+".join(zero),
                 train_pairs_with_zero_feature_gene=sum(bool(set(p) & zi) for p in tp),
                 test_pairs_with_zero_feature_gene=sum(bool(set(p) & zi) for p in D["pairs"]))
        graphs.append(g)
    pd.DataFrame(graphs).to_csv(f"{OUT}/graph.csv", index=False)
    print(pd.DataFrame(graphs).T.to_string())
    jobs = [(s, k, d, R) for s, k, d, R in itertools.product(RG.SEEDS, KINDS, RG.DS, RG.RANKS)
            if k != "unrestricted" or d == RG.DS[0]]
    jobs.sort(key=lambda j: -j[3])
    with Pool(int(os.environ.get("IDENT_WORKERS", "2")), initializer=RG.init) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame(rows).sort_values(["kind", "d", "rank", "seed"])
    df.to_csv(f"{OUT}/identifiability.csv", index=False)
    cols = ["n_pair_factor_parameters", "n_free", "n_equations", "jac_rank", "deficiency",
            "determined_all", "determined_isolated", "determined_degree1", "determined_degree2+"]
    print(df.groupby(["kind", "d", "rank"])[cols].mean().round(3).to_string())
