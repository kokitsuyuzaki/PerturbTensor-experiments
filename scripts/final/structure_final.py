"""Is there a low-rank gene space shared by main effects and interactions in Norman?

Uses training conditions only (control, singles, the 63 training doubles of each split).
See docs/final_go_no_go.md, section 8.

Noise handling: the cells of every condition are split at random into three parts.  Gene
subspaces are estimated from part 1; the energy they capture is measured by the cross
product of parts 2 and 3, whose measurement noise is independent of each other and of part 1,
so noise does not contribute in expectation:

    captured(S) = <P_S D2, P_S D3> / <D2, D3>

A, D: main effects (genes x 101) and interaction residuals (genes x 63),
D[:, ij] = Y[ij] - Y[i] - Y[j] + Y[0].
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "real_data"))
import run_norman_setting_a as N  # noqa: E402

RANKS = (1, 2, 5, 10, 20, 40, 80)
THIRDS = "data/norman_scfoundation_thirds.npz"
OUT = "results/final"


def make_thirds():
    import anndata as ad
    import scipy.sparse as sp

    warnings.simplefilter("ignore")
    adata = ad.read_h5ad(glob.glob("data/norman_scfoundation/**/*.h5ad", recursive=True)[0])
    X = sp.csr_matrix(adata.X)
    labels = adata.obs["condition"].astype(str).to_numpy()
    conds, inv = np.unique(labels, return_inverse=True)
    rng = np.random.default_rng(0)
    part = np.empty(len(labels), dtype=int)
    for c in range(len(conds)):  # balanced random thirds within each condition
        rows = rng.permutation(np.flatnonzero(inv == c))
        part[rows] = np.arange(rows.size) % 3
    Ys = []
    for k in range(3):
        rows = np.flatnonzero(part == k)
        agg = sp.csr_matrix((np.ones(rows.size), (inv[rows], rows)),
                            shape=(len(conds), X.shape[0]))
        n = np.asarray(agg.sum(axis=1)).ravel()
        Ys.append((np.asarray((agg @ X).todense()) / n[:, None]).astype(np.float32))
    np.savez_compressed(THIRDS, Y=np.stack(Ys), conditions=conds.astype(str))


def top_left(Mx, r):
    u, _, _ = np.linalg.svd(Mx, full_matrices=False)
    return u[:, :r]


def captured(S, D2, D3):
    """Noise-free share of the interaction energy inside span(S), all pairs pooled."""
    return float(((S.T @ D2) * (S.T @ D3)).sum() / (D2 * D3).sum())


def overlap(S1, S2):
    """Mean squared cosine of the principal angles (1 = same space, r/G = random)."""
    return float((np.linalg.svd(S1.T @ S2, compute_uv=False) ** 2).mean())


def analyse(seed, D, Y3, genes_idx, label, rng):
    row, index = D["row"], D["index"]
    test = {N.label_of(p, row) for p in D["heldout"][str(seed)]}
    pairs = [c for c in D["doubles"] if c not in test]
    s_rows = [row[D["single"][g]] for g in D["genes"]]
    ij = [tuple(index[g] for g in c.split("+")) for c in pairs]

    def effects(Y):
        Y = Y[:, genes_idx].astype(np.float64)
        ctrl = Y[row["ctrl"]]
        A = (Y[s_rows] - ctrl).T
        Dm = np.stack([Y[row[c]] - Y[s_rows[i]] - Y[s_rows[j]] + ctrl
                       for c, (i, j) in zip(pairs, ij)], axis=1)
        return A, Dm

    A, Dm = effects(D["Y"])
    (A1, D1), (A2, D2), (A3, D3) = (effects(Y3[k]) for k in range(3))
    G = len(genes_idx)
    spectra = pd.DataFrame(dict(
        seed=seed, genes=label, k=np.arange(1, 64),
        sv_main=np.linalg.svd(A, compute_uv=False)[:63],
        sv_main_noise=np.linalg.svd((A2 - A3) / np.sqrt(6), compute_uv=False)[:63],
        sv_inter=np.linalg.svd(Dm, compute_uv=False)[:63],
        sv_inter_noise=np.linalg.svd((D2 - D3) / np.sqrt(6), compute_uv=False)[:63]))
    base = dict(seed=seed, genes=label, n_genes=G, n_pairs=len(pairs),
                inter_energy=float((Dm ** 2).sum()),
                inter_signal_share=float((D2 * D3).sum() / (Dm ** 2).sum()),
                main_energy=float((A ** 2).sum()),
                main_signal_share=float((A2 * A3).sum() / (A ** 2).sum()))
    rows = []
    u_main, u_int = top_left(A1, max(RANKS)), top_left(D1, min(max(RANKS), D1.shape[1]))
    u_int2, u_int3 = top_left(D2, 63), top_left(D3, 63)
    u_main2, u_main3 = top_left(A2, max(RANKS)), top_left(A3, max(RANKS))
    for r in RANKS:
        ri = min(r, 62)
        out = dict(base, rank=r)
        out["main_space"] = captured(u_main[:, :r], D2, D3)
        out["random_space"] = float(np.mean([
            captured(np.linalg.qr(rng.standard_normal((G, r)))[0], D2, D3) for _ in range(20)]))
        # main effects without the two genes of the pair, and the pair's own two main effects
        num_lo = num_own = num_int = 0.0
        for q, (i, j) in enumerate(ij):
            keep = np.setdiff1d(np.arange(A1.shape[1]), [i, j])
            S = top_left(A1[:, keep], r)
            num_lo += float((S.T @ D2[:, q]) @ (S.T @ D3[:, q]))
            S = np.linalg.qr(A1[:, [i, j]])[0]
            num_own += float((S.T @ D2[:, q]) @ (S.T @ D3[:, q]))
            S = top_left(np.delete(D1, q, axis=1), ri)
            num_int += float((S.T @ D2[:, q]) @ (S.T @ D3[:, q]))
        den = float((D2 * D3).sum())
        out["main_space_without_own_genes"] = num_lo / den
        out["own_two_main_effects"] = num_own / den  # does not depend on r
        out["interaction_space_other_pairs"] = num_int / den
        # the reverse direction: main-effect energy inside the interaction space
        out["main_in_interaction_space"] = float(
            ((u_int[:, :ri].T @ A2) * (u_int[:, :ri].T @ A3)).sum() / (A2 * A3).sum())
        # overlap of the subspaces themselves
        out["overlap_main_inter"] = overlap(u_main[:, :r], u_int2[:, :ri])
        out["overlap_inter_inter"] = overlap(u_int2[:, :ri], u_int3[:, :ri])  # reproducibility
        out["overlap_main_main"] = overlap(u_main2[:, :r], u_main3[:, :r])
        out["overlap_random"] = r / G
        ang = np.degrees(np.arccos(np.clip(
            np.linalg.svd(u_main[:, :r].T @ u_int2[:, :ri], compute_uv=False), -1, 1)))
        out["angle_min_deg"], out["angle_median_deg"], out["angle_max_deg"] = (
            float(ang.min()), float(np.median(ang)), float(ang.max()))
        rows.append(out)
    return pd.DataFrame(rows), spectra


if __name__ == "__main__":
    if not os.path.exists(THIRDS):
        make_thirds()
    D = N.load()
    z = np.load(THIRDS)
    assert [str(c) for c in z["conditions"]] == list(D["row"])
    Y3 = z["Y"]
    rng = np.random.default_rng(0)
    tabs, specs = [], []
    for label, idx in (("top1000", np.sort(D["top"])), ("all", np.arange(D["Y"].shape[1]))):
        for seed in range(1, 6):
            t, s = analyse(seed, D, Y3, idx, label, rng)
            tabs.append(t)
            specs.append(s)
            print(label, seed, "done", flush=True)
    tab, spec = pd.concat(tabs), pd.concat(specs)
    os.makedirs(OUT, exist_ok=True)
    tab.to_csv(f"{OUT}/structure.csv", index=False)
    spec.to_csv(f"{OUT}/structure_spectra.csv", index=False)
    pd.set_option("display.width", 250)
    cols = [c for c in tab.columns if c not in ("seed", "genes", "rank")]
    print(tab.groupby(["genes", "rank"])[cols].mean().round(3).T.to_string())
