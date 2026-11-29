"""Final PoC on Norman: scores, gates (docs/final_go_no_go.md) and figures."""
import collections
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "real_data"))
import run_norman_setting_a as N  # noqa: E402

from ptexp.two_stage import graph_stats  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
OUT, PRED, FIG = "results/final", "data/final/pred", "figures"
RERUN = ["no_change", "additive", "quadratic_ridge", "factorize_recover", "lowrank_additive",
         "independent", "fm", "pt_joint", "pt_two_stage", "pt_two_stage_refine", "pt_cv"]
NAMES = {
    "no_change": "Control mean", "additive": "Additive (observed singles)",
    "quadratic_ridge": "Quadratic ridge (MIMOSCA-like)",
    "factorize_recover": "Factorize-recover (FR-Perturb-like)",
    "lowrank_additive": "Low-rank additive", "independent": "Non-shared factors",
    "fm": "Factorization machine", "pt_joint": "PerturbTensor, joint",
    "pt_two_stage": "PerturbTensor, two-stage",
    "pt_two_stage_refine": "PerturbTensor, two-stage + refine",
    "pt_cv": "PerturbTensor, CV choice (formal)",
    "pub:gears": "GEARS*", "pub:scgpt": "scGPT*", "pub:scfoundation": "scFoundation*",
    "pub:cpa": "CPA*", "pub:geneformer": "Geneformer*", "pub:scbert": "scBERT*", "pub:uce": "UCE*"}
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130,
                     "savefig.bbox": "tight"})


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def generic_identifiability(train_pairs, test_pairs, P, R, rng):
    """Share of each test pair's interaction that the training pairs determine, at a generic
    point of the rank-R model with a free basis: map (W, M) -> M (w_i * w_j), M = I.
    1 = determined (its Jacobian lies in the row space of the training Jacobian)."""
    W = rng.standard_normal((P, R))

    def jac(pairs):
        J = np.zeros((len(pairs) * R, P * R + R * R))
        for c, (i, j) in enumerate(pairs):
            for r in range(R):
                J[c * R + r, i * R + r] = W[j, r]
                J[c * R + r, j * R + r] = W[i, r]
                J[c * R + np.arange(R), P * R + np.arange(R) * R + r] = W[i, r] * W[j, r]
        return J

    Jt = jac(train_pairs)
    _, s, vt = np.linalg.svd(Jt, full_matrices=False)
    V = vt[s > s[0] * 1e-9]
    Jq = jac(test_pairs)
    res = Jq - (Jq @ V.T) @ V
    num = (res.reshape(len(test_pairs), -1) ** 2).sum(1)
    den = (Jq.reshape(len(test_pairs), -1) ** 2).sum(1)
    return 1 - num / den


# ----------------------------------------------------------------------------- per-pair table
D = N.load()
top, ctrl, row, Y = D["top"], D["ctrl"][D["top"]], D["row"], D["Y"]
P = len(D["genes"])
fits = pd.read_csv(f"{OUT}/fits.csv")
rng = np.random.default_rng(0)
rows, graphs, keep = [], [], {}
for seed in range(1, 6):
    test = [N.label_of(p, row) for p in D["heldout"][str(seed)]]
    train = [c for c in D["doubles"] if c not in set(test)]
    tp = [N.combo(c, D["index"]) for c in train]
    qp = [N.combo(c, D["index"]) for c in test]
    deg = collections.Counter(v for p in tp for v in p)
    te = [row[c] for c in test]
    si = [row[D["single"][c.split("+")[0]]] for c in test]
    sj = [row[D["single"][c.split("+")[1]]] for c in test]
    obs = Y[te][:, top]
    add = (Y[si] + Y[sj])[:, top] - ctrl
    d_obs = obs - add

    def half(Yh):
        return (Yh[te] - Yh[si] - Yh[sj])[:, top] + Yh[row["ctrl"]][top]

    d_noise = ((half(D["Ya"]) - half(D["Yb"])) ** 2).mean(1) / 4
    y_noise = ((D["Ya"][te] - D["Yb"][te])[:, top] ** 2).mean(1) / 4
    sse_all_add = ((Y[si] + Y[sj] - D["ctrl"] - Y[te]) ** 2).sum(1)
    g = graph_stats(tp, P)
    g.update(seed=seed, n_vertices=P, n_edges=len(tp),
             test_pairs_with_isolated_gene=sum(min(deg[a], deg[b]) == 0 for a, b in qp),
             test_pairs_min_degree_le1=sum(min(deg[a], deg[b]) <= 1 for a, b in qp))
    ranks = sorted({eval(p)[0] for p in fits[(fits.seed == seed) & (fits.method == "pt_cv")].params}
                   | {2, 5})
    ident = {R: generic_identifiability(tp, qp, P, R, rng) for R in ranks}
    r_cv = eval(fits[(fits.seed == seed) & (fits.method == "pt_cv")].params.iloc[0])[0]
    for R in ranks:
        g[f"test_pairs_determined_rank{R}"] = int((ident[R] > 1 - 1e-6).sum())
    graphs.append(g)
    for m in RERUN:
        if m == "no_change":
            pred, delta = np.tile(ctrl, (len(te), 1)), np.zeros_like(obs)
            sse_all = ((D["ctrl"] - Y[te]) ** 2).sum(1)
        elif m == "additive":
            pred, delta, sse_all = add, np.zeros_like(obs), sse_all_add
        else:
            z = np.load(f"{PRED}/seed{seed}_{m}.npz")
            assert list(z["pairs"]) == test
            pred, delta, sse_all = (z["pred"].astype(float), z["delta"].astype(float),
                                    z["sse_all_genes"])
        keep[(seed, m)] = (pred, delta)
        for q, label in enumerate(test):
            e = pred[q] - obs[q]
            de = delta[q] - d_obs[q]
            rows.append(dict(
                seed=seed, method=m, pair=label, source="rerun",
                l2=float(np.sqrt((e ** 2).sum())), mse=float((e ** 2).mean()),
                rmse=float(np.sqrt((e ** 2).mean())),
                pearson_delta=pearson(pred[q] - ctrl, obs[q] - ctrl),
                mse_all_genes=float(sse_all[q] / Y.shape[1]),
                delta_mse=float((de ** 2).mean()), delta_rmse=float(np.sqrt((de ** 2).mean())),
                # a predicted interaction below float32 resolution counts as exactly zero
                delta_pearson=(pearson(delta[q], d_obs[q]) if np.abs(delta[q]).max() > 1e-5
                               else np.nan),
                delta_pred_ms=float((delta[q] ** 2).mean()),
                zero_interaction=bool(np.abs(delta[q]).max() <= 1e-5),
                delta_rel=float((de ** 2).sum() / (d_obs[q] ** 2).sum()),
                delta_obs_ms=float((d_obs[q] ** 2).mean()), delta_noise=float(d_noise[q]),
                y_noise=float(y_noise[q]),
                deg_min=min(deg[qp[q][0]], deg[qp[q][1]]),
                deg_max=max(deg[qp[q][0]], deg[qp[q][1]]),
                determined=float(ident[r_cv][q]), n_cells=int(D["n"][te[q]])))
    keep[(seed, "obs")] = (obs, d_obs, test)
pairs = pd.DataFrame(rows)
pub = pd.read_csv("configs/norman_ahlmann_eltze_published_scores.csv")
pub = pub[~pub.method.isin(["additive_model", "no_change"])]
pub = pd.DataFrame(dict(seed=pub.seed, method="pub:" + pub.method,
                        pair=[N.label_of(p, row) for p in pub.perturbation], source="published",
                        l2=pub.l2, pearson_delta=pub.r2_delta))
meta = pairs[pairs.method == "additive"][["seed", "pair", "deg_min", "deg_max"]]
pairs = pd.concat([pairs, pub.merge(meta, on=["seed", "pair"])], ignore_index=True)
pairs.to_csv(f"{OUT}/pairs.csv", index=False)
graph = pd.DataFrame(graphs)
graph.to_csv(f"{OUT}/graph.csv", index=False)

# ----------------------------------------------------------------------------- summary
w = {c: pairs.pivot_table(index=["seed", "pair"], columns="method", values=c)
     for c in ("l2", "mse", "delta_mse", "pearson_delta", "mse_all_genes")}
zero_ms = pairs[pairs.method == "additive"].set_index(["seed", "pair"]).delta_obs_ms
summ = pairs.groupby("method").agg(
    source=("source", "first"), n=("l2", "size"), l2=("l2", "mean"),
    pearson_delta=("pearson_delta", "mean"), mse=("mse", "mean"), rmse=("rmse", "mean"),
    mse_all_genes=("mse_all_genes", "mean"), delta_mse=("delta_mse", "mean"),
    delta_rmse=("delta_rmse", "mean"), delta_pearson=("delta_pearson", "mean"),
    delta_rel_mean=("delta_rel", "mean"), delta_pred_ms=("delta_pred_ms", "mean"),
    share_zero_interaction=("zero_interaction", "mean"))
for m in summ.index:
    summ.loc[m, "l2_red_vs_additive"] = 1 - w["l2"][m].mean() / w["l2"]["additive"].mean()
    summ.loc[m, "share_pairs_better_than_additive"] = (w["l2"][m] < w["l2"]["additive"]).mean()
    if m in w["mse"]:
        for ref in ("additive", "lowrank_additive", "independent"):
            summ.loc[m, f"mse_red_vs_{ref}"] = 1 - w["mse"][m].mean() / w["mse"][ref].mean()
        summ.loc[m, "delta_mse_red_vs_zero"] = 1 - w["delta_mse"][m].mean() / zero_ms.mean()
        summ.loc[m, "delta_mse_red_vs_independent"] = (
            1 - w["delta_mse"][m].mean() / w["delta_mse"]["independent"].mean())
summ.insert(0, "name", [NAMES[m] for m in summ.index])
summ = summ.sort_values("l2")
summ.to_csv(f"{OUT}/summary.csv")
print("== Norman, Ahlmann-Eltze protocol: 62 held-out doubles x 5 seeds, 1,000 genes")
print("   (* = published per-pair scores of Ahlmann-Eltze et al. 2025, not rerun)")
print(summ.drop(columns=["source", "n"]).round(4).to_string())
add = pairs[pairs.method == "additive"]
print(f"\nzero-interaction model: interaction MSE {zero_ms.mean():.5f}; measurement noise in "
      f"Delta_obs {add.delta_noise.mean():.5f} ({add.delta_noise.mean() / zero_ms.mean():.0%} "
      f"of it); noise in a pair mean {add.y_noise.mean():.5f}")
print("\nselected hyper-parameters (rank, L2) per seed:")
print(fits.pivot_table(index="method", columns="seed", values="params", aggfunc="first").to_string())
if "variant" in fits:
    print("pt_cv variant per seed:", fits[fits.method == "pt_cv"].set_index("seed").variant.to_dict())
print("\n== training pair graph")
print(graph.round(2).T.to_string())

# ----------------------------------------------------------------------------- gates
F, s = "pt_cv", summ
deep = [m for m in s.index if m.startswith("pub:")]
trim = (w["l2"]["additive"] - w["l2"][F]).sort_values()
checks = [
    ("A1", "mean L2 <= 2.628", s.l2[F], s.l2[F] <= 2.628),
    ("A2", "Pearson delta >= additive (%.4f)" % s.pearson_delta["additive"],
     s.pearson_delta[F], s.pearson_delta[F] >= s.pearson_delta["additive"]),
    ("A3", "mean L2 < best published deep model (%.3f, %s)" % (s.l2[deep].min(), s.l2[deep].idxmin()),
     s.l2[F], s.l2[F] < s.l2[deep].min()),
    ("B1", "interaction MSE reduction vs zero >= 10%", s.delta_mse_red_vs_zero[F],
     s.delta_mse_red_vs_zero[F] >= 0.10),
    ("B2", "MSE reduction vs low-rank additive >= 5%", s.mse_red_vs_lowrank_additive[F],
     s.mse_red_vs_lowrank_additive[F] >= 0.05),
    ("C1", "interaction MSE reduction vs non-shared >= 5%", s.delta_mse_red_vs_independent[F],
     s.delta_mse_red_vs_independent[F] >= 0.05),
    ("C2", "MSE <= non-shared (%.5f)" % s.mse["independent"], s.mse[F],
     s.mse[F] <= s.mse["independent"]),
    ("D1", "share of pair evaluations better than additive >= 75%",
     s.share_pairs_better_than_additive[F], s.share_pairs_better_than_additive[F] >= 0.75),
    ("D2", "mean L2 gain over additive without the 31 largest gains > 0",
     trim.iloc[:-31].mean(), trim.iloc[:-31].mean() > 0),
]
gates = pd.DataFrame(checks, columns=["criterion", "condition", "value", "met"])
gates["gate"] = gates.criterion.str[0]
verdict = gates.groupby("gate").met.all().map({True: "PASS", False: "FAIL"})
gates["gate_verdict"] = gates.gate.map(verdict)
gates.to_csv(f"{OUT}/gates.csv", index=False)
print("\n== gates (formal candidate: pt_cv)")
print(gates.drop(columns="gate").round(4).to_string(index=False))
print("\nFINAL VERDICT:", "GO" if (verdict == "PASS").all() else "NO-GO",
      dict(verdict))

# ----------------------------------------------------------------------------- uncertainty
uniq = pairs[pairs.source == "rerun"].groupby(["pair", "method"])[
    ["l2", "mse", "delta_mse", "delta_obs_ms"]].mean().unstack("method")
genes_of = [p.split("+") for p in uniq.index]
allg = sorted({g for p in genes_of for g in p})
gi = {g: k for k, g in enumerate(allg)}
ia = np.array([gi[a] for a, _ in genes_of])
ib = np.array([gi[b] for _, b in genes_of])


def stats(wt):
    def mean(col, m):
        return float((wt * uniq[col][m].to_numpy()).sum() / wt.sum())

    return dict(
        l2_gain_vs_additive=mean("l2", "additive") - mean("l2", F),
        mse_red_vs_additive=1 - mean("mse", F) / mean("mse", "additive"),
        mse_red_vs_lowrank=1 - mean("mse", F) / mean("mse", "lowrank_additive"),
        mse_red_vs_independent=1 - mean("mse", F) / mean("mse", "independent"),
        delta_red_vs_zero=1 - mean("delta_mse", F) / mean("delta_obs_ms", "additive"),
        delta_red_vs_independent=1 - mean("delta_mse", F) / mean("delta_mse", "independent"),
        lowrank_l2_gain_vs_additive=mean("l2", "additive") - mean("l2", "lowrank_additive"))


point = stats(np.ones(len(uniq)))
boot = {"pair": [], "gene": []}
for _ in range(5000):
    boot["pair"].append(stats(np.bincount(rng.integers(0, len(uniq), len(uniq)),
                                          minlength=len(uniq)).astype(float)))
    mult = np.bincount(rng.integers(0, len(allg), len(allg)), minlength=len(allg))
    wt = (mult[ia] * mult[ib]).astype(float)
    if wt.sum() > 0:
        boot["gene"].append(stats(wt))
ci = pd.DataFrame({"estimate (unique pairs)": point})
for k, b in boot.items():
    b = pd.DataFrame(b)
    ci[f"{k} bootstrap 2.5%"], ci[f"{k} bootstrap 97.5%"] = b.quantile(0.025), b.quantile(0.975)
ci.to_csv(f"{OUT}/uncertainty.csv")
print(f"\n== paired comparisons over the {len(uniq)} unique held-out pairs "
      "(seed-averaged; 95% bootstrap intervals)")
print(ci.round(4).to_string())
sub = pairs[pairs.method.isin(["additive", "lowrank_additive", "independent", F])]
by_deg = sub.assign(deg=sub.deg_min.clip(upper=3)).pivot_table(
    index="deg", columns="method", values=["l2", "delta_rel", "delta_pearson"], aggfunc="mean")
by_deg[("n", "")] = sub[sub.method == F].assign(deg=sub.deg_min.clip(upper=3)).groupby("deg").size()
by_deg.to_csv(f"{OUT}/by_degree.csv")
print("\n== by the smaller training degree of the two genes (3 = 3 or more)")
print(by_deg.round(3).to_string())
per_seed = pairs.pivot_table(index="seed", columns="method", values="l2")[
    ["additive", "lowrank_additive", "independent", "pt_joint", "pt_two_stage",
     "pt_two_stage_refine", F]]
print("\n== mean L2 per seed")
print(per_seed.round(3).to_string())

# ----------------------------------------------------------------------------- figures
os.makedirs(FIG, exist_ok=True)


def colour(m):
    return GREY if m.startswith("pub:") else BLUE if m.startswith("pt_") else ORANGE


# 1 standard accuracy
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
order = summ.index[::-1]
for ax, col, lab in ((axes[0], "l2", "mean L2 distance (lower is better)"),
                     (axes[1], "pearson_delta", "mean Pearson delta (higher is better)")):
    v = summ.loc[order, col]
    ax.barh([NAMES[m] for m in order], v, color=[colour(m) for m in order], height=0.7)
    ax.axvline(summ.loc["additive", col], color=INK, lw=0.8, ls=":")
    for k, x in enumerate(v):
        if np.isfinite(x):
            ax.text(x, k, f" {x:.3f}", va="center", fontsize=8)
    ax.set_xlabel(lab)
axes[0].axvline(2.628, color=AQUA, lw=1)
axes[0].text(2.628, len(order) - 0.4, " Gate A1 (2.628)", color=INK, fontsize=8)
fig.suptitle("Norman double perturbations, 62 held-out pairs x 5 splits, 1,000 genes\n"
             "blue: PerturbTensor, orange: statistical baselines (rerun), "
             "grey*: published scores (Ahlmann-Eltze et al. 2025); dotted: additive")
fig.savefig(f"{FIG}/final_standard_accuracy.png")
plt.close(fig)

# 2 interaction accuracy
inter = [m for m in ("independent", "fm", "pt_joint", "pt_two_stage", "pt_two_stage_refine", F)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
names = ["Zero interaction (additive)"] + [NAMES[m] for m in inter]
rel = [1.0] + [summ.delta_mse[m] / zero_ms.mean() for m in inter]
cor = [np.nan] + [summ.delta_pearson[m] for m in inter]
for ax, v, lab in ((axes[0], rel, "interaction MSE / MSE of predicting zero (lower is better)"),
                   (axes[1], cor, "mean Pearson r of predicted and observed interaction")):
    ax.barh(names[::-1], v[::-1], height=0.7,
            color=[colour(m) for m in (["x"] + inter)[::-1]])
    for k, x in enumerate(v[::-1]):
        if np.isfinite(x):
            ax.text(max(x, 0), k, f" {x:.3f}", va="center", fontsize=8)
    ax.set_xlabel(lab)
axes[0].axvline(1, color=INK, lw=0.8, ls=":")
axes[0].axvline(0.9, color=AQUA, lw=1)
axes[0].text(0.9, len(names) - 0.4, "Gate B1 ", ha="right", fontsize=8)
noise_share = add.delta_noise.mean() / zero_ms.mean()
axes[0].axvline(noise_share, color=GREY, lw=1, ls="--")
axes[0].text(noise_share, -0.9, " measurement noise", fontsize=8, color=INK)
fig.suptitle("Non-additive interaction Delta = Y(ij) - Y(i) - Y(j) + Y(0) on held-out pairs")
fig.savefig(f"{FIG}/final_interaction_accuracy.png")
plt.close(fig)

# 3 per pair (unique pairs, seed-averaged), 4 scatter against additive
u = pairs[pairs.source == "rerun"].groupby(["pair", "method"]).agg(
    l2=("l2", "mean"), deg=("deg_min", "mean")).unstack("method")
gain = (u["l2"]["additive"] - u["l2"][F]).sort_values()
degc = u["deg"][F].reindex(gain.index)
fig, ax = plt.subplots(figsize=(11, 3.6))
cols = np.where(degc < 0.5, GREY, np.where(degc < 1.5, ORANGE, BLUE))
ax.bar(np.arange(len(gain)), gain, color=cols, width=0.8)
ax.axhline(0, color=INK, lw=0.8)
for k in list(range(3)) + list(range(len(gain) - 3, len(gain))):
    ax.text(k, gain.iloc[k], gain.index[k], rotation=90, fontsize=6,
            va="top" if gain.iloc[k] < 0 else "bottom", ha="center")
ax.set_xlabel(f"{len(gain)} unique held-out pairs, sorted")
ax.set_ylabel("L2(additive) - L2(PerturbTensor)\n(> 0: PerturbTensor better)")
ax.set_title(f"Per-pair gain over the additive model: better for {(gain > 0).mean():.0%} of "
             "the pairs.  Training pairs of the less connected gene: grey 0, orange 1, blue 2+")
fig.savefig(f"{FIG}/final_per_pair.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, ref in ((axes[0], "additive"), (axes[1], "lowrank_additive")):
    x, y = w["l2"][ref], w["l2"][F]
    ax.scatter(x, y, s=10, color=BLUE, alpha=0.6, lw=0)
    lim = [0, max(x.max(), y.max()) * 1.05]
    ax.plot(lim, lim, color=INK, lw=0.8)
    ax.set_xlabel(f"L2, {NAMES[ref]}")
    ax.set_ylabel("L2, PerturbTensor (CV choice)")
    ax.set_title(f"below the line: PerturbTensor better ({(y < x).mean():.0%})")
fig.suptitle("Prediction error per held-out pair (310 evaluations)")
fig.tight_layout()
fig.savefig(f"{FIG}/final_scatter_vs_additive.png")
plt.close(fig)

# 5 observed vs predicted interaction: pooled, best pair and worst pair
pf = pairs[pairs.method == F].set_index(["seed", "pair"])
cand = pf[np.isfinite(pf.delta_pearson)]
best, worst = cand.delta_rel.idxmin(), cand.delta_rel.idxmax()
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4))
xs = np.concatenate([keep[(sd, "obs")][1].ravel() for sd in range(1, 6)])
ys = np.concatenate([keep[(sd, F)][1].ravel() for sd in range(1, 6)])
k = rng.choice(xs.size, 30000, replace=False)
axes[0].scatter(xs[k], ys[k], s=3, color=BLUE, alpha=0.25, lw=0)
axes[0].set_title(f"all held-out pairs (30,000 of {xs.size:,} points)\nPearson r = "
                  f"{pearson(xs, ys):.3f}")
for ax, key, lab in ((axes[1], best, "best pair"), (axes[2], worst, "worst pair")):
    q = keep[(key[0], "obs")][2].index(key[1])
    x, y = keep[(key[0], "obs")][1][q], keep[(key[0], F)][1][q]
    ax.scatter(x, y, s=5, color=BLUE, alpha=0.5, lw=0)
    ax.set_title(f"{lab}: {key[1]} (split {key[0]})\nrelative error {pf.delta_rel[key]:.2f}, "
                 f"r = {pf.delta_pearson[key]:.2f}")
for ax in axes:
    lo, hi = ax.get_xlim()
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("observed interaction (per gene)")
    ax.set_ylabel("predicted interaction")
fig.suptitle("Observed and predicted non-additive interaction, PerturbTensor (CV choice); "
             "line: y = x")
fig.tight_layout()
fig.savefig(f"{FIG}/final_interaction_scatter.png")
plt.close(fig)

# 6 spectra, 7 sharing
if os.path.exists(f"{OUT}/structure.csv"):
    spec = pd.read_csv(f"{OUT}/structure_spectra.csv").query("genes == 'top1000'")
    sp_m = spec.groupby("k").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, key, lab in ((axes[0], "main", "main effects (101 single perturbations)"),
                         (axes[1], "inter", "interaction residuals (63 training pairs)")):
        ax.plot(sp_m.index, sp_m[f"sv_{key}"], color=BLUE, lw=2, label="data")
        ax.plot(sp_m.index, sp_m[f"sv_{key}_noise"], color=GREY, lw=2, ls="--",
                label="measurement noise (split halves)")
        ax.set_yscale("log")
        ax.set_xlabel("component")
        ax.set_title(lab)
        ax.legend(frameon=False)
    axes[0].set_ylabel("singular value (1,000 genes)")
    fig.suptitle("Singular values on the training data (mean of 5 splits)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/final_singular_values.png")
    plt.close(fig)

    st = pd.read_csv(f"{OUT}/structure.csv").query("genes == 'top1000'").groupby("rank").mean(
        numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for col, lab, c, ls in (
            ("interaction_space_other_pairs", "space of the other pairs' interactions", AQUA, "-"),
            ("main_space", "main-effect space", BLUE, "-"),
            ("main_space_without_own_genes", "main-effect space without the pair's own genes",
             ORANGE, "-"),
            ("random_space", "random space", GREY, "--")):
        axes[0].plot(st.index, st[col], "o", color=c, lw=2, ls=ls, ms=5, label=lab)
    axes[0].axhline(st.own_two_main_effects.iloc[0], color=INK, lw=0.8, ls=":")
    axes[0].text(1, st.own_two_main_effects.iloc[0], "the pair's own two main effects (2 dim)",
                 fontsize=8, va="bottom")
    axes[0].set_ylabel("share of interaction signal inside the space")
    axes[0].set_title("How much of the interactions lies in the main-effect gene space?")
    for col, lab, c, ls in (
            ("overlap_main_main", "main vs main (reproducibility)", GREY, "-"),
            ("overlap_inter_inter", "interaction vs interaction (reproducibility)", AQUA, "-"),
            ("overlap_main_inter", "main vs interaction", BLUE, "-"),
            ("overlap_random", "random spaces", GREY, "--")):
        axes[1].plot(st.index, st[col], "o", color=c, lw=2, ls=ls, ms=5, label=lab)
    axes[1].set_ylabel("mean squared cosine of principal angles")
    axes[1].set_title("Overlap of the top-r gene spaces")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(list(st.index), [str(r) for r in st.index])
        ax.set_xlabel("rank r of the space")
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/final_shared_structure.png")
    plt.close(fig)

# 8 graph of observed pairs (split 1)
import networkx as nx  # noqa: E402

test = [N.label_of(p, row) for p in D["heldout"]["1"]]
train = [c for c in D["doubles"] if c not in set(test)]
Gx = nx.Graph()
Gx.add_nodes_from(D["genes"])
Gx.add_edges_from([tuple(c.split("+")) for c in train], kind="train")
H = Gx.copy()
H.add_edges_from([tuple(c.split("+")) for c in test if not Gx.has_edge(*c.split("+"))],
                 kind="test")
pos = nx.spring_layout(H, seed=1, k=0.35, iterations=200)
fig, ax = plt.subplots(figsize=(9, 8))
nx.draw_networkx_edges(H, pos, ax=ax, edgelist=[tuple(c.split("+")) for c in test],
                       edge_color=ORANGE, style="dashed", width=1)
nx.draw_networkx_edges(Gx, pos, ax=ax, edge_color=BLUE, width=2)
dg = dict(Gx.degree())
nx.draw_networkx_nodes(Gx, pos, ax=ax, node_size=28,
                       node_color=[GREY if dg[v] == 0 else BLUE for v in Gx])
nx.draw_networkx_labels(Gx, {k: (x, y + 0.025) for k, (x, y) in pos.items()}, ax=ax, font_size=5)
ax.set_title("Split 1: 101 perturbed genes; blue = 63 training pairs, dashed orange = 62 "
             f"held-out pairs;\ngrey = {sum(v == 0 for v in dg.values())} genes without any "
             "training pair")
ax.axis("off")
fig.savefig(f"{FIG}/final_pair_graph.png")
plt.close(fig)

# 9 degree and accuracy
pv = pairs[pairs.method == F].merge(
    pairs[pairs.method == "additive"][["seed", "pair", "l2"]], on=["seed", "pair"],
    suffixes=("", "_add"))
pv["deg"] = pv.deg_min.clip(upper=3)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, val, lab, ref in (
        (axes[0], pv.l2_add - pv.l2, "L2(additive) - L2(PerturbTensor)", 0),
        (axes[1], pv.delta_rel, "interaction error / error of predicting zero", 1)):
    for dgr in range(4):
        v = val[pv.deg == dgr]
        ax.scatter(dgr + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=BLUE, alpha=0.5, lw=0)
        ax.plot([dgr - 0.3, dgr + 0.3], [v.median()] * 2, color=INK, lw=2)
    ax.axhline(ref, color=INK, lw=0.8, ls=":")
    ax.set_xticks(range(4), [f"{d if d < 3 else '3+'}\n(n={int((pv.deg == d).sum())})"
                             for d in range(4)])
    ax.set_xlabel("training pairs of the less connected gene of the held-out pair")
    ax.set_ylabel(lab)
axes[0].set_title("gain in expression prediction (> 0 better)")
axes[1].set_title("interaction error (< 1 better than zero)")
fig.suptitle("Connectivity in the training pair graph and accuracy (bars: medians)")
fig.tight_layout()
fig.savefig(f"{FIG}/final_degree_vs_accuracy.png")
plt.close(fig)
print("\nfigures ->", FIG)
