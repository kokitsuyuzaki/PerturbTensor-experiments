"""Bilinear regression on Norman: scores, comparisons, verdicts and figures.

Rules: docs/bilinear_regression_report.md, section 5.6.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 500)
OUT, FIG = "results/bilinear", "figures"
DIMS = [2, 5, 10, 20, 40, 80]
TF = [("tf_raw", "I"), ("tf_svd", "I"), ("I", "tf_raw"), ("I", "tf_svd"), ("tf_raw", "tf_raw"),
      ("tf_svd", "tf_svd"), ("svd", "tf_svd"), ("tf_svd", "svd")]
MAIN = [("I", "I"), ("svd", "I"), ("I", "svd"), ("svd", "svd")] + TF
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130,
                     "savefig.bbox": "tight"})
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def swap(t, kind):
    return {"tf_raw": f"{kind}_raw" if kind == "shuf" else "rand_raw",
            "tf_svd": "shuf_svd" if kind == "shuf" else "rand"}.get(t, t)


def mid(g, h, data, kind="selected"):
    return f"{g} x {h} | {data}" + ("" if kind == "selected" else " | matched")


grid = pd.read_csv(f"{OUT}/grid.csv")
pairs = pd.read_csv(f"{OUT}/pairs.csv.gz")
pairs["model"] = [mid(*r) for r in zip(pairs.g, pairs.h, pairs.data, pairs.kind)]
# controls: average the replicates pair by pair
pp = pairs.groupby(["model", "g", "h", "data", "kind", "seed", "pair"], as_index=False)[
    ["l2", "mse", "rmse", "pearson_delta"]].mean()
abl = pd.read_csv("results/ablation/pairs.csv").rename(columns={"condition": "model"})
fin = pd.read_csv("results/final/pairs.csv")
fin = fin[fin.method.isin(["pt_cv"]) | fin.method.str.startswith("pub:")].rename(
    columns={"method": "model"})
cols = ["model", "seed", "pair", "l2", "mse", "rmse", "pearson_delta"]
allp = pd.concat([pp[cols], abl[cols], fin[cols]], ignore_index=True)
per_seed = allp.pivot_table(index="seed", columns="model", values="l2")
uniq = allp.groupby(["pair", "model"]).l2.mean().unstack("model")
genes_of = [p.split("+") for p in uniq.index]
allg = sorted({x for p in genes_of for x in p})
gi = {x: k for k, x in enumerate(allg)}
ia = np.array([gi[a] for a, _ in genes_of])
ib = np.array([gi[b] for _, b in genes_of])
rng = np.random.default_rng(0)
WG = []
while len(WG) < 5000:
    mult = np.bincount(rng.integers(0, len(allg), len(allg)), minlength=len(allg))
    wt = mult[ia] * mult[ib]
    if wt.sum() > 0:
        WG.append(wt)
WG = np.array(WG, dtype=float)
WP = np.array([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
               for _ in range(5000)], dtype=float)


def compare(base, alt):
    """Reduction of the mean L2 of `alt` relative to `base`, with paired uncertainty."""
    lb, la = uniq[base].to_numpy(), uniq[alt].to_numpy()
    out = dict(baseline=base, alternative=alt, l2_baseline=allp[allp.model == base].l2.mean(),
               l2_alternative=allp[allp.model == alt].l2.mean())
    out["l2_reduction"] = 1 - out["l2_alternative"] / out["l2_baseline"]
    out["seeds_improved"] = int((per_seed[alt] < per_seed[base]).sum())
    out["share_unique_pairs_improved"] = float((la < lb).mean())
    out["l2_diff_unique_pairs"] = float((lb - la).mean())
    for k, w in (("gene", WG), ("pair", WP)):
        dd = (w @ (lb - la)) / w.sum(1)
        out[f"l2_diff_{k}_lo"], out[f"l2_diff_{k}_hi"] = np.quantile(dd, [0.025, 0.975])
    return out


# ----------------------------------------------------------------------------- reproduction
say("== agreement with the existing results (same splits, genes, weights)")
for mine, old, target in ((mid("I", "I", 1), "B1", 2.677), (mid("I", "I", 2), "B2", 2.321)):
    m = allp[allp.model == mine].merge(allp[allp.model == old], on=["seed", "pair"])
    say(f"{mine} vs ridge {old}: mean L2 {m.l2_x.mean():.4f} / {m.l2_y.mean():.4f} "
        f"(target {target}); max |L2 difference| per pair {np.abs(m.l2_x - m.l2_y).max():.2e}")
g0 = grid[(grid.g == "I") & (grid.h == "I")].groupby("data").l2_no_lam_p.mean()
say(f"I x I with lam_p = 1e-7 (practically OLS): mean L2 {g0[1]:.4f} (A1 2.766), "
    f"{g0[2]:.4f} (A2 2.356)")
say(f"largest |pred(ij) - pred(i) - pred(j) + pred(0)| over all models and pairs: "
    f"{grid.max_abs_interaction.max():.2e}")

# ----------------------------------------------------------------------------- summary
sel = pairs[pairs.kind == "selected"]
rows = []
for (g, h, data), s in sel.groupby(["g", "h", "data"], sort=False):
    cells = s.drop_duplicates(["seed", "rep"]).sort_values(["rep", "seed"])
    first = cells[cells.rep == 0]
    gg = grid.merge(cells[["seed", "rep", "K", "lam_g", "L"]].assign(data=data, g=g, h=h),
                    on=["seed", "data", "g", "h", "rep", "K", "lam_g", "L"])
    m = mid(g, h, data)
    r = dict(model=m, g=g, h=h, data=data, n_rep=int(s.rep.nunique()),
             l2=allp[allp.model == m].l2.mean(), mse=allp[allp.model == m].mse.mean(),
             rmse=allp[allp.model == m].rmse.mean(),
             pearson_delta=allp[allp.model == m].pearson_delta.mean(),
             l2_no_lam_p=gg.l2_no_lam_p.mean(),
             K_by_seed=" ".join(str(int(x)) for x in first.K),
             L_by_seed=" ".join(str(int(x)) for x in first.L),
             lam_g_by_seed=" ".join(f"{x:g}" for x in first.lam_g),
             lam_p_by_seed=" ".join(f"{x:.3g}" for x in first.lam_p),
             n_params=int(gg.n_params.median()), seconds_fit=gg.seconds_fit.mean())
    for s_ in range(1, 6):
        r[f"l2_seed{s_}"] = per_seed.loc[s_, m]
    c = compare("E2", m)
    r.update(l2_reduction_vs_A1=1 - r["l2"] / allp[allp.model == "A1"].l2.mean(),
             l2_reduction_vs_E2=c["l2_reduction"], seeds_better_than_E2=c["seeds_improved"],
             diff_vs_E2_gene_lo=c["l2_diff_gene_lo"], diff_vs_E2_gene_hi=c["l2_diff_gene_hi"],
             meets_5pct_rule=bool(r["l2"] <= 2.157 and c["seeds_improved"] == 5
                                  and c["l2_diff_gene_lo"] > 0))
    rows.append(r)
summ = pd.DataFrame(rows).set_index("model")
summ.to_csv(f"{OUT}/summary.csv")
show = ["l2", "mse", "rmse", "pearson_delta", "l2_reduction_vs_A1", "l2_reduction_vs_E2",
        "seeds_better_than_E2", "diff_vs_E2_gene_lo", "diff_vs_E2_gene_hi", "meets_5pct_rule"]
say("\n== scores (310 evaluations; controls: mean of 3 replicates)")
say(summ.sort_values(["data", "l2"])[show].round(4).to_string())
say("\n== selected dimensions and penalties (seeds 1-5; replicate 0 for the controls), "
    "parameters of W, time of one fit")
say(summ[["K_by_seed", "L_by_seed", "lam_g_by_seed", "lam_p_by_seed", "n_params",
          "seconds_fit", "l2_no_lam_p"]].round(4).to_string())
ref = allp[allp.model.isin(["A1", "A2", "B2", "C2", "D2", "E2", "pt_cv"])
           | allp.model.str.startswith("pub:")].groupby("model")[
    ["l2", "mse", "rmse", "pearson_delta"]].mean().sort_values("l2")
ref.to_csv(f"{OUT}/reference_models.csv")
say("\n== existing results, recomputed from the stored per-pair tables")
say(ref.round(4).to_string())
n_ok = int(summ.meets_5pct_rule.sum())
say(f"\n== rule (a): mean L2 <= 2.157, 5/5 seeds and interval excluding 0 versus E2 (2.271): "
    f"{n_ok} of {len(summ)} conditions")
best = summ.sort_values("l2").iloc[0]
say(f"best bilinear condition: {best.name}, mean L2 {best.l2:.4f} "
    f"({best.l2_reduction_vs_E2:+.2%} vs E2, {best.seeds_better_than_E2}/5 seeds)")

# ----------------------------------------------------------------------------- factors
comp = []
for g, h in MAIN:
    comp.append(dict(compare(mid(g, h, 1), mid(g, h, 2)), factor="training doubles", cond=f"{g} x {h}"))
for data in (1, 2):
    for g, h, what in (("svd", "I", "gene-side reduction"), ("I", "svd", "perturbation-side reduction"),
                       ("svd", "svd", "reduction on both sides")):
        comp.append(dict(compare(mid("I", "I", data), mid(g, h, data)), factor=what,
                         cond=f"data {data}"))
    comp.append(dict(compare("A1" if data == 1 else "A2", mid("I", "I", data)),
                     factor="ridge penalty (lam_p), I x I vs OLS", cond=f"data {data}"))
    comp.append(dict(compare(mid("svd", "svd", data), mid("orig", "orig", data)),
                     factor="original settings vs tuned svd x svd", cond=f"data {data}"))
comp = pd.DataFrame(comp)
comp.to_csv(f"{OUT}/comparisons.csv", index=False)
say("\n== factors (reduction of the alternative relative to the baseline; 95% gene bootstrap)")
say(comp[["factor", "cond", "l2_baseline", "l2_alternative", "l2_reduction", "l2_diff_unique_pairs",
          "l2_diff_gene_lo", "l2_diff_gene_hi", "seeds_improved",
          "share_unique_pairs_improved"]].round(4).to_string(index=False))
reg = summ.loc[[mid(g, h, d) for d in (1, 2) for g, h in MAIN], ["l2", "l2_no_lam_p"]]
reg["reduction_by_lam_p"] = 1 - reg.l2 / reg.l2_no_lam_p
say("\n== effect of the perturbation-side ridge at the selected dimensions "
    "(lam_p by CV versus 1e-7)")
say(reg.round(4).to_string())

# ----------------------------------------------------------------------------- TFActProfiler
tf_rows = []
for data in (1, 2):
    for g, h in TF:
        m = mid(g, h, data)
        r = dict(condition=f"{g} x {h}", data=data, l2_tfact=summ.loc[m, "l2"],
                 K=summ.loc[m, "K_by_seed"], L=summ.loc[m, "L_by_seed"])
        ok = True
        for kind in ("shuf", "rand"):
            c = compare(mid(swap(g, kind), swap(h, kind), data, "matched"), m)
            r[f"l2_{kind}"] = c["l2_baseline"]
            r[f"reduction_vs_{kind}"] = c["l2_reduction"]
            r[f"seeds_vs_{kind}"] = c["seeds_improved"]
            r[f"diff_vs_{kind}_lo"], r[f"diff_vs_{kind}_hi"] = c["l2_diff_gene_lo"], c["l2_diff_gene_hi"]
            ok &= c["l2_reduction"] > 0 and c["seeds_improved"] == 5 and c["l2_diff_gene_lo"] > 0
        r["effective"] = bool(ok)
        r["l2_same_design_without_tfact"] = summ.loc[
            mid(*[x if not x.startswith("tf") else "I" for x in (g, h)], data), "l2"]
        tf_rows.append(r)
tfv = pd.DataFrame(tf_rows)
tfv.to_csv(f"{OUT}/tfactprofiler_verdict.csv", index=False)
say("\n== rule (b): TFActProfiler versus dimension-matched shuffled and random controls")
say(tfv.round(4).to_string(index=False))
with open(f"{OUT}/report.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- figures
os.makedirs(FIG, exist_ok=True)
cell = grid.groupby(["data", "g", "h", "K", "lam_g", "L"], as_index=False)[["l2", "cv_mse"]].mean()


def heat(data, gt, ht, gi_, hi_):
    """Mean test L2 on the K x L grid; the last row / column is the identity."""
    M = np.full((len(DIMS) + 1, len(DIMS) + 1), np.nan)
    c = cell[cell.data == data]
    for a, K in enumerate(DIMS + [0]):
        for b, L in enumerate(DIMS + [0]):
            g, h = (gt if K else gi_), (ht if L else hi_)
            x = c[(c.g == g) & (c.h == h) & (c.K == K) & (c.L == L)]
            if len(x):
                M[a, b] = x.l2.min() if len(x) > 1 else x.l2.iloc[0]
    return M


# 1 heat maps: embedding dimensions vs accuracy
panels = [("svd", "svd", "SVD of the training data"), ("tf_svd", "tf_svd", "TFActProfiler (SVD)"),
          ("shuf_svd", "shuf_svd", "TFActProfiler, shuffled genes"), ("rand", "rand", "random")]
mats = {(d, p[0]): heat(d, p[0], p[1], "I", "I") for d in (1, 2) for p in panels}
fig, axes = plt.subplots(2, 4, figsize=(17, 8.6), constrained_layout=True)
for r, d in enumerate((1, 2)):
    vals = np.concatenate([mats[(d, p[0])].ravel() for p in panels])
    vmin, vmax = np.nanmin(vals), np.nanquantile(vals, 0.9)
    for c_, p in enumerate(panels):
        ax, M = axes[r, c_], mats[(d, p[0])]
        im = ax.imshow(M, cmap="Blues_r", vmin=vmin, vmax=vmax, aspect="auto")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                if np.isfinite(M[a, b]):
                    ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if M[a, b] < (vmin + vmax) / 2 else INK)
        lab = [str(k) for k in DIMS] + ["I"]
        ax.set_xticks(range(7), lab)
        ax.set_yticks(range(7), lab)
        ax.set_xlabel("perturbation-side dimension L")
        ax.set_ylabel("gene-side dimension K")
        ax.set_title(f"{p[2]}, {'singles only' if d == 1 else 'singles + doubles'}",
                     fontsize=9, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(im, ax=axes[r, :], shrink=0.8, label="mean L2 on held-out pairs (darker = better; I = identity)")
fig.savefig(f"{FIG}/bilinear_heatmap.png")
plt.close(fig)

# 2 same dimension: SVD vs TFActProfiler vs shuffled vs random, one side at a time
series = [("svd", "SVD of the training data", BLUE), ("tf_svd", "TFActProfiler (SVD)", ORANGE),
          ("shuf_svd", "TFActProfiler, shuffled", AQUA), ("rand", "random", YELLOW)]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharey="row", constrained_layout=True)
for r, d in enumerate((1, 2)):
    c = cell[cell.data == d]
    ident = c[(c.g == "I") & (c.h == "I")].l2.iloc[0]
    for cc, side in enumerate(("gene", "pert")):
        ax = axes[r, cc]
        for t, name, col in series:
            x = c[(c.g == t) & (c.h == "I")] if side == "gene" else c[(c.g == "I") & (c.h == t)]
            x = x.sort_values("K" if side == "gene" else "L")
            ax.plot(range(6), x.l2, "-o", color=col, lw=2, ms=5, label=name)
        ax.axhline(ident, color=GREY, lw=1.2, ls="--", label="identity (ridge)")
        ax.axhline(2.271, color=INK, lw=0.8, ls=":", label="best existing model (2.271)")
        ax.set_xticks(range(6), [str(k) for k in DIMS])
        ax.set_xlabel(("gene-side dimension K, perturbation side = identity" if side == "gene"
                       else "perturbation-side dimension L, gene side = identity"))
        ax.set_title("singles only" if d == 1 else "singles + doubles", fontsize=9, loc="left")
    axes[r, 0].set_ylabel("mean L2 on held-out pairs")
    axes[r, 0].set_yscale("log")
axes[0, 1].legend(frameon=False, fontsize=8)
fig.savefig(f"{FIG}/bilinear_dimension.png")
plt.close(fig)

# 3 all models
names = {"A1": "Additive (OLS, singles only)", "A2": "OLS", "B2": "Ridge", "C2": "RRR",
         "D2": "Reduced rank ridge", "E2": "Nuclear-norm low-rank additive",
         "pt_cv": "PerturbTensor (final PoC)"}
bars = [(names.get(m, m.replace("pub:", "") + "*"), v.l2, GREY) for m, v in ref.iterrows()]
for g, h in MAIN + [("orig", "orig")]:
    for d, alpha in ((2, 1.0), (1, 0.45)):
        m = mid(g, h, d)
        col = ORANGE if "tf" in g + h else BLUE
        bars.append((f"bilinear {g} x {h}, {'singles + doubles' if d == 2 else 'singles only'}",
                     summ.loc[m, "l2"], (col, alpha)))
bars.sort(key=lambda b: -b[1])
fig, ax = plt.subplots(figsize=(8.5, 0.24 * len(bars) + 1))
for k, (name, v, col) in enumerate(bars):
    c_, al = (col, 1.0) if isinstance(col, str) else col
    ax.barh(k, min(v, 6.0), color=c_, alpha=al, height=0.72)
    ax.text(min(v, 6.0), k, f" {v:.3f}" + (" (cut)" if v > 6 else ""), va="center", fontsize=7)
ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=7.5)
ax.axvline(2.271, color=INK, lw=0.8, ls=":")
ax.axvline(2.157, color=AQUA, lw=1)
ax.text(2.157, len(bars) - 0.3, "5% better than the best existing model (2.157) ", ha="right",
        fontsize=7.5)
ax.set_xlim(0, 6.8)
ax.set_xlabel("mean L2 on held-out pairs (* published values)")
ax.set_title("grey: existing results; blue: bilinear without GRN; orange: bilinear with "
             "TFActProfiler; pale: singles only", fontsize=8.5, loc="left")
fig.savefig(f"{FIG}/bilinear_accuracy.png")
plt.close(fig)

# 4 TFActProfiler vs matched controls
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, d in zip(axes, (1, 2)):
    t = tfv[tfv.data == d].reset_index(drop=True)
    x = np.arange(len(t))
    for off, col, colr, name in ((-0.2, "l2_tfact", ORANGE, "TFActProfiler"),
                                 (0, "l2_shuf", AQUA, "shuffled genes"),
                                 (0.2, "l2_rand", YELLOW, "random features")):
        ax.plot(x + off, t[col], "o", color=colr, ms=7, label=name)
    ax.plot(x, t.l2_same_design_without_tfact, "_", color=INK, ms=26, mew=1.5,
            label="same design with identity")
    for xx in x[:-1]:
        ax.axvline(xx + 0.5, color="#dddddd", lw=0.6)
    ax.set_xticks(x, [c.replace(" x ", "\nx ") for c in t.condition], fontsize=7.5)
    ax.set_title("singles only" if d == 1 else "singles + doubles", fontsize=9, loc="left")
axes[0].set_ylabel("mean L2 (controls at the same dimensions)")
axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
fig.savefig(f"{FIG}/bilinear_tfactprofiler.png")
plt.close(fig)

# 5 pair by pair against the best existing model
fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
for ax, m in zip(axes, (summ[summ.data == 2].sort_values("l2").index[0], mid("svd", "svd", 2))):
    x, y = uniq["E2"], uniq[m]
    lim = [0, max(x.max(), y.max()) * 1.05]
    ax.plot(lim, lim, color="#888888", lw=0.8)
    ax.scatter(x, y, s=16, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("L2, nuclear-norm low-rank additive (E2)")
    ax.set_ylabel(f"L2, bilinear {m}")
    ax.set_title(f"{(y < x).mean():.0%} of {len(x)} unique pairs below the diagonal",
                 fontsize=9, loc="left")
fig.savefig(f"{FIG}/bilinear_pairs_vs_best.png")
plt.close(fig)
print("figures written")
