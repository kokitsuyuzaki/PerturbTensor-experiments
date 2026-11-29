"""Additive ablation on Norman: scores, paired comparisons, verdict and figures.

Rules: docs/additive_ablation_report.md, section 2.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "real_data"))
import run_norman_setting_a as N  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
OUT, PRED, FIG = "results/ablation", "data/ablation/pred", "figures"
CONDS = ["A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2", "E1", "E2"]
MODEL = {"A": "OLS", "B": "Ridge", "C": "RRR", "D": "Reduced rank ridge",
         "E": "Low-rank additive (existing)"}
COLOR = {"A": "#8a8a8a", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#257de0"}
INK = "#333333"
COMPARISONS = [  # (baseline, alternative, factor tested)
    ("A1", "A2", "adding the training doubles (OLS)"),
    ("B1", "B2", "adding the training doubles (ridge)"),
    ("C1", "C2", "adding the training doubles (RRR)"),
    ("D1", "D2", "adding the training doubles (reduced rank ridge)"),
    ("E1", "E2", "adding the training doubles (existing low-rank)"),
    ("A1", "B1", "L2 penalty, singles only"),
    ("A2", "B2", "L2 penalty, with doubles"),
    ("A1", "C1", "rank constraint, singles only"),
    ("A2", "C2", "rank constraint, with doubles"),
    ("B1", "D1", "rank constraint on top of ridge, singles only"),
    ("B2", "D2", "rank constraint on top of ridge, with doubles  [key]"),
    ("B1", "E1", "ridge vs existing low-rank, singles only"),
    ("B2", "E2", "ridge vs existing low-rank, with doubles  [key]"),
    ("D2", "E2", "penalty on coefficients vs on factors"),
    ("A1", "E2", "all three together"),
    ("A1", "B2", "doubles + L2 penalty, no factorisation"),
]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130,
                     "savefig.bbox": "tight"})


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def label(c):
    return f"{c}  {MODEL[c[0]]}, {'singles + doubles' if c[1] == '2' else 'singles only'}"


# ----------------------------------------------------------------------------- per-pair table
D = N.load()
top, ctrl, row, Y = D["top"], D["ctrl"][D["top"]], D["row"], D["Y"]
fits = pd.read_csv(f"{OUT}/fits.csv")
cv = pd.read_csv(f"{OUT}/cv.csv")
rows, sv = [], {}
for seed in range(1, 6):
    test = [N.label_of(p, row) for p in D["heldout"][str(seed)]]
    obs = Y[[row[c] for c in test]][:, top]
    for c in CONDS + ["E2_prev"]:
        z = np.load(f"{PRED}/seed{seed}_{c}.npz")
        assert list(z["pairs"]) == test
        sv[(seed, c)] = (z["sv"], z["sv_top"])
        for q, pair in enumerate(test):
            e = z["pred"][q] - obs[q]
            rows.append(dict(seed=seed, condition=c, pair=pair,
                             l2=float(np.sqrt((e ** 2).sum())), mse=float((e ** 2).mean()),
                             rmse=float(np.sqrt((e ** 2).mean())),
                             pearson_delta=pearson(z["pred"][q] - ctrl, obs[q] - ctrl),
                             mse_all_genes=float(z["sse_all_genes"][q] / Y.shape[1])))
pairs = pd.DataFrame(rows)
pairs.to_csv(f"{OUT}/pairs.csv", index=False)
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


# ----------------------------------------------------------------------------- reproduction
prev = pd.read_csv("results/final/pairs.csv")
prev = prev[prev.source == "rerun"]
say("== reproduction of the final PoC")
for new, old, target in (("A1", "additive", 2.766), ("E2_prev", "lowrank_additive", 2.271)):
    m = pairs[pairs.condition == new].merge(prev[prev.method == old], on=["seed", "pair"])
    assert len(m) == 310
    say(f"{new}: mean L2 {m.l2_x.mean():.4f} (target {target}; final PoC {m.l2_y.mean():.4f}); "
        f"max |L2 difference| per pair {np.abs(m.l2_x - m.l2_y).max():.2e}")
old_cv = pd.read_csv("results/final/cv.csv")
old_cv = old_cv[old_cv.method == "lowrank_additive"]
old_cv[["rank", "reg"]] = [eval(p) for p in old_cv.params]
m = cv[cv.condition == "E2"].merge(old_cv, on=["seed", "rank", "reg"])
say(f"E2 CV error at the {len(m)} grid points shared with the final PoC: "
    f"max relative difference {np.abs(m.cv_mse_x / m.cv_mse_y - 1).max():.2e}")

# ----------------------------------------------------------------------------- summary
g = pairs.groupby("condition")
summ = g[["l2", "mse", "rmse", "pearson_delta", "mse_all_genes"]].mean()
base = pairs[pairs.condition == "A1"].set_index(["seed", "pair"])
for c in summ.index:
    p = pairs[pairs.condition == c].set_index(["seed", "pair"])
    summ.loc[c, "l2_reduction_vs_A1"] = 1 - p.l2.mean() / base.l2.mean()
    summ.loc[c, "mse_reduction_vs_A1"] = 1 - p.mse.mean() / base.mse.mean()
    summ.loc[c, "share_improved_vs_A1"] = float((p.l2 < base.l2.loc[p.index]).mean())
    summ.loc[c, "median_pair_l2_reduction_vs_A1"] = float(
        (1 - p.l2 / base.l2.loc[p.index]).median())
    f = fits[fits.condition == c].sort_values("seed")
    summ.loc[c, "rank_by_seed"] = " ".join(str(int(r)) for r in f["rank"])
    summ.loc[c, "reg_by_seed"] = " ".join(f"{r:.3g}" for r in f.reg)
    summ.loc[c, "seconds_fit"] = f.seconds_fit.mean()
    summ.loc[c, "seconds_cv_grid"] = cv[cv.condition == c[:2]].groupby("seed").seconds.sum().mean()
    summ.loc[c, "n_grid_points"] = cv[cv.condition == c[:2]].groupby("seed").size().iloc[0]
    for s in range(1, 6):
        summ.loc[c, f"l2_seed{s}"] = p.l2.xs(s, level="seed").mean()
summ = summ.loc[CONDS + ["E2_prev"]]
summ.insert(0, "model", [MODEL[c[0]] for c in summ.index])
summ.to_csv(f"{OUT}/summary.csv")
say("\n== scores (310 evaluations: 62 held-out pairs x 5 seeds, 1,000 genes)")
say(summ[["model", "l2", "mse", "rmse", "pearson_delta", "l2_reduction_vs_A1",
          "mse_reduction_vs_A1", "share_improved_vs_A1",
          "median_pair_l2_reduction_vs_A1"]].round(4).to_string())
say("\n== selected hyper-parameters (seeds 1-5) and run time")
say(summ[["rank_by_seed", "reg_by_seed", "seconds_fit", "seconds_cv_grid",
          "n_grid_points"]].round(3).to_string())
say("\n== mean L2 per seed")
say(summ[[f"l2_seed{s}" for s in range(1, 6)]].round(3).to_string())
# grid edges
edge = []
for c in CONDS:
    grid = cv[cv.condition == c]
    for _, f in fits[fits.condition == c].iterrows():
        regs = sorted(grid.reg.unique())
        if len(regs) > 1 and f.reg in (regs[0], regs[-1]):
            edge.append(f"{c} seed {f.seed}: reg {f.reg:g} at the "
                        f"{'lower' if f.reg == regs[0] else 'upper'} edge")
say("\n== selected regularisation at an edge of the grid")
say("\n".join(edge) if edge else "none")

# ----------------------------------------------------------------------------- comparisons
uniq = pairs.groupby(["pair", "condition"])[["l2", "mse"]].mean().unstack("condition")
genes_of = [p.split("+") for p in uniq.index]
allg = sorted({x for p in genes_of for x in p})
gi = {x: k for k, x in enumerate(allg)}
ia = np.array([gi[a] for a, _ in genes_of])
ib = np.array([gi[b] for _, b in genes_of])
rng = np.random.default_rng(0)
W = {"pair": [], "gene": []}
for _ in range(5000):
    W["pair"].append(np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)))
    mult = np.bincount(rng.integers(0, len(allg), len(allg)), minlength=len(allg))
    wt = mult[ia] * mult[ib]
    if wt.sum() > 0:
        W["gene"].append(wt)
W = {k: np.array(v, dtype=float) for k, v in W.items()}
per_seed = pairs.pivot_table(index="seed", columns="condition", values="l2")
comp = []
for b, a, what in COMPARISONS:
    lb, la = uniq["l2"][b].to_numpy(), uniq["l2"][a].to_numpy()
    out = dict(baseline=b, alternative=a, factor=what,
               l2_baseline=summ.loc[b, "l2"], l2_alternative=summ.loc[a, "l2"],
               l2_reduction=1 - summ.loc[a, "l2"] / summ.loc[b, "l2"],
               mse_reduction=1 - summ.loc[a, "mse"] / summ.loc[b, "mse"],
               seeds_improved=int((per_seed[a] < per_seed[b]).sum()),
               share_evaluations_improved=float(
                   (pairs[pairs.condition == a].l2.to_numpy()
                    < pairs[pairs.condition == b].l2.to_numpy()).mean()),
               share_unique_pairs_improved=float((la < lb).mean()),
               l2_diff_unique_pairs=float((lb - la).mean()),
               l2_reduction_unique_pairs=float(1 - la.mean() / lb.mean()))
    for k, w in W.items():
        d = (w @ (lb - la)) / w.sum(1)
        r = 1 - (w @ la) / (w @ lb)
        out[f"l2_diff_{k}_lo"], out[f"l2_diff_{k}_hi"] = np.quantile(d, [0.025, 0.975])
        out[f"l2_reduction_{k}_lo"], out[f"l2_reduction_{k}_hi"] = np.quantile(r, [0.025, 0.975])
    comp.append(out)
comp = pd.DataFrame(comp)
comp.to_csv(f"{OUT}/comparisons.csv", index=False)
say(f"\n== paired comparisons (reduction of the alternative relative to the baseline; "
    f"intervals: 95% bootstrap over {len(allg)} perturbation genes, {len(uniq)} unique pairs)")
say(comp[["baseline", "alternative", "factor", "l2_baseline", "l2_alternative", "l2_reduction",
          "l2_reduction_gene_lo", "l2_reduction_gene_hi", "l2_diff_unique_pairs",
          "l2_diff_gene_lo", "l2_diff_gene_hi", "seeds_improved",
          "share_unique_pairs_improved"]].round(4).to_string(index=False))

say("\n== verdict (section 2.4)")
verdicts = []
for b, a in (("B2", "E2"), ("B2", "D2")):
    r = comp[(comp.baseline == b) & (comp.alternative == a)].iloc[0]
    consistent = r.seeds_improved == 5 and r.l2_diff_gene_lo > 0
    if r.l2_reduction <= 0:
        v = "no necessity for the factorisation was found (ridge is at least as good)"
    elif r.l2_reduction >= 0.05 and consistent:
        v = "the rank constraint has substantial value"
    else:
        v = "the additional value of the rank constraint is limited"
    verdicts.append(dict(baseline=b, alternative=a, l2_reduction=r.l2_reduction,
                         seeds_improved=r.seeds_improved, gene_interval_lo=r.l2_diff_gene_lo,
                         gene_interval_hi=r.l2_diff_gene_hi, consistent=consistent, verdict=v))
    say(f"{b} vs {a}: L2 reduction {r.l2_reduction:+.2%}, {r.seeds_improved}/5 seeds improved, "
        f"gene-bootstrap interval of the L2 difference [{r.l2_diff_gene_lo:.3f}, "
        f"{r.l2_diff_gene_hi:.3f}] -> {v}")
pd.DataFrame(verdicts).to_csv(f"{OUT}/verdict.csv", index=False)

# ----------------------------------------------------------------------------- singular values
svt = []
for (seed, c), (s_all, s_top) in sv.items():
    for k in range(len(s_all)):
        svt.append(dict(seed=seed, condition=c, k=k + 1, sv_all_genes=s_all[k],
                        sv_top1000=s_top[k]))
svt = pd.DataFrame(svt)
svt.to_csv(f"{OUT}/singular_values.csv", index=False)
svm = svt.groupby(["condition", "k"]).sv_top1000.mean().unstack("condition")
eff = pd.DataFrame({
    "numerical_rank(>1e-6 of largest)": (svm > svm.iloc[0] * 1e-6).sum(),
    "nuclear_norm": svm.sum(), "frobenius_norm": np.sqrt((svm ** 2).sum()),
    "share_of_energy_in_top10": (svm.iloc[:10] ** 2).sum() / (svm ** 2).sum()}).loc[CONDS]
say("\n== estimated coefficient matrix on the 1,000 genes (mean over seeds)")
say(eff.round(4).to_string())
with open(f"{OUT}/report.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- figures
os.makedirs(FIG, exist_ok=True)

# 1 all ten conditions
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
order = CONDS[::-1]
for ax, col, lab in ((axes[0], "l2", "mean L2 distance (lower is better)"),
                     (axes[1], "pearson_delta", "mean Pearson delta (higher is better)")):
    v = summ.loc[order, col]
    bars = ax.barh([label(c) for c in order], v, color=[COLOR[c[0]] for c in order], height=0.7)
    for bar, c in zip(bars, order):
        if c[1] == "1":
            bar.set_alpha(0.45)
    ax.axvline(summ.loc["A1", col], color=INK, lw=0.8, ls=":")
    for k, x in enumerate(v):
        ax.text(x, k, f" {x:.3f}", va="center", fontsize=8)
    ax.set_xlabel(lab)
    ax.set_xlim(v.min() * 0.9 if col == "pearson_delta" else 0, v.max() * 1.08)
axes[0].set_title("Norman, 62 held-out pairs x 5 seeds; pale = fitted on singles only; "
                  "dotted = A1 (additive baseline)", fontsize=9, loc="left")
fig.savefig(f"{FIG}/ablation_accuracy.png")
plt.close(fig)

# 2 singles only vs singles + doubles
fig, ax = plt.subplots(figsize=(5.6, 4.2))
def spread(values, gap=0.024):
    """Label positions: the values, pushed apart to at least `gap`."""
    pos = {}
    last = -np.inf
    for m, v in sorted(values.items(), key=lambda kv: kv[1]):
        last = max(v, last + gap)
        pos[m] = last
    return pos


ends = [{m: summ.loc[m + d, "l2"] for m in MODEL} for d in "12"]
at = [spread(e) for e in ends]
for m in MODEL:
    y = [ends[0][m], ends[1][m]]
    ax.plot([0, 1], y, "-o", color=COLOR[m], lw=2, ms=7)
    ax.text(1.06, at[1][m], f"{MODEL[m]}  {y[1]:.3f}", va="center", fontsize=8)
    ax.text(-0.06, at[0][m], f"{y[0]:.3f}", va="center", ha="right", fontsize=8)
ax.set_xticks([0, 1], ["control + singles", "control + singles\n+ training doubles"])
ax.set_xlim(-0.25, 2.1)
ax.set_ylabel("mean L2 distance")
ax.set_title("Data used to estimate the coefficients", fontsize=9, loc="left")
fig.savefig(f"{FIG}/ablation_doubles.png")
plt.close(fig)

# 3 models, per seed
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, d, title in ((axes[0], "1", "fitted on control + singles"),
                     (axes[1], "2", "fitted on control + singles + training doubles")):
    for k, m in enumerate(MODEL):
        v = per_seed[m + d].to_numpy()
        ax.plot(np.full(5, k) + np.linspace(-0.12, 0.12, 5), v, "o", color=COLOR[m], ms=5,
                alpha=0.6)
        ax.plot([k - 0.25, k + 0.25], [v.mean()] * 2, color=COLOR[m], lw=2.5)
        ax.text(k, v.max() + 0.03, f"{v.mean():.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(5), ["OLS", "Ridge", "RRR", "Reduced\nrank ridge", "Low-rank\n(existing)"])
    ax.set_title(title, fontsize=9, loc="left")
axes[0].set_ylabel("mean L2 distance (dots: seeds, bar: mean)")
fig.savefig(f"{FIG}/ablation_models.png")
plt.close(fig)

# 4 rank vs CV error (best regularisation at every rank)
by_rank = cv.groupby(["condition", "seed", "rank"]).cv_mse.min().groupby(
    ["condition", "rank"]).mean().unstack("condition")
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for ax, d, title in ((axes[0], "1", "singles only"), (axes[1], "2", "singles + doubles")):
    for m in "CDE":
        ax.plot(by_rank.index, by_rank[m + d], "-o", color=COLOR[m], lw=2, ms=5, label=MODEL[m])
    for m in "AB":
        ax.axhline(by_rank[m + d].dropna().iloc[0], color=COLOR[m], lw=1.2, ls="--",
                   label=MODEL[m] + " (no rank)")
    ax.set_xscale("log")
    ax.set_xticks(list(by_rank.index), [str(r) for r in by_rank.index])
    ax.minorticks_off()
    ax.set_xlabel("rank (101 = no constraint)")
    ax.set_title(title, fontsize=9, loc="left")
axes[0].set_ylabel("CV error on the training doubles\n(MSE, 1,000 genes, mean of 5 seeds)")
axes[0].set_yscale("log")
axes[1].legend(frameon=False, fontsize=8)
fig.savefig(f"{FIG}/ablation_cv_rank.png")
plt.close(fig)

# 5 regularisation vs CV error
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for d, ls in (("1", ":"), ("2", "-")):
    tag = "singles + doubles" if d == "2" else "singles only"
    r = cv[cv.condition == "B" + d].groupby("reg").cv_mse.mean()
    axes[0].plot(r.index, r, ls, color=COLOR["B"], lw=2, label=f"Ridge, {tag}")
    dd = cv[cv.condition == "D" + d]
    r = dd.groupby(["seed", "reg"]).cv_mse.min().groupby("reg").mean()
    axes[0].plot(r.index, r, ls, color=COLOR["D"], lw=2, label=f"Reduced rank ridge (best rank), {tag}")
    axes[0].axhline(by_rank["A" + d].dropna().iloc[0], color=COLOR["A"], lw=1, ls=ls)
    e = cv[cv.condition == "E" + d]
    r = e.groupby(["seed", "reg"]).cv_mse.min().groupby("reg").mean()
    axes[1].plot(r.index, r, ls, color=COLOR["E"], lw=2, label=f"best rank, {tag}")
    axes[1].axhline(by_rank["A" + d].dropna().iloc[0], color=COLOR["A"], lw=1, ls=ls)
for ax, lab in ((axes[0], "lambda (penalty on the coefficients)"),
                (axes[1], "l2 (penalty on the factors, existing low-rank model)")):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(lab)
    ax.legend(frameon=False, fontsize=8)
axes[0].set_ylabel("CV error on the training doubles\n(MSE, 1,000 genes, mean of 5 seeds)")
axes[0].set_title("grey lines: OLS (dotted: singles only)", fontsize=9, loc="left")
fig.savefig(f"{FIG}/ablation_cv_reg.png")
plt.close(fig)

# 6 singular values of the estimated coefficient matrices
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for ax, d, title in ((axes[0], "1", "fitted on singles only"),
                     (axes[1], "2", "fitted on singles + doubles")):
    for m in MODEL:
        s = svm[m + d]
        s = s[s > svm.iloc[0].max() * 1e-6]
        ax.plot(s.index, s, color=COLOR[m], lw=2, label=MODEL[m])
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel("component")
    ax.set_title(title, fontsize=9, loc="left")
axes[0].set_ylabel("singular value of the main-effect matrix\n(1,000 genes x 101, mean of 5 seeds)")
axes[1].legend(frameon=False, fontsize=8)
fig.savefig(f"{FIG}/ablation_singular_values.png")
plt.close(fig)

# 7 ridge vs low-rank, pair by pair
fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
for ax, a in ((axes[0], "E2"), (axes[1], "D2")):
    x, y = uniq["l2"]["B2"], uniq["l2"][a]
    lim = [0, max(x.max(), y.max()) * 1.05]
    ax.plot(lim, lim, color="#888888", lw=0.8)
    ax.scatter(x, y, s=16, color=COLOR[a[0]], alpha=0.7, edgecolor="white", linewidth=0.4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("L2, B2 ridge")
    ax.set_ylabel(f"L2, {a} {MODEL[a[0]]}")
    ax.set_title(f"{(y < x).mean():.0%} of {len(x)} unique pairs below the diagonal "
                 f"(better than ridge)", fontsize=9, loc="left")
fig.savefig(f"{FIG}/ablation_pairs_ridge_vs_lowrank.png")
plt.close(fig)
print("figures written")
