"""GRN PoC on Norman: scores, strata, criteria A-E (docs/grn_PoC_criteria.md) and figures."""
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

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
OUT, PRED, FIG = "results/grn", "data/grn/pred", "figures"
DS = (2, 5, 10, 20)
REPS = {"shuffle": ["shuffle1", "shuffle2", "shuffle3"],
        "random": ["random1", "random2", "random3"]}
NEW = ["tfact", "shuffle", "random", "single_svd"]
ORDER = ["additive", "ols", "ridge", "nuclear", "bilinear_best", "bilinear_tfact", "pt",
         "tfact", "shuffle", "random", "single_svd"]
NAMES = {
    "additive": "1 Sum of single effects", "ols": "2 OLS, singles + doubles",
    "ridge": "3 Ridge, singles + doubles", "nuclear": "4 Nuclear-norm additive",
    "bilinear_best": "5 Bilinear regression, best",
    "bilinear_tfact": "6 Bilinear regression + TFActProfiler",
    "pt": "7 PerturbTensor (no features)", "tfact": "8 PerturbTensor + TFActProfiler H",
    "shuffle": "9 PerturbTensor + shuffled H", "random": "10 PerturbTensor + random H",
    "single_svd": "11 PerturbTensor + single-effect H"}
STRATA = ["all", "isolated", "degree1", "degree2+"]
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#333333"
COL = {"tfact": BLUE, "shuffle": ORANGE, "random": AQUA, "single_svd": "#8e5bd0", "pt": GREY}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130,
                     "savefig.bbox": "tight"})


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


# ------------------------------------------------------------------- per-pair table (new)
D = N.load()
top, ctrl, row, Y = D["top"], D["ctrl"][D["top"]], D["row"], D["Y"]
fits = pd.read_csv(f"{OUT}/fits.csv")
rows = []
for seed in range(1, 6):
    test = [N.label_of(p, row) for p in D["heldout"][str(seed)]]
    train = [c for c in D["doubles"] if c not in set(test)]
    deg = collections.Counter(g for c in train for g in c.split("+"))
    te = [row[c] for c in test]
    si = [row[D["single"][c.split("+")[0]]] for c in test]
    sj = [row[D["single"][c.split("+")[1]]] for c in test]
    obs = Y[te][:, top]
    d_obs = obs - ((Y[si] + Y[sj])[:, top] - ctrl)
    for f in fits[fits.seed == seed].itertuples():
        z = np.load(f"{PRED}/seed{seed}_{f.kind}_d{f.d}.npz")
        assert list(z["pairs"]) == test
        pred, delta = z["pred"].astype(float), z["delta"].astype(float)
        for q, label in enumerate(test):
            e, de = pred[q] - obs[q], delta[q] - d_obs[q]
            zero = bool(np.abs(delta[q]).max() <= 1e-5)  # below float32 resolution
            a, b = label.split("+")
            rows.append(dict(
                seed=seed, kind=f.kind, d=f.d, selected=f.selected, pair=label,
                l2=float(np.sqrt((e ** 2).sum())), mse=float((e ** 2).mean()),
                rmse=float(np.sqrt((e ** 2).mean())),
                pearson_delta=pearson(pred[q] - ctrl, obs[q] - ctrl),
                delta_mse=float((de ** 2).mean()),
                delta_pearson=np.nan if zero else pearson(delta[q], d_obs[q]),
                delta_pred_ms=float((delta[q] ** 2).mean()), zero_interaction=zero,
                delta_obs_ms=float((d_obs[q] ** 2).mean()), deg_min=min(deg[a], deg[b])))
new = pd.DataFrame(rows)
new.to_csv(f"{OUT}/pairs_all_d.csv.gz", index=False)

# ------------------------------------------------------------------- one table, models 1-11
fin = pd.read_csv("results/final/pairs.csv")
abl = pd.read_csv("results/ablation/pairs.csv")
bil = pd.read_csv("results/bilinear/pairs.csv.gz")
bil = bil[(bil.data == 2) & (bil.kind == "selected")]
cols = ["seed", "pair", "l2", "mse", "rmse", "pearson_delta"]
ref = {"additive": fin[fin.method == "additive"], "ols": abl[abl.condition == "A2"],
       "ridge": abl[abl.condition == "B2"], "nuclear": fin[fin.method == "lowrank_additive"],
       "bilinear_best": bil[(bil.g == "svd") & (bil.h == "I")],
       "bilinear_tfact": bil[(bil.g == "I") & (bil.h == "tf_raw")],
       "pt": fin[fin.method == "pt_cv"]}
base = new[(new.kind == "tfact") & new.selected][["seed", "pair", "delta_obs_ms", "deg_min"]]
parts = []
for m, t in ref.items():
    t = t[cols].merge(base, on=["seed", "pair"], validate="one_to_one")
    assert len(t) == 310, (m, len(t))
    if m == "pt":
        extra = fin[fin.method == "pt_cv"][["seed", "pair", "delta_mse", "delta_pearson",
                                            "zero_interaction", "delta_pred_ms"]]
        t = t.merge(extra, on=["seed", "pair"])
    else:  # additive in the perturbations: the predicted interaction is identically zero
        t = t.assign(delta_mse=t.delta_obs_ms, delta_pearson=np.nan, zero_interaction=True,
                     delta_pred_ms=0.0)
    parts.append(t.assign(model=m, rep=m))
sel = new[new.selected]
for m in NEW:
    for k in REPS.get(m, [m]):
        parts.append(sel[sel.kind == k].drop(columns=["kind", "selected"]).assign(model=m, rep=k))
pairs = pd.concat(parts, ignore_index=True)
pairs["stratum"] = np.where(pairs.deg_min == 0, "isolated",
                            np.where(pairs.deg_min == 1, "degree1", "degree2+"))
pairs.to_csv(f"{OUT}/pairs.csv", index=False)
chk = pairs[pairs.model == "additive"]
assert abs(chk.l2.mean() - 2.7658) < 1e-3 and np.allclose(chk.delta_mse, chk.delta_obs_ms)
# one value per evaluation and model (controls: mean of the 3 replicates)
num = ["l2", "mse", "rmse", "pearson_delta", "delta_mse", "delta_pearson", "delta_pred_ms",
       "zero_interaction", "delta_obs_ms"]
ev = pairs.assign(zero_interaction=pairs.zero_interaction.astype(float)).groupby(
    ["model", "seed", "pair", "stratum"])[num].mean().reset_index()


def summarise(t):
    out = t.groupby("model").agg(
        n=("l2", "size"), l2=("l2", "mean"), mse=("mse", "mean"), rmse=("rmse", "mean"),
        pearson_delta=("pearson_delta", "mean"), delta_mse=("delta_mse", "mean"),
        delta_pearson=("delta_pearson", "mean"), delta_obs_ms=("delta_obs_ms", "mean"),
        share_zero_interaction=("zero_interaction", "mean"),
        delta_pred_ms=("delta_pred_ms", "mean"))
    out["delta_mse_reduction_vs_zero"] = 1 - out.delta_mse / out.delta_obs_ms
    return out.reindex(ORDER)


summ = summarise(ev)
# parameters and time of the new models
cv = pd.read_csv(f"{OUT}/cv.csv")
fsel = fits[fits.selected].copy()
fsel["model"] = fsel.kind.str.replace(r"\d$", "", regex=True)
cv["model"] = cv.kind.str.replace(r"\d$", "", regex=True)
n_rep = {m: len(REPS.get(m, [m])) for m in NEW}
for m in NEW:
    g = fsel[fsel.model == m]
    summ.loc[m, "n_parameters"] = g.n_parameters.mean()
    summ.loc[m, "n_parameters_pair_factors"] = g.n_parameters_pair_factors.mean()
    summ.loc[m, "seconds_final_fit"] = g.seconds_final.mean()
    c = cv[cv.model == m].drop_duplicates(["seed", "kind", "d", "family", "params"])
    summ.loc[m, "cpu_hours_cv"] = c.seconds.sum() / 3600 / n_rep[m]
summ.insert(0, "name", [NAMES[m] for m in summ.index])
summ.to_csv(f"{OUT}/summary.csv")
print("== Norman, 62 held-out doubles x 5 seeds, 1,000 genes (controls 9, 10: mean of 3 "
      "replicates)")
print(summ.drop(columns=["n", "delta_obs_ms"]).round(5).to_string())

by = []
for s in STRATA:
    t = ev if s == "all" else ev[ev.stratum == s]
    by.append(summarise(t).assign(stratum=s))
by = pd.concat(by).reset_index().set_index(["stratum", "model"])
by.to_csv(f"{OUT}/by_stratum.csv")
print("\n== by stratum of the training-pair graph")
print(by[["n", "l2", "delta_mse", "delta_mse_reduction_vs_zero", "delta_pearson",
          "share_zero_interaction"]].round(5).to_string())

reps = pairs[pairs.model.isin(NEW)].groupby(["model", "rep"]).agg(
    l2=("l2", "mean"), delta_mse=("delta_mse", "mean"), delta_obs_ms=("delta_obs_ms", "mean"),
    share_zero_interaction=("zero_interaction", "mean"))
reps["delta_mse_reduction_vs_zero"] = 1 - reps.delta_mse / reps.delta_obs_ms
reps.to_csv(f"{OUT}/replicates.csv")
print("\n== every feature basis separately")
print(reps.round(5).to_string())

print("\n== selected settings (d, rank, L2, estimation) per seed")
fsel["setting"] = ("d=" + fsel.d.astype(str) + " " + fsel.params + " "
                   + fsel.method.str.replace("pt_", ""))
print(fsel.pivot(index="kind", columns="seed", values="setting").to_string())
fsel.to_csv(f"{OUT}/selected.csv", index=False)

# per-d results (descriptive)
per_d = new.groupby(["kind", "d"]).agg(l2=("l2", "mean"), delta_mse=("delta_mse", "mean"),
                                       delta_obs_ms=("delta_obs_ms", "mean"),
                                       share_zero_interaction=("zero_interaction", "mean"))
per_d["delta_mse_reduction_vs_zero"] = 1 - per_d.delta_mse / per_d.delta_obs_ms
per_d["cv_mse"] = fits.groupby(["kind", "d"]).cv_mse.mean()
per_d.to_csv(f"{OUT}/by_dimension.csv")
print("\n== by feature dimension d (best setting of every d by CV; not used for the verdict)")
print(per_d.round(5).to_string())
fcv = pd.read_csv("results/final/cv.csv")
cv_ref = {m: fcv[fcv.method == m].groupby("seed").cv_mse.min().mean()
          for m in ("lowrank_additive", "pt_joint", "pt_two_stage", "pt_two_stage_refine")}
print("CV error of reference models (final PoC, mean over seeds of the best grid point):",
      {k: round(v, 6) for k, v in cv_ref.items()})

# ------------------------------------------------------------------- comparisons, bootstrap
wide = {c: ev.pivot_table(index=["seed", "pair"], columns="model", values=c)
        for c in ("l2", "delta_mse", "mse")}
wide["delta_mse"]["zero"] = ev[ev.model == "additive"].set_index(["seed", "pair"]).delta_obs_ms
strat = ev[ev.model == "additive"].set_index(["seed", "pair"]).stratum
COMP = [("E1", "delta_mse", "zero", "interaction MSE vs zero interaction"),
        ("E2", "l2", "nuclear", "mean L2 vs nuclear-norm additive (model 4)"),
        ("E3", "delta_mse", "shuffle", "interaction MSE vs shuffled H (model 9)"),
        ("E4", "delta_mse", "random", "interaction MSE vs random H (model 10)"),
        ("E5", "delta_mse", "single_svd", "interaction MSE vs single-effect H (model 11)"),
        ("-", "delta_mse", "pt", "interaction MSE vs PerturbTensor without features (model 7)"),
        ("-", "l2", "pt", "mean L2 vs PerturbTensor without features (model 7)"),
        ("-", "l2", "shuffle", "mean L2 vs shuffled H"),
        ("-", "l2", "random", "mean L2 vs random H"),
        ("-", "l2", "single_svd", "mean L2 vs single-effect H"),
        ("-", "l2", "bilinear_tfact", "mean L2 vs bilinear + TFActProfiler (model 6)")]
rng = np.random.default_rng(0)


def compare(col, target, other, index=None):
    """Paired difference other - target (positive = target better), per seed and bootstrap."""
    w = wide[col] if index is None else wide[col].loc[index]
    diff = (w[other] - w[target])
    per_seed = diff.groupby("seed").mean()
    u = diff.groupby("pair").mean()
    uo = w[other].groupby("pair").mean()
    genes = sorted({g for p in u.index for g in p.split("+")})
    gi = {g: k for k, g in enumerate(genes)}
    ia = np.array([gi[p.split("+")[0]] for p in u.index])
    ib = np.array([gi[p.split("+")[1]] for p in u.index])
    boot = []
    for _ in range(5000):
        mult = np.bincount(rng.integers(0, len(genes), len(genes)), minlength=len(genes))
        wt = (mult[ia] * mult[ib]).astype(float)
        if wt.sum() > 0:
            boot.append((wt * u.to_numpy()).sum() / wt.sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(metric=col, target=target, other=other, n=len(diff),
                mean_target=float(w[target].mean()), mean_other=float(w[other].mean()),
                reduction=float(1 - w[target].mean() / w[other].mean()),
                diff=float(diff.mean()), diff_unique_pairs=float(u.mean()),
                ci_low=float(lo), ci_high=float(hi),
                seeds_improved=int((per_seed > 0).sum()),
                per_seed=" ".join(f"{v:+.5f}" for v in per_seed),
                ci_excludes_zero_improved=bool(lo > 0))


comp = []
for tag, col, other, label in COMP:
    comp.append(dict(id=tag, comparison=label, **compare(col, "tfact", other)))
# parameter reduction without biological information: controls vs the unrestricted model
for m in ("shuffle", "random", "single_svd"):
    for col in ("delta_mse", "l2"):
        comp.append(dict(id="-", comparison=f"{col}: {m} H vs PerturbTensor without features",
                         **compare(col, m, "pt")))
    comp.append(dict(id="-", comparison=f"delta_mse: {m} H vs zero interaction",
                     **compare("delta_mse", m, "zero")))
comp.append(dict(id="-", comparison="delta_mse: PerturbTensor without features vs zero",
                 **compare("delta_mse", "pt", "zero")))
iso = strat.index[strat == "isolated"]
comp.append(dict(id="D", comparison="interaction MSE vs zero, pairs with an isolated gene",
                 **compare("delta_mse", "tfact", "zero", iso)))
comp = pd.DataFrame(comp)
comp.to_csv(f"{OUT}/comparisons.csv", index=False)
print("\n== paired comparisons (difference = other - target; positive = target better; "
      "gene-level bootstrap 95% interval)")
print(comp.drop(columns=["metric", "n", "diff_unique_pairs"]).round(5).to_string(index=False))

# ------------------------------------------------------------------- criteria
c = comp.set_index("id")
red = {o: float(comp[(comp.target == "tfact") & (comp.other == o)
                     & (comp.metric == "delta_mse") & (comp.n == 310)].reduction.iloc[0])
       for o in ("zero", "shuffle", "random", "single_svd")}
e_ok = {k: bool(c.loc[k, "seeds_improved"] == 5 and c.loc[k, "ci_excludes_zero_improved"])
        for k in ("E1", "E2", "E3", "E4", "E5")}
crit = [
    ("A", "interaction MSE reduction vs zero interaction >= 10%", red["zero"],
     red["zero"] >= 0.10),
    ("B", "mean L2 <= 2.157", summ.l2["tfact"], summ.l2["tfact"] <= 2.157),
    ("C", "interaction MSE reduction vs shuffled H >= 5%", red["shuffle"], red["shuffle"] >= 0.05),
    ("C", "interaction MSE reduction vs random H >= 5%", red["random"], red["random"] >= 0.05),
    ("C", "interaction MSE reduction vs single-effect H >= 5%", red["single_svd"],
     red["single_svd"] >= 0.05),
    ("D", "pairs with an isolated gene: interaction MSE reduction vs zero >= 10%",
     c.loc["D", "reduction"], c.loc["D", "reduction"] >= 0.10),
] + [("E", f"{k}: improved in 5 seeds and interval excludes 0 ({c.loc[k, 'comparison']})",
      c.loc[k, "seeds_improved"], e_ok[k]) for k in e_ok]
crit = pd.DataFrame(crit, columns=["criterion", "condition", "value", "met"])
crit["criterion_met"] = crit.criterion.map(crit.groupby("criterion").met.all())
crit.to_csv(f"{OUT}/criteria.csv", index=False)
print("\n== criteria (model 8: PerturbTensor + TFActProfiler H, CV choice)")
print(crit.round(5).to_string(index=False))
verdict = bool(crit.met.all())
print("\nVERDICT:", "all criteria met -> consider continuing" if verdict
      else "criteria not met -> the study ends",
      dict(crit.groupby("criterion").met.all()))

# ------------------------------------------------------------------- figures
ps = ev.groupby(["model", "seed"])[["l2", "delta_mse", "delta_obs_ms"]].mean().reset_index()
ps["red"] = 1 - ps.delta_mse / ps.delta_obs_ms

fig, ax = plt.subplots(figsize=(7.2, 4.2))
for y, m in enumerate(ORDER[::-1]):
    v = ps[ps.model == m].l2
    colr = COL.get(m, GREY) if m in NEW else (GREY if m != "nuclear" else INK)
    ax.scatter(v, np.full(len(v), y), s=12, color=colr, alpha=0.45, linewidths=0)
    ax.scatter([summ.l2[m]], [y], s=60, color=colr, edgecolors="white", linewidths=1.2, zorder=3)
    ax.text(summ.l2[ORDER].max() + 0.13, y, f"{summ.l2[m]:.3f}", va="center", fontsize=8)
ax.axvline(2.157, color=INK, lw=0.8, ls=(0, (3, 3)))
ax.text(2.157, len(ORDER) - 0.35, "criterion B: 2.157", fontsize=7.5, ha="center")
ax.set_yticks(range(len(ORDER)), [NAMES[m] for m in ORDER[::-1]])
ax.set_xlabel("Mean L2 on held-out doubles (large dot = mean, small dots = seeds)")
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
fig.savefig(f"{FIG}/grn_accuracy.png")
plt.close(fig)

inter = ["pt", "tfact", "shuffle", "random", "single_svd"]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
for ax, s in zip(axes, STRATA):
    t = ev if s == "all" else ev[ev.stratum == s]
    g = t.groupby(["model", "seed"])[["delta_mse", "delta_obs_ms"]].mean()
    g["red"] = 100 * (1 - g.delta_mse / g.delta_obs_ms)
    tot = t.groupby("model")[["delta_mse", "delta_obs_ms"]].mean()
    for x, m in enumerate(inter):
        v = g.loc[m].red
        ax.scatter(np.full(len(v), x), v, s=12, color=COL[m], alpha=0.45, linewidths=0)
        ax.scatter([x], [100 * (1 - tot.delta_mse[m] / tot.delta_obs_ms[m])], s=60, color=COL[m],
                   edgecolors="white", linewidths=1.2, zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(10, color=INK, lw=0.8, ls=(0, (3, 3)))
    n = t[t.model == "tfact"].shape[0]
    title = {"all": "All pairs", "isolated": "With an isolated gene",
             "degree1": "No isolated, a degree-1 gene", "degree2+": "Both genes degree 2+"}[s]
    ax.set_title(f"{title} (n = {n})", fontsize=9, loc="left")
    ax.set_xticks(range(len(inter)), ["7 none", "8 TFAct", "9 shuffled", "10 random",
                                      "11 single"], rotation=30, ha="right")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Reduction of interaction MSE\nrelative to predicting zero (%)")
axes[0].text(-0.4, 10.4, "criterion: 10%", fontsize=7.5)
fig.savefig(f"{FIG}/grn_interaction.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
pd_ = per_d.reset_index()
pd_["model"] = pd_.kind.str.replace(r"\d$", "", regex=True)
gd = pd_.groupby(["model", "d"])[["cv_mse", "delta_mse_reduction_vs_zero"]].mean()
for m in NEW:
    axes[0].plot(range(4), gd.loc[m].cv_mse * 1e3, color=COL[m], lw=2, marker="o", ms=5,
                 label=NAMES[m].split(" ", 1)[1].replace("PerturbTensor + ", ""))
    axes[1].plot(range(4), 100 * gd.loc[m].delta_mse_reduction_vs_zero, color=COL[m], lw=2,
                 marker="o", ms=5)
axes[0].axhline(cv_ref["lowrank_additive"] * 1e3, color=INK, lw=0.8, ls=(0, (3, 3)))
axes[0].text(3, cv_ref["lowrank_additive"] * 1e3, "nuclear-norm additive", fontsize=7.5,
             ha="right", va="bottom")
axes[1].axhline(0, color=INK, lw=0.8)
for ax in axes:
    ax.set_xticks(range(4), DS)
    ax.set_xlabel("Feature dimension d")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("CV error within training doubles (MSE x 1,000)")
axes[1].set_ylabel("Held-out pairs: reduction of\ninteraction MSE vs zero (%)")
axes[0].legend(frameon=False, fontsize=8)
fig.savefig(f"{FIG}/grn_dimension.png")
plt.close(fig)

if os.path.exists(f"{OUT}/identifiability.csv"):
    idf = pd.read_csv(f"{OUT}/identifiability.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, s in zip(axes, ["isolated", "degree1", "degree2+"]):
        g = idf.groupby(["kind", "d", "rank"])[f"determined_{s}"].mean()
        ranks = sorted(idf["rank"].unique())
        ax.plot(range(len(ranks)), 100 * g.loc["unrestricted"].droplevel(0).reindex(ranks),
                color=GREY, lw=2, marker="o", ms=4, label="no features (d = 101)")
        for d, ls in zip(DS, ["-", "--", "-.", ":"]):
            ax.plot(range(len(ranks)), 100 * g.loc[("tfact", d)].reindex(ranks), color=BLUE,
                    lw=2, ls=ls, marker="o", ms=4, label=f"TFActProfiler H, d = {d}")
        ax.set_xticks(range(len(ranks)), ranks)
        ax.set_xlabel("Rank R")
        ax.set_title({"isolated": "Test pairs with an isolated gene",
                      "degree1": "No isolated, a degree-1 gene",
                      "degree2+": "Both genes degree 2+"}[s], fontsize=9, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test pairs locally determined\nby the training pairs (%)")
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.savefig(f"{FIG}/grn_identifiability.png")
    plt.close(fig)
