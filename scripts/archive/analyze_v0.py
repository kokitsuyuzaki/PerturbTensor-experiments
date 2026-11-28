"""Summaries, figures and the pre-registered Go/No-Go checks (PROTOCOL.md)."""
import glob
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 200)
COLORS = {"control": "#999999", "additive": "#444444", "lowrank_additive": "#8c6bb1",
          "independent": "#e08214", "shared": "#1f78b4"}


def stage_a(path="results/synthetic.csv"):
    d = pd.read_csv(path)
    w = d.pivot_table(index=["scenario", "frac", "noise", "seed"], columns="method",
                      values="inter_err").reset_index()
    w["ratio"] = w["shared"] / w["independent"]
    w["win"] = w["shared"] < w["independent"]
    summ = w.groupby(["scenario", "frac", "noise"]).agg(
        n=("win", "size"), shared=("shared", "median"), independent=("independent", "median"),
        ratio=("ratio", "median"), win_rate=("win", "mean")).reset_index()
    summ.to_csv("results/synthetic_summary.csv", index=False)
    print("== Stage A: median relative interaction error on held-out pairs (1.0 = additive)")
    print(summ.round(3).to_string(index=False))
    gate = w[(w.scenario == "aligned") & (w.frac <= 0.2)]
    win, ratio = gate["win"].mean(), gate["ratio"].median()
    ok = win >= 0.7 and ratio <= 0.8
    print(f"\nGate A (aligned, 5-20% pairs, n={len(gate)}): win rate {win:.2f} (>= 0.70), "
          f"median error ratio {ratio:.3f} (<= 0.80) -> {'GO' if ok else 'NO-GO'}")
    for sc in ("partial", "subspace", "unrelated"):
        g = w[(w.scenario == sc) & (w.frac <= 0.2)]
        print(f"  descriptive {sc:9s}: win rate {g['win'].mean():.2f}, "
              f"median ratio {g['ratio'].median():.3f}")
    rk = d[d.method.isin(["shared", "independent"])].groupby(["method", "rank"]).size()
    print("\nselected ranks:\n", rk.to_string())

    scen = ["aligned", "partial", "subspace", "unrelated"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True, sharey=True)
    for r, noise in enumerate(sorted(d.noise.unique())):
        for c, sc in enumerate(scen):
            ax = axes[r, c]
            for m in ("independent", "shared"):
                g = d[(d.scenario == sc) & (d.noise == noise) & (d.method == m)]
                q = g.groupby("frac")["inter_err"].quantile([0.25, 0.5, 0.75]).unstack()
                ax.plot(q.index * 100, q[0.5], "o-", color=COLORS[m], label=m)
                ax.fill_between(q.index * 100, q[0.25], q[0.75], color=COLORS[m], alpha=0.2)
            ax.axhline(1.0, color="#444444", lw=1, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{sc}, noise {noise}")
            if r == 1:
                ax.set_xlabel("observed pairs (%)")
            if c == 0:
                ax.set_ylabel("relative interaction error\n(held-out pairs)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Stage A: shared vs independent gene factors (median, IQR; dashed = additive)")
    fig.tight_layout()
    fig.savefig("figures/synthetic.png", dpi=130)
    return ok


def stage_b(pattern="results/norman*_pairs.csv"):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)
    d = d.drop_duplicates(["seed", "frac", "method", "pair"])
    per = d.groupby(["frac", "seed", "method"]).agg(
        mse=("mse", "mean"), mse_top20=("mse_top20", "mean"), pearson=("pearson_delta", "mean"),
        noise_floor=("noise_floor", "mean"), n_pairs=("pair", "size")).reset_index()
    add = per[per.method == "additive"].set_index(["frac", "seed"])["mse"]
    per["rel_improvement"] = 1 - per["mse"] / add.reindex(
        pd.MultiIndex.from_frame(per[["frac", "seed"]])).to_numpy()
    per.to_csv("results/norman_splits.csv", index=False)
    summ = per.groupby(["frac", "method"]).agg(
        splits=("seed", "size"), mse=("mse", "mean"), rel_improvement=("rel_improvement", "mean"),
        rel_min=("rel_improvement", "min"), rel_max=("rel_improvement", "max"),
        mse_top20=("mse_top20", "mean"), pearson=("pearson", "mean"),
        noise_floor=("noise_floor", "mean")).reset_index()
    summ.to_csv("results/norman_summary.csv", index=False)
    print("\n== Stage B: Norman, held-out double perturbations (mean over splits)")
    print(summ.round(5).to_string(index=False))
    sel = d[d.method.isin(["shared", "independent", "lowrank_additive"])].drop_duplicates(
        ["seed", "frac", "method"])
    print("\nselected (rank, l2) per split:")
    print(sel.groupby(["frac", "method"]).apply(
        lambda g: sorted(zip(g["rank"].astype(int), g["l2"])), include_groups=False).to_string())

    w = per.pivot_table(index=["frac", "seed"], columns="method", values="mse")
    full = per[(per.frac == 1.0) & (per.method == "shared")]["rel_improvement"]
    b1 = full.mean() >= 0.05 and (full > 0).sum() >= 4
    print(f"\nGate B1 (shared vs additive, 100% pairs): mean improvement {full.mean():+.3f} "
          f"(>= 0.05), positive in {(full > 0).sum()}/{len(full)} splits -> "
          f"{'PASS' if b1 else 'FAIL'}")
    b2 = True
    for frac in (0.25, 0.5):
        g = w.loc[frac]
        gain = 1 - g["shared"] / g["independent"]
        ok = gain.mean() >= 0.02 and (gain > 0).sum() >= 4
        b2 &= ok
        print(f"Gate B2 (shared vs independent, {int(frac * 100)}% pairs): mean gain "
              f"{gain.mean():+.3f} (>= 0.02), positive in {(gain > 0).sum()}/{len(gain)} "
              f"splits -> {'PASS' if ok else 'FAIL'}")
    verdict = "GO" if (b1 and b2) else ("CONDITIONAL NO-GO" if b1 else "NO-GO")
    print("Stage B verdict:", verdict)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    methods = ["additive", "lowrank_additive", "independent", "shared"]
    fracs = sorted(per.frac.unique())
    width = 0.2
    for k, m in enumerate(methods):
        g = per[per.method == m]
        mean = g.groupby("frac")["mse"].mean().reindex(fracs)
        xs = np.arange(len(fracs)) + (k - 1.5) * width
        axes[0].bar(xs, mean, width, color=COLORS[m], label=m)
        for x, f in zip(xs, fracs):
            axes[0].plot([x] * (g.frac == f).sum(), g[g.frac == f]["mse"], "k.", ms=4)
    floor = per.groupby("frac")["noise_floor"].mean().reindex(fracs).mean()
    axes[0].axhline(floor, color="red", ls=":", lw=1, label="measurement noise")
    axes[0].set_xticks(np.arange(len(fracs)), [f"{int(f * 100)}%" for f in fracs])
    axes[0].set_xlabel("training double perturbations used")
    axes[0].set_ylabel("MSE on held-out doubles (all genes)")
    axes[0].set_title("Norman: prediction error (dots = splits)")
    axes[0].legend(frameon=False, fontsize=8)
    for m in ("lowrank_additive", "independent", "shared"):
        g = per[per.method == m].groupby("frac")["rel_improvement"]
        axes[1].errorbar([f * 100 for f in fracs], g.mean().reindex(fracs),
                         yerr=[g.mean().reindex(fracs) - g.min().reindex(fracs),
                               g.max().reindex(fracs) - g.mean().reindex(fracs)],
                         fmt="o-", color=COLORS[m], capsize=3, label=m)
    axes[1].axhline(0, color="#444444", lw=1, ls="--")
    axes[1].axhline(0.05, color="green", lw=1, ls=":", label="Gate B1 threshold")
    axes[1].set_xlabel("training double perturbations used (%)")
    axes[1].set_ylabel("improvement over additive (1 - MSE ratio)")
    axes[1].set_title("Relative to the additive model (mean, range over splits)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/norman.png", dpi=130)
    return verdict


if __name__ == "__main__":
    what = sys.argv[1:] or ["a", "b"]
    if "a" in what:
        stage_a()
    if "b" in what:
        stage_b()
