"""Gate 2 (docs/go_no_go.md) and descriptive summaries of the synthetic benchmark."""
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 220)
COLORS = {"additive": "#444444", "lowrank_additive": "#8c6bb1", "independent": "#e08214",
          "shared": "#1f78b4"}
d = pd.read_csv("results/synthetic/heldout_pairs.csv")
key = ["scenario", "frac", "noise", "seed"]
pm = d.pivot_table(index=key, columns="method", values="pred_mse").reset_index()
im = d.pivot_table(index=key, columns="method", values="inter_mse").reset_index()
w = pm[key].copy()
w["vs_additive"] = 1 - pm["shared"] / pm["additive"]
w["vs_lowrank"] = 1 - pm["shared"] / pm["lowrank_additive"]
w["vs_independent"] = 1 - im["shared"] / im["independent"]
w["independent_vs_additive"] = 1 - pm["independent"] / pm["additive"]
w.to_csv("results/synthetic/reductions.csv", index=False)

summ = w.groupby(["scenario", "frac", "noise"]).agg(
    n=("seed", "size"),
    vs_additive=("vs_additive", "median"), vs_lowrank=("vs_lowrank", "median"),
    vs_independent=("vs_independent", "median"),
    independent_vs_additive=("independent_vs_additive", "median")).reset_index()
summ.to_csv("results/synthetic/summary.csv", index=False)
print("== median MSE reduction of the shared model on held-out pairs (1 = perfect, <0 = worse)")
print(summ.round(3).to_string(index=False))

gate = w[(w.scenario == "aligned") & (w.frac <= 0.2)]
print(f"\n== Gate 2 (aligned, 5-20% of pairs observed, n={len(gate)})")
verdicts = []
for name, col, thr in [("G2-a vs additive (non-additive response)", "vs_additive", 0.10),
                       ("G2-b vs low-rank matrix regression", "vs_lowrank", 0.05),
                       ("G2-c vs independent gene factors (interaction)", "vs_independent", 0.05)]:
    med, pos = gate[col].median(), (gate[col] > 0).mean()
    v = "PASS" if (med >= thr and pos >= 0.75) else ("FAIL" if med <= 0 else "INCONCLUSIVE")
    verdicts.append(v)
    print(f"{name}: median reduction {med:+.3f} (>= {thr}), positive in {pos:.0%} (>= 75%) -> {v}")
overall = ("PASS" if all(v == "PASS" for v in verdicts)
           else "FAIL" if "FAIL" in verdicts else "INCONCLUSIVE")
print("Gate 2:", overall)
by = gate.groupby(["frac", "noise"])[["vs_additive", "vs_lowrank", "vs_independent"]].median()
print("\nGate cells by condition (median):\n", by.round(3).to_string())
print("\nselected ranks (shared / independent):")
print(d[d.method.isin(["shared", "independent"])].groupby(["method", "rank"]).size().to_string())

scen = [s for s in ["aligned", "partial", "subspace", "unrelated", "fullrank", "none"]
        if s in set(d.scenario)]
fig, axes = plt.subplots(2, len(scen), figsize=(3.6 * len(scen), 6.5), sharex=True, sharey=True)
d["rel"] = d["pred_mse"] / d.groupby(key)["pred_mse"].transform(
    lambda s: s[d.loc[s.index, "method"] == "additive"].iloc[0])
for r, noise in enumerate(sorted(d.noise.unique())):
    for c, sc in enumerate(scen):
        ax = axes[r, c]
        for m in ("lowrank_additive", "independent", "shared"):
            g = d[(d.scenario == sc) & (d.noise == noise) & (d.method == m)]
            q = g.groupby("frac")["rel"].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index * 100, q[0.5], "o-", color=COLORS[m], label=m, ms=4)
            ax.fill_between(q.index * 100, q[0.25], q[0.75], color=COLORS[m], alpha=0.2)
        ax.axhline(1.0, color=COLORS["additive"], lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
        ax.minorticks_off()
        ax.set_title(f"{sc}, noise {noise}", fontsize=10)
        if r == 1:
            ax.set_xlabel("observed pairs (%)")
        if c == 0:
            ax.set_ylabel("held-out pair MSE\nrelative to additive")
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Synthetic data: prediction of unobserved pairs (median, IQR; dashed = additive)")
fig.tight_layout()
fig.savefig("figures/synthetic_heldout_pairs.png", dpi=130)
