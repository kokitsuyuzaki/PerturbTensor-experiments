"""Gate 3 (docs/go_no_go.md) on the Norman setting-A results."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 220)
d = pd.read_csv("results/real_data/norman_setting_a_pairs.csv")
pub = pd.read_csv("configs/norman_ahlmann_eltze_published_scores.csv")
per = d.groupby(["frac", "seed", "method"]).agg(
    l2=("l2", "mean"), mse=("mse", "mean"), pearson_delta=("pearson_delta", "mean"),
    gi_pearson=("gi_pearson", "mean"), mse_all=("mse_all_genes", "mean"),
    noise_floor=("noise_floor", "mean"), seconds=("seconds", "first")).reset_index()
w = per.pivot_table(index=["frac", "seed"], columns="method", values="mse")
for m in w.columns:
    per.loc[per.method == m, "red_vs_additive"] = (1 - w[m] / w["additive"]).reindex(
        pd.MultiIndex.from_frame(per.loc[per.method == m, ["frac", "seed"]])).to_numpy()
per.to_csv("results/real_data/norman_setting_a_seeds.csv", index=False)
summ = per.groupby(["frac", "method"]).agg(
    l2=("l2", "mean"), pearson_delta=("pearson_delta", "mean"), mse=("mse", "mean"),
    red_vs_additive=("red_vs_additive", "mean"), red_min=("red_vs_additive", "min"),
    red_max=("red_vs_additive", "max"), gi_pearson=("gi_pearson", "mean"),
    noise_floor=("noise_floor", "mean"), minutes=("seconds", lambda s: s.mean() / 60)
).reset_index().sort_values(["frac", "l2"], ascending=[False, True])
summ.to_csv("results/real_data/norman_setting_a_summary.csv", index=False)
print("== Norman, setting A: 62 held-out doubles x 5 seeds, top-1000 genes (mean over seeds)")
print(summ.round(4).to_string(index=False))
ref = pub.groupby("method")[["l2", "r2_delta"]].mean().round(3)
print("\npublished (Ahlmann-Eltze et al. 2025), same held-out pairs:\n", ref.to_string())
print("\nselected hyper-parameters:")
print(d.dropna(subset=["params"]).drop_duplicates(["seed", "frac", "method"]).groupby(
    ["frac", "method"])["params"].apply(lambda s: " ".join(s)).to_string())

full = per[per.frac == 1.0].set_index(["method", "seed"])
sh = full.loc["shared"]
res = {}
a = sh["red_vs_additive"]
res["G3-a"] = (a.mean() >= 0.10 and (a > 0).all()
               and sh["l2"].mean() < full.loc["additive"]["l2"].mean())
print(f"\nG3-a shared vs additive: MSE reduction mean {a.mean():+.3f} (>= 0.10), positive in "
      f"{(a > 0).sum()}/5 seeds (5/5); mean L2 {sh['l2'].mean():.3f} vs additive "
      f"{full.loc['additive']['l2'].mean():.3f} -> {'PASS' if res['G3-a'] else 'FAIL'}")
stat = ["quadratic_ridge", "lowrank_additive", "factorize_recover"]
best = min(stat, key=lambda m: full.loc[m]["mse"].mean())
b = 1 - sh["mse"] / full.loc[best]["mse"]
res["G3-b"] = b.mean() >= 0.05 and (b > 0).sum() >= 4
print(f"G3-b shared vs best statistical competitor ({best}): MSE reduction mean {b.mean():+.3f} "
      f"(>= 0.05), positive in {(b > 0).sum()}/5 (>= 4) -> {'PASS' if res['G3-b'] else 'FAIL'}")
res["G3-c"] = sh["l2"].mean() < 4.10 and sh["pearson_delta"].mean() > 0.631
print(f"G3-c shared vs GEARS (published 4.10 / 0.631): L2 {sh['l2'].mean():.3f}, Pearson delta "
      f"{sh['pearson_delta'].mean():.3f} -> {'PASS' if res['G3-c'] else 'FAIL'}")
gi = sh["gi_pearson"].mean()
res["G3-d"] = gi >= 0.3 and res["G3-a"]
print(f"G3-d interaction: mean Pearson(predicted Delta, observed Delta) {gi:.3f} (>= 0.3) and "
      f"G3-a -> {'PASS' if res['G3-d'] else 'FAIL'}")
ok_e = True
for frac in (0.25, 0.5):
    g = per[per.frac == frac].pivot_table(index="seed", columns="method", values="mse")
    e = 1 - g["shared"] / g["independent"]
    ok = e.mean() >= 0.05 and (e > 0).sum() >= 4
    ok_e &= ok
    print(f"G3-e shared vs independent at {int(frac * 100)}% of training doubles: MSE reduction "
          f"mean {e.mean():+.3f} (>= 0.05), positive in {(e > 0).sum()}/5 (>= 4) -> "
          f"{'PASS' if ok else 'FAIL'}")
res["G3-e"] = ok_e
verdict = ("FAIL" if not res["G3-a"] else "PASS" if all(res.values()) else "INCONCLUSIVE")
print("Gate 3:", verdict, res)

order = ["no_change", "additive", "quadratic_ridge", "factorize_recover", "lowrank_additive",
         "fm", "independent", "shared"]
colors = {"no_change": "#bbbbbb", "additive": "#444444", "quadratic_ridge": "#66a61e",
          "factorize_recover": "#a6761d", "lowrank_additive": "#8c6bb1", "fm": "#e7298a",
          "independent": "#e08214", "shared": "#1f78b4"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
g = per[per.frac == 1.0]
for k, m in enumerate(order):
    v = g[g.method == m]["l2"]
    axes[0].bar(k, v.mean(), color=colors[m])
    axes[0].plot([k] * len(v), v, "k.", ms=4)
x0 = len(order)
for k, (m, lab) in enumerate([("gears", "GEARS*"), ("scgpt", "scGPT*"), ("geneformer", "Geneformer*")]):
    v = pub[pub.method == m].groupby("seed")["l2"].mean()
    axes[0].bar(x0 + k, v.mean(), color="#dddddd", hatch="//", edgecolor="#888888")
    axes[0].plot([x0 + k] * len(v), v, "k.", ms=4)
axes[0].set_xticks(range(x0 + 3), order + ["GEARS*", "scGPT*", "Geneformer*"], rotation=40,
                   ha="right", fontsize=8)
axes[0].set_ylabel("L2 error on held-out doubles (top-1000 genes)")
axes[0].set_title("Norman, all training doubles (dots = seeds; * published values)")
for m in ("lowrank_additive", "fm", "independent", "shared"):
    s = per[per.method == m].groupby("frac")["red_vs_additive"]
    f = sorted(per.frac.unique())
    axes[1].errorbar(np.array(f) * 100, s.mean().reindex(f),
                     yerr=[s.mean().reindex(f) - s.min().reindex(f),
                           s.max().reindex(f) - s.mean().reindex(f)],
                     fmt="o-", color=colors[m], capsize=3, label=m)
axes[1].axhline(0, color="#444444", ls="--", lw=1)
axes[1].axhline(0.10, color="green", ls=":", lw=1, label="G3-a threshold")
axes[1].set_xlabel("training double perturbations used (%)")
axes[1].set_ylabel("MSE reduction relative to additive")
axes[1].set_title("Data efficiency (mean and range over seeds)")
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/norman_setting_a.png", dpi=130)
