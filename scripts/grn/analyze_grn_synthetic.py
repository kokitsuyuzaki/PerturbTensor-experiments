"""Synthetic check of the feature-restricted model: tables, criterion and figure."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 250)
OUT, FIG = "results/grn", "figures"
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130,
                     "savefig.bbox": "tight"})
NAMES = {"none": "No features", "features": "Features (H)", "shuffled": "Shuffled features",
         "random": "Random basis"}
COL = {"none": GREY, "features": BLUE, "shuffled": ORANGE, "random": AQUA}
SC = {"in_span": "A: W inside span(H)", "partial": "B: half inside",
      "unrelated": "C: unrelated to H", "none": "D: no interaction"}

df = pd.read_csv(f"{OUT}/synthetic.csv")
main = df[df.variant == "pt_two_stage_refine"]
key = ["scenario", "frac", "isolated", "noise", "method"]
cell = main.groupby(key)[["rel_isolated", "rel_seen", "mse_isolated", "mse_seen",
                          "locally_determined"]].median().reset_index()
cell.to_csv(f"{OUT}/synthetic_summary.csv", index=False)

print("== median relative squared error of the interaction (0 predicted = 1), over all "
      "conditions with isolated perturbations")
t = main[main.isolated > 0].groupby(["scenario", "method"])[["rel_isolated", "rel_seen"]].median()
print(t.round(3).unstack("method").to_string())
print("\n== scenario D (no interaction): mean squared predicted interaction on isolated pairs")
print(main[(main.scenario == "none") & (main.isolated > 0)].groupby(["noise", "method"])
      .pred_ms_isolated.median().unstack("method").round(5).to_string())

print("\n== scenario A by noise / observed share / isolated share: pairs with an isolated "
      "perturbation, feature model")
a = main[(main.scenario == "in_span") & (main.method == "features") & (main.isolated > 0)]
print(a.pivot_table(index=["noise", "frac"], columns="isolated", values="rel_isolated",
                    aggfunc="median").round(4).to_string())
print("\n== scenario A: estimation methods of the feature model (median over all conditions)")
v = df[(df.scenario == "in_span") & (df.method == "features")]
print(v.groupby(["noise", "variant"])[["rel_isolated", "rel_seen"]].median().round(4)
      .unstack("variant").to_string())

crit = main[(main.scenario == "in_span") & (main.method == "features") & (main.noise == 0.05)
            & (main.frac == 1.0) & (main.isolated == 0.25)]
val = float(crit.rel_isolated.median())
print(f"\nCRITERION (A, noise 0.05, all inner pairs, 25% isolated): median relative error on "
      f"isolated pairs = {val:.5f} over {len(crit)} data sets "
      f"(max {crit.rel_isolated.max():.5f}); required < 0.05 -> "
      f"{'MET: proceed to the real data' if val < 0.05 else 'NOT MET: stop'}")
pd.DataFrame([dict(criterion="synthetic A recovery on isolated pairs", value=val,
                   threshold=0.05, met=val < 0.05, n=len(crit))]).to_csv(
    f"{OUT}/synthetic_criterion.csv", index=False)

# figure: isolated-pair error by scenario and noise (25% isolated, half of inner pairs observed)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
sub = main[(main.isolated == 0.25) & (main.frac == 0.5) & (main.scenario != "none")]
for ax, (sc, g) in zip(axes, [(s, sub[sub.scenario == s]) for s in list(SC)[:3]]):
    noises = sorted(g.noise.unique())
    for k, m in enumerate(NAMES):
        gm = g[g.method == m]
        med = [gm[gm.noise == nz].rel_isolated.median() for nz in noises]
        xs = np.arange(len(noises)) + (k - 1.5) * 0.18
        for x, nz in zip(xs, noises):
            pts = gm[gm.noise == nz].rel_isolated
            ax.scatter(np.full(len(pts), x), pts, s=9, color=COL[m], alpha=0.35, linewidths=0)
        ax.scatter(xs, med, s=42, color=COL[m], edgecolors="white", linewidths=1,
                   label=NAMES[m], zorder=3)
    ax.axhline(1, color=INK, lw=0.8, ls=(0, (3, 3)))
    ax.set_xticks(range(len(noises)), [f"{nz:g}" for nz in noises])
    ax.set_xlabel("Noise s.d.")
    ax.set_title(SC[sc], fontsize=9, loc="left")
    ax.set_yscale("log")
axes[0].set_ylabel("Relative squared error of the interaction\n"
                   "(pairs with an isolated perturbation)")
axes[0].text(-0.45, 1.08, "zero prediction", fontsize=7.5, va="bottom")
axes[2].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Synthetic data: 25% isolated perturbations, half of the other pairs observed "
             "(large dots = median of 5 data sets)", fontsize=9, x=0.02, ha="left")
fig.savefig(f"{FIG}/grn_synthetic.png")
