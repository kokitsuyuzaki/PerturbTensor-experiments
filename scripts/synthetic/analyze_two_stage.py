"""Gate 2 re-evaluation with two-stage estimation: verdict and cause analysis.

The formal candidate is `two_stage_cv` (docs/go_no_go.md, addendum).  Everything else is
diagnostic.  Baselines are reused from results/synthetic/heldout_pairs.csv."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
key = ["scenario", "frac", "noise", "seed"]
old = pd.read_csv("results/synthetic/heldout_pairs.csv")
new = pd.read_csv("results/synthetic/two_stage.csv")
diag = pd.read_csv("results/synthetic/two_stage_diagnostics.csv")
d = pd.concat([old, new], ignore_index=True)
pm = d.pivot_table(index=key, columns="method", values="pred_mse")
im = d.pivot_table(index=key, columns="method", values="inter_mse")
t2 = d.groupby(key)["t2_ms"].first()
CANDIDATES = ["shared", "two_stage_cv", "two_stage", "two_stage_refine", "subspace_nomain",
              "fixed_nomain", "oracle_subspace", "oracle_U_fixed"]
LABEL = {"shared": "joint (previous result)", "two_stage_cv": "two-stage, CV choice [FORMAL]",
         "two_stage": "two-stage, stage 2 only", "two_stage_refine": "two-stage + stage 3",
         "subspace_nomain": "stage 2 with fixed main effects",
         "fixed_nomain": "SVD basis and main effects fixed (literal spec)",
         "oracle_subspace": "ORACLE: true gene space", "oracle_U_fixed": "ORACLE: true U fixed"}


def reductions(method):
    return pd.DataFrame({"vs_additive": 1 - pm[method] / pm["additive"],
                         "vs_lowrank": 1 - pm[method] / pm["lowrank_additive"],
                         "vs_independent": 1 - im[method] / im["independent"]}).reset_index()


def verdict(w):
    out, vs = [], []
    for col, thr in (("vs_additive", 0.10), ("vs_lowrank", 0.05), ("vs_independent", 0.05)):
        med, pos = w[col].median(), (w[col] > 0).mean()
        v = "PASS" if (med >= thr and pos >= 0.75) else ("FAIL" if med <= 0 else "INCONCLUSIVE")
        vs.append(v)
        out += [med, pos, v]
    overall = "PASS" if all(v == "PASS" for v in vs) else "FAIL" if "FAIL" in vs else "INCONCLUSIVE"
    return out + [overall]


cols = ["a_median", "a_pos", "G2-a", "b_median", "b_pos", "G2-b", "c_median", "c_pos", "G2-c",
        "Gate2"]
rows = []
for m in CANDIDATES:
    w = reductions(m)
    gate = w[(w.scenario == "aligned") & (w.frac <= 0.2)].dropna()
    rows.append([LABEL[m], len(gate)] + verdict(gate))
table = pd.DataFrame(rows, columns=["method", "n"] + cols)
print("== Gate 2 (aligned, 5-20% of pairs; thresholds: a 10%, b 5%, c 5%; >= 75% positive)")
print(table.round(3).to_string(index=False))
table.to_csv("results/synthetic/gate2_two_stage_verdict.csv", index=False)
formal = table[table.method == LABEL["two_stage_cv"]].iloc[0]
print(f"\nFORMAL VERDICT (two_stage_cv): Gate 2 = {formal.Gate2}  "
      f"[G2-a {formal['G2-a']}, G2-b {formal['G2-b']}, G2-c {formal['G2-c']}]")

w = reductions("two_stage_cv")
w.to_csv("results/synthetic/two_stage_reductions.csv", index=False)
al = w[w.scenario == "aligned"]
print("\n== two_stage_cv by condition (aligned; median reduction / share positive). "
      "frac >= 0.4 is outside the gate")
g = al.groupby(["frac", "noise"])
by = g[["vs_additive", "vs_lowrank", "vs_independent"]].median().join(
    g[["vs_additive", "vs_lowrank", "vs_independent"]].agg(lambda s: (s > 0).mean()),
    rsuffix="_pos")
print(by.round(3).to_string())
sup = al[al.frac >= 0.2]
print("\nsupplementary (not the gate): aligned, frac >= 20%:",
      {c: (round(sup[c].median(), 3), round((sup[c] > 0).mean(), 2))
       for c in ("vs_additive", "vs_lowrank", "vs_independent")})

print("\n== relative interaction error on held-out pairs (median of inter_mse / mean T2^2; "
      "1 = as bad as predicting no interaction)")
relerr = im.div(t2, axis=0).reset_index()
show = ["independent", "fm"] + CANDIDATES
print(relerr[relerr.scenario == "aligned"].groupby(["frac", "noise"])[show].median()
      .round(3).to_string())
print("\n== held-out pair prediction MSE (median)")
print(pm.reset_index().query("scenario == 'aligned'").groupby(["frac", "noise"])[
    ["additive", "lowrank_additive", "independent"] + CANDIDATES].median().round(3).to_string())

print("\n== identifiability of the observed-pair graph (aligned; mean over seeds)")
da = diag[diag.scenario == "aligned"].copy()
da["U_known_identifiable"] = da.deficiency_U_known == 0
da["subspace_identifiable"] = da.deficiency_subspace == 0
da["connected"] = da.n_components == 1
print(da.groupby("frac")[["n_train_pairs", "deg_min", "deg_mean", "n_isolated", "n_deg_le1",
                          "n_components", "connected", "frac_vertices_in_nonbipartite",
                          "deficiency_U_known", "deficiency_subspace", "U_known_identifiable",
                          "subspace_identifiable"]].mean().round(2).T.to_string())

print("\n== stage 1 (aligned; median): main-effect error and angle between true and estimated "
      "gene space")
print(da.groupby(["frac", "noise"])[["main_rel_ls", "main_rel_rank5", "angle_max_deg",
                                     "angle_mean_deg"]].median().round(4).to_string())

print("\n== stage 2 at rank 5: 100 starts vs a start at the truth (aligned)")
rows = []
for l2 in ("0.001", "0.01", "0.1"):
    t = da[["frac", "noise"]].copy()
    t["l2"] = float(l2)
    t["reached"] = (da[f"s2_restarts_obj_l2_{l2}"]
                    <= da[f"s2_truth_start_obj_l2_{l2}"] * (1 + 1e-4))
    t["rel_restarts"] = da[f"s2_restarts_rel_l2_{l2}"]
    t["rel_truth_start"] = da[f"s2_truth_start_rel_l2_{l2}"]
    rows.append(t)
s2 = pd.concat(rows)
print(s2.groupby(["frac", "noise", "l2"]).agg(
    reached_truth_objective=("reached", "mean"), rel_restarts=("rel_restarts", "median"),
    rel_truth_start=("rel_truth_start", "median")).round(3).to_string())
best = s2.groupby(["frac", "noise", da.seed.reindex(s2.index)])["rel_restarts"].min()
print("\nbest L2 in hindsight at rank 5 (diagnostic only, uses the test pairs), median rel error:")
print(best.groupby(["frac", "noise"]).median().round(3).to_string())

sel = new[(new.scenario == "aligned") & (new.method.isin(CANDIDATES))]
print("\n== selected hyper-parameters, restart variability and time (aligned, frac <= 0.2)")
gsel = sel[sel.frac <= 0.2]
print(gsel.groupby("method").agg(
    rank5=("rank", lambda s: (s == 5).mean()), l2_median=("l2", "median"),
    l2_is_0p1=("l2", lambda s: (s == 0.1).mean()), cv_mse=("cv_mse", "median"),
    main_rel=("main_rel", "median"), inter_rel_all=("inter_rel_all", "median"),
    starts_at_best=("starts_at_best", "median"), starts_spread=("starts_spread", "median"),
    seconds=("seconds", "median")).round(4).to_string())
print("\nvariant chosen by CV (two_stage_cv):")
print(sel[sel.method == "two_stage_cv"].groupby(["frac", "variant"]).size().unstack(
    fill_value=0).to_string())

print("\n== other generative models (descriptive, 3 seeds; median reduction of two_stage_cv; "
      "previous joint result in brackets)")
wj = reductions("shared")
for name, ww in (("two_stage_cv", w), ("joint", wj)):
    t = ww[ww.scenario != "aligned"].groupby(["scenario", "frac"])[
        ["vs_additive", "vs_lowrank", "vs_independent"]].median().round(2)
    print(name, "\n", t.unstack("frac").to_string())

# figure: relative interaction error, aligned
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
style = {"independent": ("#e08214", "independent gene factors"),
         "shared": ("#1f78b4", "shared, joint (previous)"),
         "two_stage_cv": ("#d7301f", "shared, two-stage (formal)"),
         "oracle_subspace": ("#777777", "oracle: true gene space")}
ra = relerr[relerr.scenario == "aligned"]
for ax, noise in zip(axes, sorted(ra.noise.unique())):
    for m, (c, lab) in style.items():
        q = ra[ra.noise == noise].groupby("frac")[m].quantile([0.25, 0.5, 0.75]).unstack()
        ax.plot(q.index * 100, q[0.5], "o-", color=c, label=lab, ms=4,
                ls="--" if m.startswith("oracle") else "-")
        ax.fill_between(q.index * 100, q[0.25], q[0.75], color=c, alpha=0.15)
    ax.axhline(1.0, color="#444444", lw=1, ls=":")
    ax.axvspan(4, 25, color="#000000", alpha=0.04)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
    ax.minorticks_off()
    ax.set_title(f"noise SD {noise}")
    ax.set_xlabel("observed pairs (%)  [shaded: Gate 2 cells]")
axes[0].set_ylabel("held-out interaction error / no-interaction error")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Synthetic data, shared-factor truth: interaction error on unobserved pairs "
             "(median, IQR)")
fig.tight_layout()
fig.savefig("figures/synthetic_two_stage.png", dpi=130)
