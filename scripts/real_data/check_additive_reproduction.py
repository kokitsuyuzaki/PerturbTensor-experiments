"""Reproduce the published additive / no-change scores of Ahlmann-Eltze et al. (2025)
pair by pair from our condition means (precondition of Gate 3, see docs/go_no_go.md)."""
import numpy as np
import pandas as pd

d = np.load("data/norman_scfoundation_pb.npz")
conds = [str(c) for c in d["conditions"]]
Y = d["Y"]
row = {c: i for i, c in enumerate(conds)}
ctrl = Y[row["ctrl"]]
top = np.argsort(-ctrl)[:1000]
single = {}
for c in conds:
    g = [x for x in c.split("+") if x != "ctrl"]
    if len(g) == 1:
        single.setdefault(g[0], []).append(c)
print("genes with two single labels:", sum(len(v) > 1 for v in single.values()), "of", len(single))
pub = pd.read_csv("configs/norman_ahlmann_eltze_published_scores.csv")
rows = []
for (seed, pert), g in pub[pub.method == "additive_model"].groupby(["seed", "perturbation"]):
    a, b = pert.split("+")
    lab = pert if pert in row else b + "+" + a
    if lab not in row or a not in single or b not in single:
        rows.append(dict(seed=seed, pert=pert, missing=True))
        continue
    add = Y[row[single[a][-1]]] + Y[row[single[b][-1]]] - ctrl
    obs = Y[row[lab]]
    rows.append(dict(seed=seed, pert=pert, missing=False,
                     l2=np.sqrt(((add - obs)[top] ** 2).sum()), l2_pub=g.l2.iloc[0],
                     r=np.corrcoef((add - ctrl)[top], (obs - ctrl)[top])[0, 1],
                     r_pub=g.r2_delta.iloc[0],
                     l2_nc=np.sqrt(((ctrl - obs)[top] ** 2).sum())))
r = pd.DataFrame(rows)
print("held-out pairs missing from our data:", int(r.missing.sum()))
r = r[~r.missing]
r.to_csv("results/real_data/additive_reproduction.csv", index=False)
print("additive : mean L2 ours %.3f, published %.3f | Pearson delta ours %.3f, published %.3f"
      % (r.l2.mean(), r.l2_pub.mean(), r.r.mean(), r.r_pub.mean()))
print("per pair : max |L2 difference| %.4f, correlation %.5f" %
      ((r.l2 - r.l2_pub).abs().max(), np.corrcoef(r.l2, r.l2_pub)[0, 1]))
print("no change: mean L2 ours %.3f, published 5.616" % r.l2_nc.mean())
