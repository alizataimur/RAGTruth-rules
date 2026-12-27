"""E3: within each model x task cell, do the text features add signal beyond model and task?

For each cell we enumerate every antecedent of at most CELL_MAX_LEN text-feature items
that covers at least CELL_MIN_ANTE training responses, and keep the one with the highest lift
for HAL=yes. We then measure the same rule on the cell's held-out test responses.
"""
from itertools import combinations
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS, FEATS, CELL_MIN_ANTE, CELL_MAX_LEN, STRONG_LIFT
from features import load_frame, encode
from mining import rule_stats, fmt
import numpy as np
from stats import max_lift_permutation, holm, P_PERM
from plotstyle import SERIES, GREY, COL_W, INK, save

df = load_frame()
train, test = df[df.split == "train"], df[df.split == "test"]
rows = []
for (m, t), cell in train.groupby(["model", "task"]):
    X, _ = encode(cell)
    y = X["HAL=yes"]; base = y.mean()
    feats = [c for c in X if c.startswith(FEATS)]
    best = None
    masks = []
    for k in range(1, CELL_MAX_LEN + 1):
        for A in combinations(feats, k):
            if len({a.split("=")[0] for a in A}) < k:   # two bins of the same feature never co-occur
                continue
            a = X[list(A)].all(axis=1)
            n = int(a.sum())
            if n < CELL_MIN_ANTE:
                continue
            masks.append(a.values)
            conf = y[a].mean(); lift = conf / base
            if best is None or lift > best["lift"]:
                best = dict(antecedent=frozenset(A), n=n, confidence=conf, lift=lift)
    _, p_perm, null95 = max_lift_permutation(np.array(masks), y.values)
    tcell = test[(test.model == m) & (test.task == t)]
    ts = rule_stats(tcell, best["antecedent"])
    rows.append(dict(model=m, task=t, n_train=len(cell), base_rate=base,
                     rule=fmt(best["antecedent"]), n_ante=best["n"], confidence=best["confidence"],
                     lift=best["lift"], strong=best["lift"] >= STRONG_LIFT, n_candidates=len(masks),
                     null95_lift=null95, p_perm=p_perm,
                     n_test=len(tcell), test_base_rate=tcell.hal.mean(),
                     test_n_ante=ts["n"], test_confidence=ts["confidence"], test_lift=ts["lift"]))
res = pd.DataFrame(rows)
res["holm_reject"] = holm(res.p_perm.values)
res["significant"] = res.p_perm < 0.05
res.round(4).to_csv(RESULTS / "e3_cells.csv", index=False)
print(res[["model", "task", "base_rate", "rule", "n_ante", "confidence", "lift", "n_candidates",
           "null95_lift", "p_perm", "holm_reject", "test_n_ante", "test_confidence"]].round(3).to_string(index=False))
sig = res[res.strong & res.significant]
print(f"strong cells (lift >= {STRONG_LIFT}) with permutation p < 0.05: {len(sig)}/{int(res.strong.sum())}; "
      f"all cells p < 0.05: {int(res.significant.sum())}/18; Holm-significant: {int(res.holm_reject.sum())}/18")
strong = res[res.strong]
print(f"\ncells with best feature-rule lift >= {STRONG_LIFT}: {len(strong)}/{len(res)} "
      f"(tasks: " + ", ".join(f"{k} {int(v)}" for k, v in strong.task.value_counts().items()) + ")")
print(f"max lift: {res.lift.max():.3f} ({res.loc[res.lift.idxmax(), 'model']}, {res.loc[res.lift.idxmax(), 'task']})")
ok = res.dropna(subset=["test_confidence"])
print(f"test: rule confidence above the cell's test base rate in {(ok.test_confidence > ok.test_base_rate).sum()}/{len(ok)} cells; "
      f"median test n covered by the rule = {res.test_n_ante.median():.0f}")

pd.DataFrame([
    ("cells", len(res)), (f"cells with best feature-rule lift >= {STRONG_LIFT}", len(strong)),
    ("permutations per cell", P_PERM),
    (f"cells with lift >= {STRONG_LIFT} and permutation p < 0.05", len(sig)),
    ("strong cells not significant", "; ".join(f"{a} / {b}" for a, b in zip(res[res.strong & ~res.significant].model, res[res.strong & ~res.significant].task)) or "none"),
    ("cells with permutation p < 0.05 (any lift)", int(res.significant.sum())),
    ("cells significant after Holm correction", int(res.holm_reject.sum())),
    ("candidates per cell (min / max)", f"{res.n_candidates.min()} / {res.n_candidates.max()}"),
    ("strong cells by task", "; ".join(f"{k} {int(v)}" for k, v in strong.task.value_counts().items())),
    ("max lift", round(res.lift.max(), 3)),
    ("max lift cell", f"{res.loc[res.lift.idxmax(), 'model']} / {res.loc[res.lift.idxmax(), 'task']}"),
    ("best Data2txt lift", round(res[res.task == "Data2txt"].lift.max(), 3)),
    ("test conf > test base rate (cells)", f"{(ok.test_confidence > ok.test_base_rate).sum()}/{len(ok)}"),
    ("median test n covered", int(res.test_n_ante.median())),
    ("min / max test n covered", f"{int(res.test_n_ante.min())} / {int(res.test_n_ante.max())}"),
], columns=["quantity", "value"]).to_csv(RESULTS / "e3_summary.csv", index=False)

# Fig. 4: base rate vs confidence of the best feature rule, per cell (sorted by base rate)
r = res.sort_values("base_rate").reset_index(drop=True)
short = {"gpt-3.5-turbo-0613": "GPT-3.5", "gpt-4-0613": "GPT-4", "llama-2-7b-chat": "Llama-2-7B",
         "llama-2-13b-chat": "Llama-2-13B", "llama-2-70b-chat": "Llama-2-70B", "mistral-7B-instruct": "Mistral-7B"}
labels = [f"{short[a]} · {b}" for a, b in zip(r.model, r.task)]
fig, ax = plt.subplots(figsize=(COL_W, 4.2))
ys = range(len(r))
ax.hlines(ys, r.base_rate, r.confidence, color=GREY, linewidth=1)
ax.plot(r.base_rate, ys, linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=INK, label="Cell base rate")
c, mk, _ = SERIES[0]
s_ = r.significant.values
ax.plot(r.confidence[s_], np.array(list(ys))[s_], linestyle="none", marker=mk, color=c,
        label="Best feature rule, permutation p < 0.05")
ax.plot(r.confidence[~s_], np.array(list(ys))[~s_], linestyle="none", marker=mk, markerfacecolor="white",
        markeredgecolor=c, label="Best feature rule, not significant")
for y, (cf, lf) in enumerate(zip(r.confidence, r.lift)):
    ax.annotate(f"×{lf:.2f}", (cf, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
ax.set_yticks(list(ys)); ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlim(0, 1.17); ax.set_xlabel("P(hallucination) in training responses")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=7, ncol=1, borderaxespad=0.2)
save(fig, "fig4_cells_base_vs_rule")
