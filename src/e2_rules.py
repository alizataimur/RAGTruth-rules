"""E2: rules A -> {HAL=yes} on the training split, pruned for redundancy;
novelty vs hallucination type."""
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS, RULE_MINSUP, RULE_MINCONF
from features import load_frame
from mlxtend.frequent_patterns import fpgrowth, association_rules
from features import encode
from mining import mine_rules, prune, fmt
from stats import cluster_bootstrap, bootstrap_lift_difference
from features import bin_edges
from plotstyle import SERIES, COL_W, INK, save

df = load_frame()
train = df[df.split == "train"]
p_hal = train.hal.mean()

allr = mine_rules(train)
allr = allr[allr.confidence >= RULE_MINCONF]
pruned = prune(allr)
meta = prune(mine_rules(train, meta_only=True))
meta = meta[meta.confidence >= RULE_MINCONF]

summary = pd.DataFrame([
    ("minsup", RULE_MINSUP), ("minconf", RULE_MINCONF),
    ("P(HAL=yes) on train", round(p_hal, 4)), ("lift ceiling 1/P(HAL)", round(1 / p_hal, 3)),
    ("rules before pruning", len(allr)), ("rules after pruning", len(pruned)),
    ("metadata-only rules after pruning", len(meta)),
    ("max lift, all items", round(pruned.lift.max(), 3)),
    ("max lift, metadata only", round(meta.lift.max(), 3)),
    ("pruned rules containing >= 1 text feature",
     int(pruned.antecedents.map(lambda a: any(not i.startswith(("model=", "task=", "temp=", "quality=")) for i in a)).sum())),
], columns=["quantity", "value"])
summary.to_csv(RESULTS / "e2_summary.csv", index=False)
print(summary.to_string(index=False))

cols = ["antecedents", "support", "confidence", "lift", "leverage", "conviction"]
top = pruned[cols].head(20).copy()
top["antecedents"] = top.antecedents.map(fmt)
top.round(4).to_csv(RESULTS / "e2_top_rules.csv", index=False)
print("\ntop 10 pruned rules:\n", top.head(10).round(3).to_string(index=False))

# best two pruned rules per task, with 95% cluster-bootstrap intervals (resampling source passages)
Xt, _ = encode(train)
per_task = []
for task in ["QA", "Summary", "Data2txt"]:
    sub = pruned[pruned.antecedents.map(lambda a: f"task={task}" in a)].head(2)
    for a, sup_, c, l, lv, cv in zip(sub.antecedents, sub.support, sub.confidence, sub.lift, sub.leverage, sub.conviction):
        mask = Xt[list(a)].all(axis=1).values
        ci = cluster_bootstrap(mask, Xt["HAL=yes"].values, train.source_id.values)
        per_task.append(dict(task=task, antecedents=fmt(a), support=sup_, confidence=c, lift=l, leverage=lv,
                             conviction=cv, conf_lo=ci["conf_lo"], conf_hi=ci["conf_hi"],
                             lift_lo=ci["lift_lo"], lift_hi=ci["lift_hi"]))
pt = pd.DataFrame(per_task)
pt.round(4).to_csv(RESULTS / "e2_top_rules_per_task.csv", index=False)
print("\nbest pruned rules per task (95% cluster-bootstrap CI):\n", pt.round(3).to_string(index=False))
share_d2t = pruned.head(20).antecedents.map(lambda a: "task=Data2txt" in a and "model=llama-2-13b-chat" in a).mean()
print(f"share of top-20 pruned rules that are Llama-2-13B on Data2txt: {share_d2t:.2f}")

# novelty bin -> hallucination type (single-item antecedents, all measures)
rows = []
for target in ["HAL=yes", "TYPE=baseless", "TYPE=conflict"]:
    r = mine_rules(train, target=target)
    for b in ["low", "mid", "high"]:
        hit = r[r.antecedents == frozenset([f"nov={b}"])]
        if len(hit):
            h = hit.iloc[0]
            rows.append(dict(antecedent=f"nov={b}", consequent=target, support=h.support,
                             confidence=h.confidence, lift=h.lift, leverage=h.leverage,
                             conviction=h.conviction))
nov = pd.DataFrame(rows)
hi = Xt["nov=high"].values
for target in ["TYPE=baseless", "TYPE=conflict", "HAL=yes"]:
    ci = cluster_bootstrap(hi, Xt[target].values, train.source_id.values)
    k = (nov.antecedent == "nov=high") & (nov.consequent == target)
    nov.loc[k, "lift_lo"], nov.loc[k, "lift_hi"] = ci["lift_lo"], ci["lift_hi"]
nov.round(4).to_csv(RESULTS / "e2_novelty_by_type.csv", index=False)
d_lo, d_hi = bootstrap_lift_difference(hi, Xt["TYPE=baseless"].values, hi, Xt["TYPE=conflict"].values,
                                       train.source_id.values)
pd.DataFrame([("lift(nov=high->baseless) - lift(nov=high->conflict), 95% CI low", round(d_lo, 4)),
              ("same, 95% CI high", round(d_hi, 4))], columns=["quantity", "value"]).to_csv(
    RESULTS / "e2_novelty_type_difference.csv", index=False)
print(f"lift difference baseless - conflict for nov=high: 95% CI [{d_lo:.3f}, {d_hi:.3f}]")
bin_edges(df).round(4).to_csv(RESULTS / "bin_edges_train.csv", index=False)
print("\nnovelty -> outcome:\n", nov.round(3).to_string(index=False))

# lift versus confidence: all rules among condition items and HAL (any consequent)
Xc, _ = encode(train, types=False)
fi_all = fpgrowth(Xc, min_support=RULE_MINSUP, use_colnames=True)
ra = association_rules(fi_all, metric="confidence", min_threshold=0.8)
weak = ra[(ra.lift >= 0.9) & (ra.lift < 1.1)]
lvc = pd.DataFrame([
    ("rules with conf >= 0.8 (any consequent, minsup 1%)", len(ra)),
    ("of which 0.9 <= lift < 1.1", len(weak)),
    ("share", round(len(weak) / len(ra), 4) if len(ra) else float("nan")),
    ("max consequent support among those", round(weak["consequent support"].max(), 4) if len(weak) else float("nan")),
], columns=["quantity", "value"])
lvc.to_csv(RESULTS / "e2_lift_vs_confidence.csv", index=False)
ex = weak.sort_values("confidence", ascending=False).head(5).copy()
ex["antecedents"] = ex.antecedents.map(fmt); ex["consequents"] = ex.consequents.map(fmt)
ex[["antecedents", "consequents", "support", "confidence", "lift"]].round(4).to_csv(
    RESULTS / "e2_high_conf_low_lift_examples.csv", index=False)
print("\nlift vs confidence:\n", lvc.to_string(index=False))
print(ex[["antecedents", "consequents", "confidence", "lift"]].round(3).to_string(index=False))

# Fig. 3: confidence of nov bin -> type
fig, ax = plt.subplots(figsize=(COL_W, 2.2))
bins = ["low", "mid", "high"]
w = 0.36
for k, (target, lab) in enumerate([("TYPE=baseless", "Baseless info"), ("TYPE=conflict", "Conflict")]):
    c, _, _ = SERIES[k]
    vals = [nov[(nov.antecedent == f"nov={b}") & (nov.consequent == target)].confidence.iloc[0] for b in bins]
    xs = [i + (k - 0.5) * w for i in range(3)]
    bars = ax.bar(xs, vals, width=w - 0.04, color=c, label=lab, hatch=None if k == 0 else "///",
                  edgecolor="white", linewidth=0.8)
    for x, v in zip(xs, vals):
        ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(["Low", "Mid", "High"])
ax.set_xlabel("Lexical novelty tertile (within task)")
ax.set_ylabel("Share of responses with type")
ax.set_ylim(0, max(nov[nov.consequent != "HAL=yes"].confidence) * 1.25)
ax.legend(loc="upper left")
save(fig, "fig3_novelty_by_type")
