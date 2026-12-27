"""E2: rules A -> {HAL=yes} on the training split, pruned for redundancy;
novelty vs hallucination type."""
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS, RULE_MINSUP, RULE_MINCONF
from features import load_frame
from mlxtend.frequent_patterns import fpgrowth, association_rules
from features import encode
from mining import mine_rules, prune, fmt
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
nov.round(4).to_csv(RESULTS / "e2_novelty_by_type.csv", index=False)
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
