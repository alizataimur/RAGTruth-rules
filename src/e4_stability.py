"""E4: do the top rules mined on training sources hold on held-out sources?

The split is by source passage, so no passage appears in both. The test split has a lower
hallucination rate, so lift shifts with the base rate; we therefore compare confidence.
"""
import statistics as st
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS, TOPK, RULE_MINCONF
from features import load_frame
from mining import mine_rules, prune, rule_stats, fmt
from plotstyle import SERIES, GREY, COL_W, save

df = load_frame()
train, test = df[df.split == "train"], df[df.split == "test"]

tr = prune(mine_rules(train)); tr = tr[tr.confidence >= RULE_MINCONF].reset_index(drop=True)
top = tr.head(TOPK)
rows = []
for a, s, c, l in zip(top.antecedents, top.support, top.confidence, top.lift):
    ts = rule_stats(test, a)
    rows.append(dict(rule=fmt(a), train_support=s, train_confidence=c, train_lift=l,
                     test_n=ts["n"], test_confidence=ts["confidence"], test_lift=ts["lift"]))
res = pd.DataFrame(rows)
res["abs_dconf"] = (res.test_confidence - res.train_confidence).abs()
res.round(4).to_csv(RESULTS / "e4_top_rules_train_vs_test.csv", index=False)

te = prune(mine_rules(test)); te = te[te.confidence >= RULE_MINCONF]
A, B = set(top.antecedents), set(te.head(TOPK).antecedents)
summary = pd.DataFrame([
    ("top-k", TOPK),
    ("P(HAL) train / test", f"{train.hal.mean():.3f} / {test.hal.mean():.3f}"),
    ("mean |test conf - train conf|", round(res.abs_dconf.mean(), 4)),
    ("max |test conf - train conf|", round(res.abs_dconf.max(), 4)),
    ("rules with test conf >= minconf", f"{(res.test_confidence >= RULE_MINCONF).sum()}/{TOPK}"),
    ("rules with test lift > 1", f"{(res.test_lift > 1).sum()}/{TOPK}"),
    ("median test n covered", int(res.test_n.median())),
    ("Jaccard(top-k train, top-k mined on test)", round(len(A & B) / len(A | B), 3)),
], columns=["quantity", "value"])
summary.to_csv(RESULTS / "e4_summary.csv", index=False)
print(summary.to_string(index=False))

# Fig. 5: train vs test confidence of the top-k rules
fig, ax = plt.subplots(figsize=(COL_W, 2.6))
c, m, _ = SERIES[0]
lo = min(res.train_confidence.min(), res.test_confidence.min()) - 0.03
ax.plot([lo, 1.0], [lo, 1.0], color=GREY, linestyle="--", linewidth=1, label="Equal confidence")
ax.plot(res.train_confidence, res.test_confidence, linestyle="none", marker=m, color=c,
        markeredgecolor="white", markeredgewidth=0.6, label=f"Top-{TOPK} rules")
ax.set_xlim(lo, 1.005); ax.set_ylim(lo, 1.005)
ax.set_xlabel("Confidence on training sources"); ax.set_ylabel("Confidence on held-out sources")
ax.legend(loc="upper left")
save(fig, "fig5_rule_stability")
