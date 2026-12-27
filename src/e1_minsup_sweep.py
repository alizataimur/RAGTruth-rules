"""E1: frequent / closed / maximal itemsets and Apriori vs FP-Growth runtime across minsup.

Runtime is wall-clock time of the mining call only (data are encoded once, before timing),
repeated REPEATS times on the same machine; we report mean and standard deviation.
"""
import statistics as st, time
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, fpgrowth
from config import MINSUPS, REPEATS, RESULTS
from features import load_frame, encode
from mining import closed_maximal
from plotstyle import SERIES, COL_W, INK, save, minsup_axis

df = load_frame()
X, _ = encode(df, types=False)
X = X.astype(bool)
out = []
for ms in MINSUPS:
    ta, tf = [], []
    for _ in range(REPEATS):
        t0 = time.perf_counter(); fa = apriori(X, min_support=ms, use_colnames=True); ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ff = fpgrowth(X, min_support=ms, use_colnames=True); tf.append(time.perf_counter() - t0)
    assert set(fa.itemsets) == set(ff.itemsets), "Apriori and FP-Growth disagree"
    n_closed, n_max = closed_maximal(ff)
    row = dict(minsup=ms, min_count=int(-(-ms * len(X) // 1)), frequent=len(ff), closed=n_closed,
               maximal=n_max, longest=int(ff.itemsets.map(len).max()),
               apriori_mean_s=st.mean(ta), apriori_sd_s=st.stdev(ta),
               fpgrowth_mean_s=st.mean(tf), fpgrowth_sd_s=st.stdev(tf))
    row["speedup_fp_over_apriori"] = row["apriori_mean_s"] / row["fpgrowth_mean_s"]
    out.append(row)
    print(f"minsup {ms:<7} frequent {row['frequent']:>6} closed {n_closed:>6} maximal {n_max:>5} "
          f"longest {row['longest']}  apriori {row['apriori_mean_s']:.2f}±{row['apriori_sd_s']:.2f}s "
          f"fp-growth {row['fpgrowth_mean_s']:.2f}±{row['fpgrowth_sd_s']:.2f}s")
res = pd.DataFrame(out)
res.to_csv(RESULTS / "e1_minsup_sweep.csv", index=False)

# Fig. 1: itemset counts vs minsup
fig, ax = plt.subplots(figsize=(COL_W, 2.3))
for (col, lab, dy), (c, m, ls) in zip([("frequent", "Frequent", 6), ("closed", "Closed", -6),
                                        ("maximal", "Maximal", 0)], SERIES):
    ax.plot(res.minsup * 100, res[col], color=c, marker=m, linestyle=ls, label=lab,
            markerfacecolor="white" if col == "closed" else c, markersize=5.5 if col == "closed" else 4.5)
    ax.annotate(lab, (res.minsup.iloc[-1] * 100, res[col].iloc[-1]), xytext=(5, dy),
                textcoords="offset points", va="center", fontsize=7, color=INK)
ax.set_yscale("log"); minsup_axis(ax, MINSUPS)
ax.set_ylabel("Number of itemsets")
ax.legend(loc="upper left")
save(fig, "fig1_itemsets_vs_minsup")

# Fig. 2: runtime vs minsup
fig, ax = plt.subplots(figsize=(COL_W, 2.3))
for (alg, lab), (c, m, ls) in zip([("apriori", "Apriori"), ("fpgrowth", "FP-Growth")], SERIES):
    ax.errorbar(res.minsup * 100, res[f"{alg}_mean_s"], yerr=res[f"{alg}_sd_s"], color=c, marker=m,
                linestyle=ls, capsize=2, label=lab)
    ax.annotate(lab, (res.minsup.iloc[-1] * 100, res[f"{alg}_mean_s"].iloc[-1]), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=7, color=INK)
ax.set_yscale("log"); minsup_axis(ax, MINSUPS)
ax.set_ylabel(f"Runtime (s), mean ± SD of {REPEATS} runs")
ax.legend(loc="upper left")
save(fig, "fig2_runtime_vs_minsup")
