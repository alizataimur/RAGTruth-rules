"""Hand check: on 10 transactions, compute one itemset support and one rule's confidence and lift
by plain counting, then confirm that mlxtend gives the same numbers.
Writes results/hand_check.md with the 10 transactions so the counts can be verified by hand."""
from collections import Counter
from mlxtend.frequent_patterns import apriori, association_rules
from config import RESULTS, SEED, META, FEATS
from features import load_frame, encode

df = load_frame()
sample = df.sample(n=10, random_state=SEED)
X, T = encode(sample, types=False)

# antecedent: the condition item that occurs most often together with HAL=yes (ties: alphabetical)
co = Counter(i for t in T if "HAL=yes" in t for i in t if i.startswith(META + FEATS))
a_item = sorted(co, key=lambda i: (-co[i], i))[0]
A, Y = {a_item}, {"HAL=yes"}

# by hand: plain counting
N = len(T)
n_A = sum(A <= set(t) for t in T)
n_Y = sum(Y <= set(t) for t in T)
n_AY = sum((A | Y) <= set(t) for t in T)
sup_AY, conf, lift = n_AY / N, n_AY / n_A, (n_AY / n_A) / (n_Y / N)

# by mlxtend
fi = apriori(X, min_support=0.1, use_colnames=True)
ru = association_rules(fi, metric="confidence", min_threshold=0.0)
r = ru[(ru.antecedents == frozenset(A)) & (ru.consequents == frozenset(Y))].iloc[0]
lib_sup = fi[fi.itemsets == frozenset(A | Y)].support.iloc[0]

for name, mine, lib in [("sup(A ∪ Y)", sup_AY, lib_sup), ("conf(A → Y)", conf, r.confidence), ("lift(A → Y)", lift, r.lift)]:
    assert abs(mine - lib) < 1e-12, f"{name}: hand {mine} != mlxtend {lib}"

lines = ["# Hand check", "",
         f"Ten responses drawn with `df.sample(n=10, random_state={SEED})`.", "",
         "| # | response id | items |", "|---|---|---|"]
lines += [f"| {k + 1} | {rid} | {', '.join(sorted(t))} |" for k, (rid, t) in enumerate(zip(sample.id, T))]
lines += ["", f"A = {{{a_item}}}, Y = {{HAL=yes}}, N = {N}", "",
          f"- count(A) = {n_A}, count(Y) = {n_Y}, count(A ∪ Y) = {n_AY}",
          f"- sup(A ∪ Y) = {n_AY}/{N} = {sup_AY:.4f}",
          f"- conf(A → Y) = count(A ∪ Y)/count(A) = {n_AY}/{n_A} = {conf:.4f}",
          f"- lift(A → Y) = conf / sup(Y) = {conf:.4f} / ({n_Y}/{N}) = {lift:.4f}", "",
          f"mlxtend: sup = {lib_sup:.4f}, conf = {r.confidence:.4f}, lift = {r.lift:.4f} — **match**"]
(RESULTS / "hand_check.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[-7:]))
