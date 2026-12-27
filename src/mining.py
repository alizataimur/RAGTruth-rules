"""Shared mining helpers: rules with outcome-only consequents, pruning, closed/maximal counts."""
import warnings
import pandas as pd

# mlxtend computes a "certainty" metric that divides by zero for rules with confidence 1; we do not use it
warnings.filterwarnings("ignore", message="invalid value encountered in divide")
from mlxtend.frequent_patterns import fpgrowth, association_rules
from config import OUTCOME, RULE_MINSUP, PRUNE_EPS
from features import encode


def mine_rules(frame, target="HAL=yes", minsup=RULE_MINSUP, meta_only=False):
    """All rules A -> {target} where A holds condition items only."""
    X, _ = encode(frame, meta_only)
    fi = fpgrowth(X, min_support=minsup, use_colnames=True)
    ru = association_rules(fi, metric="confidence", min_threshold=0.0)
    ru = ru[(ru.consequents == frozenset([target])) &
            ru.antecedents.map(lambda a: not any(i.startswith(OUTCOME) for i in a))]
    return ru.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)


def prune(ru, eps=PRUNE_EPS):
    """Drop A -> Y when a subset A - {i} already reaches the same confidence (within eps)."""
    conf = dict(zip(ru.antecedents, ru.confidence))
    keep = [not any(len(a) > 1 and (a - {i}) in conf and conf[a - {i}] >= c - eps for i in a)
            for a, c in zip(ru.antecedents, ru.confidence)]
    return ru[keep].reset_index(drop=True)


def closed_maximal(fi):
    """Count closed and maximal itemsets from a complete frequent-itemset table."""
    sup = dict(zip(fi.itemsets, fi.support))
    closed, maximal = set(sup), set(sup)
    for I, s in sup.items():
        for i in I:
            sub = I - {i}
            if sub in sup:
                maximal.discard(sub)
                if abs(sup[sub] - s) < 1e-12:
                    closed.discard(sub)
    return len(closed), len(maximal)


def rule_stats(frame, antecedent, target="HAL=yes"):
    """Support, confidence, lift and n of a fixed rule on another frame."""
    X, _ = encode(frame)
    if not all(i in X for i in antecedent) or target not in X:
        return dict(n=0, support=0.0, confidence=float("nan"), lift=float("nan"))
    a = X[list(antecedent)].all(axis=1)
    y = X[target]
    n = int(a.sum())
    conf = y[a].mean() if n else float("nan")
    return dict(n=n, support=(a & y).mean(), confidence=conf, lift=conf / y.mean() if n else float("nan"))


def fmt(itemset):
    return "{" + ", ".join(sorted(itemset)) + "}"
