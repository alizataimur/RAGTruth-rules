"""Uncertainty helpers.

cluster_bootstrap: 95% percentile intervals for a rule's confidence and lift, resampling whole source
passages (each passage has six responses, so responses are not independent).
max_lift_permutation: p-value for the best of many candidate antecedents, by shuffling the outcome.
"""
import numpy as np
import pandas as pd

B_BOOT = 1000
P_PERM = 2000
RNG_SEED = 2027


def cluster_bootstrap(antecedent_mask, y, clusters, B=B_BOOT, seed=RNG_SEED):
    """Return dict(conf_lo, conf_hi, lift_lo, lift_hi) for rule A -> Y."""
    d = pd.DataFrame({"c": np.asarray(clusters), "a": np.asarray(antecedent_mask, dtype=float),
                      "y": np.asarray(y, dtype=float)})
    d["ay"] = d.a * d.y
    g = d.groupby("c")[["a", "y", "ay"]].sum()
    g["n"] = d.groupby("c").size()
    arr = g[["a", "y", "ay", "n"]].to_numpy()
    rng = np.random.default_rng(seed)
    k = len(arr)
    idx = rng.integers(0, k, size=(B, k))
    s = arr[idx].sum(axis=1)                      # B x 4 totals
    with np.errstate(divide="ignore", invalid="ignore"):
        conf = s[:, 2] / s[:, 0]
        lift = conf / (s[:, 1] / s[:, 3])
    conf, lift = conf[np.isfinite(conf)], lift[np.isfinite(lift)]
    return dict(conf_lo=np.quantile(conf, .025), conf_hi=np.quantile(conf, .975),
                lift_lo=np.quantile(lift, .025), lift_hi=np.quantile(lift, .975))


def bootstrap_lift_difference(mask1, y1, mask2, y2, clusters, B=B_BOOT, seed=RNG_SEED):
    """95% interval for lift(A1 -> Y1) - lift(A2 -> Y2) on the same responses (paired resampling)."""
    d = pd.DataFrame({"c": np.asarray(clusters)})
    for name, v in [("a1", mask1), ("y1", y1), ("a2", mask2), ("y2", y2)]:
        d[name] = np.asarray(v, dtype=float)
    d["a1y1"] = d.a1 * d.y1
    d["a2y2"] = d.a2 * d.y2
    cols = ["a1", "y1", "a1y1", "a2", "y2", "a2y2"]
    g = d.groupby("c")[cols].sum()
    g["n"] = d.groupby("c").size()
    arr = g[cols + ["n"]].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    s = arr[idx].sum(axis=1)
    l1 = (s[:, 2] / s[:, 0]) / (s[:, 1] / s[:, 6])
    l2 = (s[:, 5] / s[:, 3]) / (s[:, 4] / s[:, 6])
    diff = l1 - l2
    return np.quantile(diff, .025), np.quantile(diff, .975)


def max_lift_permutation(masks, y, P=P_PERM, seed=RNG_SEED):
    """Observed best lift over candidate antecedents and its permutation p-value.

    masks: (k, n) 0/1 array of candidate antecedents; y: (n,) 0/1 outcome.
    The null distribution is the best lift over all k candidates after shuffling y, so the
    p-value accounts for choosing the best of k.
    """
    M = np.asarray(masks, dtype=float)
    y = np.asarray(y, dtype=float)
    n_a = M.sum(axis=1)
    base = y.mean()
    obs = (M @ y / n_a).max() / base
    rng = np.random.default_rng(seed)
    null = np.empty(P)
    for i in range(P):
        null[i] = (M @ rng.permutation(y) / n_a).max() / base
    p = (1 + (null >= obs - 1e-12).sum()) / (P + 1)
    return obs, p, np.quantile(null, 0.95)


def holm(pvals, alpha=0.05):
    """Holm step-down: boolean array, True where the hypothesis is rejected."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    reject = np.zeros(len(p), dtype=bool)
    m = len(p)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject
