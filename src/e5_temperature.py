"""E5: does sampling temperature go with hallucination once model and task are held fixed?

Only the four open models were run at several temperatures, and temperatures are unevenly spread
over tasks (most summaries at 1.0, most data-to-text responses at 0.7), so a plain rule
{temp=T} -> {HAL=yes} mixes the temperature effect with the task effect. We report both the plain
rule and a rate standardised over model x task strata, with a permutation test that shuffles
temperature within each stratum.
"""
import numpy as np
import pandas as pd
from config import RESULTS
from features import load_frame
from stats import P_PERM, RNG_SEED

df = load_frame()
op = df[~df.model.str.startswith("gpt")].copy()
op["stratum"] = op.model + "|" + op.task
temps = sorted(op.temp.unique())
w = op.stratum.value_counts(normalize=True)


def standardised(frame):
    r = frame.groupby(["stratum", "temp"]).hal.mean().unstack()
    return {t: float((r[t] * w).sum() / w[r[t].notna()].sum()) for t in temps}


obs = standardised(op)
spread = max(obs.values()) - min(obs.values())
rng = np.random.default_rng(RNG_SEED)
groups = [g.index for _, g in op.groupby("stratum")]
null = np.empty(P_PERM)
perm = op.copy()
for i in range(P_PERM):
    t = perm.temp.to_numpy().copy()
    for idx in groups:
        loc = perm.index.get_indexer(idx)
        t[loc] = rng.permutation(t[loc])
    perm["temp"] = t
    v = standardised(perm)
    null[i] = max(v.values()) - min(v.values())
p = (1 + (null >= spread - 1e-12).sum()) / (P_PERM + 1)

base = op.hal.mean()
rows = []
for t in temps:
    m = op.temp == t
    rows.append(dict(temp=t, n=int(m.sum()), share_summary=float((op[m].task == "Summary").mean()),
                     share_data2txt=float((op[m].task == "Data2txt").mean()),
                     plain_rate=float(op[m].hal.mean()), plain_lift=float(op[m].hal.mean() / base),
                     standardised_rate=obs[t], standardised_lift=obs[t] / base))
res = pd.DataFrame(rows)
res.round(4).to_csv(RESULTS / "e5_temperature.csv", index=False)
op.groupby(["task", "temp"]).hal.mean().unstack().round(4).to_csv(RESULTS / "e5_rate_by_task_temp.csv")
op.groupby(["task", "temp"]).size().unstack().to_csv(RESULTS / "e5_n_by_task_temp.csv")
mixed = int((op.groupby("source_id").temp.nunique() > 1).sum())
pd.DataFrame([("open-model responses", len(op)), ("passages whose open-model responses use more than one temperature",
              f"{mixed} of {op.source_id.nunique()}"), ("open-model hallucination rate", round(base, 4)),
              ("standardised spread (max - min)", round(spread, 4)),
              ("permutation p (temperature shuffled within model x task)", round(p, 4)),
              ("permutations", P_PERM)], columns=["quantity", "value"]).to_csv(
    RESULTS / "e5_summary.csv", index=False)
print(res.round(3).to_string(index=False))
print(f"standardised spread {spread:.3f}, permutation p = {p:.4f}")
