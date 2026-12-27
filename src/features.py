"""Load RAGTruth, derive label-free text features, and build transactions.

Each response becomes one transaction:
  condition items : model, task, temp (open models only), quality flag (rare values only),
                    nov, rlen, slen (tertiles within task), newnum
  outcome items   : HAL=yes/no, TYPE=conflict, TYPE=baseless
"""
import json, re
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from config import DATA_DIR

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokens(text):
    return TOKEN.findall(text.lower())


def load_frame():
    resp = [json.loads(l) for l in open(DATA_DIR / "response.jsonl", encoding="utf-8")]
    src = {}
    for l in open(DATA_DIR / "source_info.jsonl", encoding="utf-8"):
        s = json.loads(l)
        src[s["source_id"]] = s
    rows = []
    for r in resp:
        s = src[r["source_id"]]
        src_tokens = tokens(s["prompt"])          # the prompt holds the retrieved context
        src_set = set(src_tokens)
        rt = tokens(r["response"])
        content = [w for w in rt if len(w) > 3 or w.isdigit()]
        rows.append(dict(
            id=r["id"], source_id=r["source_id"],
            model=r["model"], task=s["task_type"], temp=r["temperature"],
            quality=r["quality"], split=r["split"],
            rlen=len(rt), slen=len(src_tokens),
            # share of the response's content words that never appear in the prompt/context
            nov=sum(w not in src_set for w in content) / max(len(content), 1),
            # the response contains a number-like token that is absent from the context
            newnum=any(any(c.isdigit() for c in w) and w not in src_set for w in rt),
            hal=bool(r["labels"]),
            conflict=any("Conflict" in x["label_type"] for x in r["labels"]),
            baseless=any("Baseless" in x["label_type"] for x in r["labels"]),
        ))
    df = pd.DataFrame(rows)
    # tertile bins computed within each task, so a bin means "high for this task"
    for col, out, labels in [("nov", "nov_b", ["low", "mid", "high"]),
                             ("rlen", "rlen_b", ["short", "med", "long"]),
                             ("slen", "slen_b", ["short", "med", "long"])]:
        df[out] = df.groupby("task")[col].transform(lambda x: pd.qcut(x, 3, labels=labels)).astype(str)
    return df


def transaction(x, meta_only=False, types=True):
    t = [f"model={x.model}", f"task={x.task}"]
    if x.quality != "good":                     # 99% are "good": keep only the rare flags
        t.append(f"quality={x.quality}")
    if not x.model.startswith("gpt"):           # GPT responses were all generated at T=0.7
        t.append(f"temp={x.temp}")
    if not meta_only:
        t += [f"nov={x.nov_b}", f"rlen={x.rlen_b}", f"slen={x.slen_b}", f"newnum={x.newnum}"]
    t.append("HAL=yes" if x.hal else "HAL=no")
    if types and x.conflict:
        t.append("TYPE=conflict")
    if types and x.baseless:
        t.append("TYPE=baseless")
    return t


def encode(frame, meta_only=False, types=True):
    """Return (one-hot DataFrame, list of transactions)."""
    T = [transaction(x, meta_only, types) for x in frame.itertuples()]
    te = TransactionEncoder()
    X = pd.DataFrame(te.fit(T).transform(T), columns=te.columns_, index=frame.index)
    return X, T
