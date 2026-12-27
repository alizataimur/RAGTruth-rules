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


def context_text(source_info):
    """The retrieved context only, without the task instruction.

    QA: question + passages; Summary: the news article; Data2txt: the structured business record
    (field names and values, which are both part of the data the model is asked to describe).
    """
    if isinstance(source_info, str):
        return source_info
    return json.dumps(source_info, ensure_ascii=False)


def load_frame():
    resp = [json.loads(l) for l in open(DATA_DIR / "response.jsonl", encoding="utf-8")]
    src = {}
    for l in open(DATA_DIR / "source_info.jsonl", encoding="utf-8"):
        s = json.loads(l)
        src[s["source_id"]] = s
    rows = []
    for r in resp:
        s = src[r["source_id"]]
        src_tokens = tokens(context_text(s["source_info"]))
        src_set = set(src_tokens)
        rt = tokens(r["response"])
        content = [w for w in rt if len(w) > 3 or w.isdigit()]
        rows.append(dict(
            id=r["id"], source_id=r["source_id"],
            model=r["model"], task=s["task_type"], temp=r["temperature"],
            quality=r["quality"], split=r["split"],
            rlen=len(rt), slen=len(src_tokens),
            # share of the response's content words that never appear in the context
            nov=sum(w not in src_set for w in content) / max(len(content), 1),
            # the response contains a number-like token that is absent from the context
            newnum=any(any(c.isdigit() for c in w) and w not in src_set for w in rt),
            hal=bool(r["labels"]),
            conflict=any("Conflict" in x["label_type"] for x in r["labels"]),
            baseless=any("Baseless" in x["label_type"] for x in r["labels"]),
        ))
    df = pd.DataFrame(rows)
    # tertile bins within each task, so a bin means "high for this task"; cut points are fitted on
    # the training split only and then applied to every response
    for col, out, labels in [("nov", "nov_b", ["low", "mid", "high"]),
                             ("rlen", "rlen_b", ["short", "med", "long"]),
                             ("slen", "slen_b", ["short", "med", "long"])]:
        df[out] = ""
        for task, idx in df.groupby("task").groups.items():
            tr = df.loc[idx][df.loc[idx, "split"] == "train"][col]
            q1, q2 = tr.quantile([1 / 3, 2 / 3])
            df.loc[idx, out] = pd.cut(df.loc[idx, col], [-float("inf"), q1, q2, float("inf")],
                                      labels=labels, right=True).astype(str)
    return df


def bin_edges(df):
    """Train-split tertile cut points per task, for reporting."""
    rows = []
    for col in ("nov", "rlen", "slen"):
        for task, g in df[df.split == "train"].groupby("task"):
            q1, q2 = g[col].quantile([1 / 3, 2 / 3])
            rows.append(dict(feature=col, task=task, q1=q1, q2=q2))
    return pd.DataFrame(rows)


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
