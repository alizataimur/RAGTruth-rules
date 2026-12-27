"""Table I: dataset statistics; base hallucination rate per model and task."""
import statistics as st
import pandas as pd
from config import RESULTS
from features import load_frame, encode

df = load_frame()
X, T = encode(df, types=False)          # the transaction database used in E1
rows = [
    ("Source", "RAGTruth (Niu et al., ACL 2024), MIT licence"),
    ("Responses (transactions) N", len(T)),
    ("Source passages", df.source_id.nunique()),
    ("LLMs / tasks", f"{df.model.nunique()} / {df.task.nunique()}"),
    ("Distinct items", X.shape[1]),
    ("Average transaction length", round(st.mean(map(len, T)), 2)),
    ("Density (avg length / items)", round(X.values.mean(), 3)),
    ("Responses with >= 1 hallucination", f"{df.hal.mean():.3f}"),
    ("Train / test responses", f"{(df.split == 'train').sum()} / {(df.split == 'test').sum()}"),
    ("Hallucination rate train / test",
     f"{df[df.split == 'train'].hal.mean():.3f} / {df[df.split == 'test'].hal.mean():.3f}"),
    ("Train / test source passages",
     f"{df[df.split == 'train'].source_id.nunique()} / {df[df.split == 'test'].source_id.nunique()}"),
]
t1 = pd.DataFrame(rows, columns=["statistic", "value"])
t1.to_csv(RESULTS / "table1_dataset.csv", index=False)
print(t1.to_string(index=False))

# do any source passages appear in both splits? (they must not, for a fair held-out test)
overlap = set(df[df.split == "train"].source_id) & set(df[df.split == "test"].source_id)
print(f"source passages in both splits: {len(overlap)}")

items = pd.Series(X.sum(axis=0)).sort_values(ascending=False)
items.rename("count").to_csv(RESULTS / "item_counts.csv", header=True)

base = df.pivot_table(index="model", columns="task", values="hal", aggfunc="mean").round(3)
base.to_csv(RESULTS / "base_rates_model_task.csv")
print("\nhallucination rate by model x task:\n", base.to_string())
