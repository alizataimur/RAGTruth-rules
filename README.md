# Association rules linking response features to hallucination in RAGTruth

This repository contains the code and results for an association-rule study of hallucination in
retrieval-augmented generation (RAG). It mines rules from
[RAGTruth](https://github.com/ParticleMedia/RAGTruth) (17,790 RAG responses from six LLMs on three
tasks, with human span-level hallucination labels) to find which combinations of model, task and
simple, label-free response features co-occur with hallucination, and whether those rules hold on
held-out source passages.

Running `python run_all.py` reproduces every table and figure in the accompanying paper
(manuscript in preparation).

## Setup

Python 3.11 or newer (tested on 3.13).

```bash
git clone https://github.com/alizataimur/RAGTruth-rules.git
cd RAGTruth-rules
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python run_all.py
```

This downloads the two RAGTruth files (about 37 MB) at a pinned commit, checks their SHA-256,
then runs every step in order. It takes about 1.5 minutes on a 2-core machine with 8 GB of RAM. You can also run any
single step from inside `src/`, e.g. `cd src && python e3_cells.py` (run `download_data.py` first).

## What produces what

| Step | Script | Output |
|---|---|---|
| Data | `src/download_data.py` | `data/raw/*.jsonl` (not committed) |
| Table I | `src/e0_dataset.py` | `results/table1_dataset.csv`, `results/base_rates_model_task.csv`, `results/item_counts.csv` |
| Hand check | `src/hand_check.py` | `results/hand_check.md` (10 transactions, counts done by hand, asserted against mlxtend) |
| E1 | `src/e1_minsup_sweep.py` | `results/e1_minsup_sweep.csv`, `figures/fig1_itemsets_vs_minsup`, `figures/fig2_runtime_vs_minsup` |
| E2 | `src/e2_rules.py` | `results/e2_summary.csv`, `results/e2_top_rules.csv`, `results/e2_top_rules_per_task.csv`, `results/e2_novelty_by_type.csv`, `results/e2_novelty_type_difference.csv`, `results/e2_lift_vs_confidence.csv`, `results/bin_edges_train.csv`, `figures/fig3_novelty_by_type` |
| E3 | `src/e3_cells.py` | `results/e3_cells.csv`, `results/e3_summary.csv`, `figures/fig4_cells_base_vs_rule` |
| E4 | `src/e4_stability.py` | `results/e4_summary.csv`, `results/e4_top_rules_train_vs_test.csv`, `results/e4_per_task.csv`, `figures/fig5_rule_stability` |
| E5 | `src/e5_temperature.py` | `results/e5_temperature.csv`, `results/e5_summary.csv`, `results/e5_rate_by_task_temp.csv`, `results/e5_n_by_task_temp.csv` |
| Environment | `run_all.py` | `results/environment.txt` |

Figures are saved as PDF (for the paper) and 300 dpi PNG. Series differ by colour, marker and line
style, so they stay readable in black and white.

## Method in brief

Each response is one transaction.

- **Condition items:** `model`, `task`, `temp` (open models only, because every GPT response used
  T = 0.7), `quality` (only the rare `incorrect_refusal` / `truncated` flags; 99% are `good`), and
  four label-free text features, binned into tertiles within each task, with cut points fitted on the
  training split only:
  - `nov`: share of the response's content words (over 3 letters, or numbers) that do not appear in the retrieved context (the task instruction is excluded)
  - `rlen`: response length in words
  - `slen`: context length in words
  - `newnum`: the response contains a number that is absent from the context
- **Outcome items:** `HAL=yes/no` (at least one annotated span), `TYPE=baseless`, `TYPE=conflict`.
  Outcome items only ever appear on the right-hand side of a rule.

| Experiment | Question | Setting |
|---|---|---|
| E1 | How do itemset counts and Apriori vs FP-Growth runtime change with minsup? | minsup 5% to 0.05% (7 values, log scale), condition items + `HAL`, 5 timed repeats, data encoded before timing |
| E2 | Which rules predict `HAL=yes`? Does novelty track one hallucination type more than the other? | train split, minsup 1%, minconf 0.5, support / confidence / lift / leverage / conviction, redundant rules pruned |
| E3 | Inside each model × task cell, do text features add signal beyond model and task? | every antecedent of ≤ 2 feature items covering ≥ 30 training responses; best lift per cell; a 2,000-permutation test of the best lift (shuffling labels within the cell) with Holm correction over the 18 cells; checked on the cell's test responses |
| E4 | Do the top rules hold on unseen source passages? | top 20 pruned train rules re-measured on the test split (split by source passage, no overlap); top 10 rules mined within each task compared with that task's base-rate shift |
| E5 | Does temperature go with hallucination once model and task are fixed? | open models only; plain rule lift vs a rate standardised over model × task strata; permutation test shuffling temperature within strata |

A rule A → Y is pruned when dropping one item from A gives the same confidence (within 0.005), a form of
the minimum-improvement constraint of Bayardo et al. Confidence intervals for rules are 95% percentile
intervals from 1,000 bootstrap resamples of whole source passages (`src/stats.py`).
E4 compares **confidence**, not lift, because the test split's hallucination rate (34.9%) is lower
than train's (44.5%), and lift moves with the base rate.

All parameters are in `src/config.py`.

## Reproducibility notes

- Item counts, rules, supports, confidences and lifts are deterministic and should match exactly.
- Runtimes depend on the machine. Report your own `results/e1_minsup_sweep.csv` values.
- The hand-check sample uses `random_state=2027`.
- Library versions used are pinned in `requirements.txt`. The versions on the machine that produced
  the committed results are in `results/environment.txt`.

## Repository layout

```
run_all.py            runs every step in order
requirements.txt      pinned library versions
src/                  data download, feature and transaction builder, experiments, hand check
results/              tables written by the experiments (CSV, Markdown)
figures/              figures (PDF and 300 dpi PNG)
data/sample/          5 source passages and their 30 responses, to show the format
```

## Data

RAGTruth: C. Niu et al., "RAGTruth: A Hallucination Corpus for Developing Trustworthy
Retrieval-Augmented Language Models," ACL 2024. MIT license. `data/sample/` holds a small sample
(5 source passages, 30 responses) so you can see the format without downloading. The full files are
fetched by `download_data.py`.

## License

The code is released under the MIT license (see `LICENSE`). RAGTruth is distributed by its authors
under the MIT license.
