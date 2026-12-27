"""Paths and every parameter used in the paper, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"   # pinned for reproducibility
RAGTRUTH_URL = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{RAGTRUTH_COMMIT}/dataset/"
DATA_FILES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}

SEED = 2027                     # hand-check sample
REPEATS = 5                     # runtime repeats per setting
MINSUPS = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]   # E1 grid (log-spaced)

RULE_MINSUP = 0.01              # E2/E4 rule mining
RULE_MINCONF = 0.5
PRUNE_EPS = 0.005               # redundancy pruning tolerance on confidence
TOPK = 20                       # E4 stability: top-k rules

CELL_MIN_ANTE = 30              # E3: antecedent must cover >= 30 train responses
CELL_MAX_LEN = 2                # E3: antecedents of at most 2 feature items
STRONG_LIFT = 1.5               # E3: threshold for a "strong" feature rule

META = ("model=", "task=", "temp=", "quality=")
FEATS = ("nov=", "rlen=", "slen=", "newnum=")
OUTCOME = ("HAL=", "TYPE=")

for d in (RESULTS, FIGURES):
    d.mkdir(parents=True, exist_ok=True)
