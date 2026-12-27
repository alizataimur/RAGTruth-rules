"""Run the whole study from scratch: download data, then every experiment, in paper order.

    python run_all.py

Writes tables to results/ and figures to figures/, and records the software/hardware
environment in results/environment.txt.
"""
import os, platform, runpy, sys, time
from importlib.metadata import version
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
STEPS = [
    ("download_data.py", "Download and verify RAGTruth"),
    ("e0_dataset.py", "Table I: dataset statistics"),
    ("hand_check.py", "Hand check on 10 transactions"),
    ("e1_minsup_sweep.py", "E1: minsup sweep, Apriori vs FP-Growth (Figs. 1-2)"),
    ("e2_rules.py", "E2: rules and novelty vs type (Fig. 3)"),
    ("e3_cells.py", "E3: model x task cells (Fig. 4)"),
    ("e4_stability.py", "E4: held-out stability (Fig. 5)"),
    ("e5_temperature.py", "E5: temperature within model x task strata"),
]

from config import RESULTS  # noqa: E402

env = [f"python {platform.python_version()}", f"platform {platform.platform()}",
       f"processor {platform.processor() or platform.machine()}", f"logical CPUs {os.cpu_count()}"]
try:
    env.append(f"RAM {os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30:.1f} GiB")
except (ValueError, OSError, AttributeError):
    pass
try:
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            env.append("cpu " + line.split(":", 1)[1].strip()); break
except OSError:
    pass
env += [f"{p} {version(p)}" for p in ("mlxtend", "pandas", "numpy", "matplotlib")]
(RESULTS / "environment.txt").write_text("\n".join(env) + "\n")
print("\n".join(env))

t_all = time.perf_counter()
for script, title in STEPS:
    print(f"\n=== {title} [{script}] ===")
    t0 = time.perf_counter()
    runpy.run_path(str(SRC / script), run_name="__main__")
    print(f"--- {script} done in {time.perf_counter() - t0:.1f}s")
print(f"\nAll steps finished in {time.perf_counter() - t_all:.0f}s")
