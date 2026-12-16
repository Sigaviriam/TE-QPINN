"""Summarize the 1D runs over seeds 0 (results_1d_L3), 1 and 2 (results_1d_L3_seed{1,2}).

Prints a Markdown table: mean ± sample std of loss, L2 rel and L∞ per model, plus the per-seed ranking by L2.
Usage: python seeds_1d_table.py
"""
import sys as _sys
for _s in (_sys.stdout, _sys.stderr):  # Windows: logs redirigidos usan cp1252 y fallan con λ, ∞, ±
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = {0: "results_1d_L3", 1: "results_1d_L3_seed1", 2: "results_1d_L3_seed2"}
MODELS = [("pinn", "PINN"), ("fnn", "FNN-TE-QPINN"), ("qnn", "QNN-TE-QPINN")]

runs = {}
for s, d in DIRS.items():
    p = os.path.join(HERE, d, "summary_1d.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            runs[s] = json.load(f)


def fmt(v):
    v = np.asarray(v, float)
    if len(v) == 1:
        return f"{v[0]:.2e} (1 semilla)"
    return f"{v.mean():.2e} ± {v.std(ddof=1):.1e}"


print("| Modelo | semillas | loss | L2 rel | L∞ |")
print("|---|---|---|---|---|")
for key, name in MODELS:
    seeds = [s for s in sorted(runs) if key in runs[s] and runs[s][key].get("epochs") == 150]
    if not seeds:
        print(f"| {name} | 0 | | | |")
        continue
    g = lambda k: [runs[s][key][k] for s in seeds]
    print(f"| {name} | {', '.join(map(str, seeds))} | {fmt(g('total_loss'))} | {fmt(g('L2_rel'))} | {fmt(g('Linf_abs'))} |")

print()
for s in sorted(runs):
    have = [(runs[s][k]["L2_rel"], n) for k, n in MODELS if k in runs[s] and runs[s][k].get("epochs") == 150]
    print(f"semilla {s}: orden por L2: " + " < ".join(n for _, n in sorted(have)))
