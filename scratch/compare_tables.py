"""Compares two sets of result tables row by row: scratch/compare_tables.py OLD_DIR NEW_DIR

Prints, per experiment, how many rows match, differ (largest difference shown), are new or are missing.
Used to check that the multi-layer summary leaves the layer-12/18 numbers unchanged.
"""
import csv, sys
from pathlib import Path

old_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
for e in (1, 2, 3):
    def load(d):
        return {(r["domain"], r["lens"], r["metric"], r["kind"]): tuple(float(r[k]) for k in ("value", "low", "high"))
                for r in csv.DictReader((d / f"exp{e}.csv").open())}
    old, new = load(old_dir), load(new_dir)
    same, diff = 0, []
    for key, v in old.items():
        if key not in new:
            continue
        d = max(abs(a - b) for a, b in zip(v, new[key]))
        (diff.append((d, key)) if d > 1e-9 else None) or (same := same + (d <= 1e-9))
    missing = [k for k in old if k not in new]
    print(f"exp{e}: {same} same, {len(diff)} differ, {len(set(new) - set(old))} new, {len(missing)} missing")
    for d, key in sorted(diff, reverse=True)[:8]:
        print(f"   {d:.2e} {key}")
    groups = sorted({k[2].split("_L")[0] for _, k in diff})
    if groups:
        print("   differing metrics:", ", ".join(groups))
