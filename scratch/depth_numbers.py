"""Prints the depth numbers the report quotes, from results/tables/exp{1,2,3}.csv.

    .venv/bin/python scratch/depth_numbers.py
"""
import csv
from pathlib import Path

T = Path("results/tables")
LAYERS = [9, 12, 15, 18, 20, 22]


def load(e):
    return {(r["domain"], r["lens"], r["metric"]): (float(r["value"]), float(r["low"]), float(r["high"]))
            for r in csv.DictReader((T / f"exp{e}.csv").open())}


def row(t, d, lens, metric, layers=LAYERS, digits=3):
    cells = []
    for l in layers:
        v = t.get((d, lens, f"{metric}_L{l}"))
        cells.append(f"{v[0]:.{digits}f}" if v else "  –  ")
    return " ".join(cells)


def diff_row(t, d, pair, metric, layers=LAYERS):
    cells = []
    for l in layers:
        v = t.get((d, pair, f"{metric}_L{l}"))
        if not v:
            cells.append("   –   ")
            continue
        star = "*" if v[1] > 0 or v[2] < 0 else " "
        cells.append(f"{v[0]:+.3f}{star}")
    return " ".join(cells)


t1, t2, t3 = load(1), load(2), load(3)
for t, domains, lenses, own in ((t1, ["wiki", "stories"], ["logit", "uniform_pool", "random_weights", "similarity", "top_n"], True),
                                (t2, ["python"], ["logit", "uniform_pool", "random_weights", "similarity", "top_n"], True),
                                (t3, ["wiki", "stories", "python"], ["logit", "oracle", "random_n_100", "top_n_100", "random_weights_100",
                                                                     "similarity_100", "top_n_500", "random_n_500", "wider_selection"], False)):
    for d in domains:
        keys = lenses + ([f"oracle:{d}"] if own else [])
        for metric in ("jacobian_error", "overlap", "sym_kl", "edit_error", "auc_gap", "pass10_gap"):
            if not any((d, k, f"{metric}_L9") in t for k in keys):
                continue
            print(f"\n{d} {metric}  layers {LAYERS}")
            for k in keys:
                print(f"  {k:22s} {row(t, d, k, metric)}")
        pairs = [p for p in {k[1] for k in t if k[0] == d and " - " in k[1]}]
        for metric in ("jacobian_error", "overlap", "edit_error", "auc_gap"):
            shown = [p for p in sorted(pairs) if (d, p, f"{metric}_L9") in t]
            if shown:
                print(f"\n{d} paired {metric} (* interval excludes 0)")
                for p in shown:
                    print(f"  {p:40s} {diff_row(t, d, p, metric)}")
        print(f"\n{d} swaps: whole band, then 9-12, 13-16, 17-22")
        for k in keys:
            cells = []
            for a in (1, 2):
                for m in (f"swap_{a}", f"swap_{a}_b9-12", f"swap_{a}_b13-16", f"swap_{a}_b17-22"):
                    v = t.get((d, k, m))
                    cells.append(f"{v[0]:.2f}" if v else " – ")
            print(f"  {k:22s} a1: {' '.join(cells[:4])}   a2: {' '.join(cells[4:])}")
        for p in sorted(pairs):
            cells = []
            for a in (1, 2):
                for m in (f"swap_{a}_b9-12", f"swap_{a}_b13-16", f"swap_{a}_b17-22"):
                    v = t.get((d, p, m))
                    if v:
                        cells.append(f"{v[0]:+.2f}{'*' if v[1] > 0 or v[2] < 0 else ' '}")
            if cells:
                print(f"  {p:40s} bands a1: {' '.join(cells[:3])}  a2: {' '.join(cells[3:])}")
