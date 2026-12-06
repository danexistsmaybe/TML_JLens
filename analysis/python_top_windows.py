"""Figure: the pool windows that score highest for the python deployment (experiment 2), in full.

    .venv/bin/python -m analysis.python_top_windows [--seed 1] [--layer 12] [--k 10]

Uses the cached features (no GPU). Newlines in a window are shown as ↵. Devanagari runs are
replaced by [Devanagari], because no installed font has those glyphs.
"""
from __future__ import annotations

import argparse
import re
import textwrap
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from src import experiments as E
from src.model import MODEL_ID, REPO

INK, MUTED, LINE = "#1c2321", "#5b6662", "#d7dcd8"
DEVANAGARI = re.compile(r"[\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)*")
CORPUS_COLOR = {"wiki": "#1f5f8b", "stories": "#a3541c"}


def top_windows(seed: int, layer: int, k: int):
    chosen = E.pool_indices(seed)
    members = [(d, i) for d in E.EXP1_DOMAINS for i in chosen[d]]
    windows = {d: E.fit_windows(d) for d in E.EXP1_DOMAINS}
    score = E.pool_scores(None, "python", seed, [layer])[layer]
    for rank, j in enumerate(score.topk(k).indices.tolist(), 1):
        d, i = members[j]
        yield rank, d, i, float(score[j]), windows[d][i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    rows = list(top_windows(args.seed, args.layer, args.k))
    plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    warnings.filterwarnings("ignore", message="Glyph .* missing")

    cols, width = 2, 112
    nrows = -(-len(rows) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(10, 1.12 * nrows + 0.35))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (rank, corpus, index, score, win) in zip(axes.T.flat, rows):
        text = tok.decode(list(win.input_ids)).strip().replace("\n", " ↵ ")
        text = DEVANAGARI.sub("[Devanagari]", text)
        body = "\n".join(textwrap.wrap(" ".join(text.split()), width))
        ax.text(0, 1, f"#{rank}", transform=ax.transAxes, fontsize=7.5, fontweight="bold", color=INK, va="top")
        ax.text(0.07, 1, corpus.upper(), transform=ax.transAxes, fontsize=6.5, fontweight="bold",
                color=CORPUS_COLOR[corpus], va="top")
        ax.text(0.165, 1, f"similarity {score:.3f}   ·   fit window {index}", transform=ax.transAxes,
                fontsize=6.5, color=MUTED, va="top")
        ax.text(0, 0.86, body, transform=ax.transAxes, fontsize=5.6, color=INK, va="top", linespacing=1.3)
        ax.plot([0, 1], [1.06, 1.06], transform=ax.transAxes, color=LINE, linewidth=0.8, clip_on=False)
    fig.suptitle(f"Top {len(rows)} pool windows for the python deployment (seed {args.seed}, layer {args.layer})",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(0.99, 0.985, "pool: 500 wiki + 500 stories · centered cosine to python centroid · ↵ = newline",
             ha="right", va="top", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6, w_pad=1.5)
    out = REPO / "results" / "figures" / f"python_top{len(rows)}_seed{args.seed}_layer{args.layer}.png"
    fig.savefig(out, dpi=220)
    print(out)


if __name__ == "__main__":
    main()
