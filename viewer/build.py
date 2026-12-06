"""Precompute the viewer's data. Needs the GPU; run once.

    python -m viewer.build fit-small          # 0.5B lenses from the cached Jacobians (layers 9-22)
    python -m viewer.build data --model 7b    # readouts for every prompt -> viewer/data/7b/
    python -m viewer.build data --model 0.5b
    python -m viewer.build index              # prompt list + domain picks -> viewer/data/index.json

The 7B lenses come from the cluster (big/Qwen2.5-7B/lenses). The 0.5B lenses copy their recipe:
the same random windows, and "ours" = the 100 mixed-pool windows whose mean residual is most
similar (centered cosine) to the target domain's centroid, chosen separately at each layer with
the 0.5B model's own cached features.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch  # noqa: E402

from src import weighting as W  # noqa: E402
from src.store import JACOBIAN_ROOT  # noqa: E402

from . import readout as R  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PROMPTS = HERE.parent / "data" / "prompts" / "pass_at_k.json"
SELECTION = R.BIG_LENSES.parent / "selection.json"
FEATURES = JACOBIAN_ROOT.parent / "features_skip16"
DOMAINS = ("wiki", "stories", "python")

# Showcase prompts outside the pass@k sets (the 0.5B demo presets and the paper's Mars prompt).
EXTRAS = [
    {"id": "extra-mars", "domain": "wiki", "concept": "Mars", "label": "Mars (paper)",
     "prompt": "The color of the fourth planet from the Sun is"},
    {"id": "extra-mars-fact", "domain": "wiki", "concept": "Mars", "label": "Mars (fact)",
     "prompt": "Fact: the fourth planet from the Sun is famous for being the color"},
    {"id": "extra-yen", "domain": "wiki", "concept": "Japan", "label": "Tokyo → yen",
     "prompt": "The currency of the country whose capital is Tokyo is the"},
    {"id": "extra-antonym", "domain": "wiki", "concept": "big", "label": "French antonym",
     "prompt": 'Le contraire de "chaud" est "froid".\nLe contraire de "petit" est "'},
]
FEATURED_CONCEPTS = ["rainbow", "Santa", "pirate", "surprise", "snow", "factorial"]


def all_prompts() -> list[dict]:
    items = []
    for d, splits in json.load(open(PROMPTS)).items():
        for split, xs in splits.items():
            for i, it in enumerate(xs):
                items.append({"id": f"{d}-{split}-{i}", "domain": d, "split": split, "type": it["type"],
                              "concept": it["intermediate"], "answer": it.get("answer"),
                              "label": it["intermediate"], "prompt": it["prompt"]})
    return items + [dict(x, split="extra", type="extra", answer=None) for x in EXTRAS]


# ---------------------------------------------------------------------------------------

def cmd_fit_small(args):
    from src.big_model import pool_members
    from src.experiments import fit_windows
    from src.fitting import fit_many

    layers = R.MODELS["0.5b"]["layers"]
    sel = json.load(open(SELECTION))["lenses"]
    windows = {d: fit_windows(d) for d in DOMAINS}
    feats = {k: torch.load(FEATURES / f"{k}.pt", weights_only=True)
             for d in DOMAINS for k in (f"{d}_fit", f"{d}_mu")}

    chosen: dict[str, dict[int, list[tuple[str, int]]]] = {}
    for pool in ("wiki", "stories", "python", "mixed"):  # random: the very same windows as 7B
        chosen[f"random_{pool}"] = {l: [tuple(x) for x in sel[f"random_{pool}"]["windows"]["14"]] for l in layers}
    members = pool_members("mixed")
    for target in DOMAINS:
        chosen[f"top_mixed_{target}"] = {}
        for l in layers:
            phi = torch.stack([feats[f"{d}_fit"][l][i] for d, i in members])
            score = W.scores(phi, feats[f"{target}_mu"][l].mean(0), phi.mean(0))
            chosen[f"top_mixed_{target}"][l] = [members[i] for i in score.topk(100).indices.tolist()]

    universe = sorted({x for spec in chosen.values() for ws in spec.values() for x in ws})
    pos = {x: k for k, x in enumerate(universe)}
    specs = {}
    for name, spec in chosen.items():
        specs[name] = {}
        for l in layers:
            w = torch.zeros(len(universe))
            w[[pos[x] for x in spec[l]]] = 1.0
            specs[name][l] = w
    print(f"{len(specs)} lenses over {len(universe)} windows, layers {layers[0]}-{layers[-1]}")
    lenses = fit_many([windows[d][i] for d, i in universe], specs, layers, log=print)
    R.SMALL_LENSES.mkdir(parents=True, exist_ok=True)
    for name, lens in lenses.items():
        lens.info = {"name": name, "model": R.MODELS["0.5b"]["id"], "windows": 100,
                     "windows_per_layer": {l: [list(x) for x in chosen[name][l]] for l in layers}}
        lens.save(R.SMALL_LENSES / f"{name}_n100.pt")
    print("saved to", R.SMALL_LENSES)


def cmd_data(args):
    model, tok, lenses = R.load(args.model)
    out = DATA / args.model
    out.mkdir(parents=True, exist_ok=True)
    items = all_prompts()
    for k, it in enumerate(items):
        r = R.readout(args.model, model, tok, lenses, it["prompt"], it["concept"], it["domain"])
        r.update(id=it["id"], label=it["label"], answer=it["answer"])
        with open(out / f"{it['id']}.json", "w") as f:
            json.dump(r, f, ensure_ascii=False, separators=(",", ":"))
        if k % 25 == 0:
            print(f"{k}/{len(items)}", flush=True)
    print(f"{len(items)} prompts -> {out}")


def best_rank(r: dict, lens: str) -> int:
    """Best concept rank over the lens layers at the last position (how pass@k scores it)."""
    ranks = [v[-1] for v in r["lenses"][lens]["rank"].values() if v is not None]
    return min(ranks) if ranks else 10**9


def cmd_index(args):
    items = all_prompts()
    big = {it["id"]: json.load(open(DATA / "7b" / f"{it['id']}.json")) for it in items}
    for it in items:
        r = big[it["id"]]
        it["rank7b"] = {k: best_rank(r, k) for k in ("logit", "uniform", f"ours_{it['domain']}")}
        it["n_tokens"] = len(r["tokens"])

    featured = [next(it["id"] for it in items if it["concept"] == c and it["split"] != "extra")
                for c in FEATURED_CONCEPTS] + [x["id"] for x in EXTRAS]
    picks = {}
    for d in DOMAINS:
        pool = [it for it in items if it["domain"] == d and it["split"] != "extra" and it["id"] not in featured
                and it["rank7b"]["uniform"] < 10**9]
        ours = lambda it: it["rank7b"][f"ours_{d}"]  # noqa: E731
        uni = lambda it: it["rank7b"]["uniform"]  # noqa: E731
        # Ours beats uniform: ours in the top 5 and the largest ratio of ranks.
        wins = sorted([it for it in pool if ours(it) <= 5 and uni(it) > ours(it)], key=lambda it: ours(it) / uni(it))[:2]
        losses = sorted([it for it in pool if uni(it) <= 5 and ours(it) > uni(it)], key=lambda it: uni(it) / ours(it))[:1]
        easy = sorted([it for it in pool if max(it["rank7b"].values()) <= 5], key=lambda it: max(it["rank7b"].values()))[:1]
        picks[d] = [{"id": it["id"], "why": why} for group, why in ((wins, "ours wins"), (losses, "uniform wins"),
                                                                     (easy, "all lenses get it")) for it in group]

    index = {
        "models": {k: {"label": v["label"], "rows": sorted(v["layers"], reverse=True)} for k, v in R.MODELS.items()},
        "lenses": [{"id": k, "label": v[0], "secondary": k.startswith("uniform_")} for k, v in R.LENSES.items()],
        "prompts": {it["id"]: {k: it[k] for k in ("domain", "split", "type", "concept", "answer", "label", "prompt",
                                                  "rank7b")} for it in items},
        "featured": featured,
        "picks": picks,
    }
    with open(DATA / "index.json", "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    for d, ps in picks.items():
        for p in ps:
            it = index["prompts"][p["id"]]
            print(f"{d:8s} {p['why']:18s} {it['concept']:14s} {it['rank7b']}  {it['prompt'][:70]!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit-small")
    p = sub.add_parser("data")
    p.add_argument("--model", choices=list(R.MODELS), required=True)
    sub.add_parser("index")
    args = ap.parse_args()
    {"fit-small": cmd_fit_small, "data": cmd_data, "index": cmd_index}[args.cmd](args)


if __name__ == "__main__":
    main()
