"""Extends scoring from layers 12 and 18 to the whole band 9-22, and adds swaps within narrower bands.

    .venv/bin/python -m src.multilayer check          # recompute saved values at 12 and 18; they must match
    .venv/bin/python -m src.multilayer run fast       # Jacobian error, readouts and band swaps (about 1.5 GPU-hours)
    .venv/bin/python -m src.multilayer run edits      # edit error at the 12 new layers (about 7.5 GPU-hours)

The lenses are the ones the main run scored (src/experiments.py builds them the same way), and
the settings chosen on validation at layers 12 and 18 are reused at every layer. Plan:
.agent/multi-layer-task.md.

Existing results are never touched. For each lens this writes
results/raw/multilayer/exp<N>/<split>/<domain>/<lens>.json, keyed like the main files:
  jacobian_error, readout, edits: {layer: ...} for the layers in EXTRA_LAYERS
  swap_bands: {band: {alpha: [one record per trial]}} for the bands in SWAP_BANDS
analysis/summarize.py merges these with the main files. Both parts skip lenses already done,
so an interrupted run can be restarted.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .eval_prompts import BAND, pass_ranks, swap_results
from .experiments import (MAIN_LAYERS, RAW, Evaluator, experiment_runs, fit_experiment, log, raw_path,
                          readout_reference)
from .metrics import edit_trials, jacobian_error, readout_agreement
from .model import load_model

EXTRA_LAYERS = [l for l in BAND if l not in MAIN_LAYERS]
SWAP_BANDS = {"b9-12": list(range(9, 13)), "b13-16": list(range(13, 17)), "b17-22": list(range(17, 23))}  # set by the user
OUT = RAW / "multilayer"
EXPERIMENTS = (1, 2, 3)


def out_path(experiment: int, split: str, domain: str, name: str):
    return OUT / raw_path(experiment, split, domain, name).relative_to(RAW)


def read(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, record: dict):
    """Write through a temporary file, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)


def score_fast(evaluator: Evaluator, lens, reference) -> dict:
    model, tok = evaluator.model, evaluator.tok
    out = {"jacobian_error": jacobian_error(lens, evaluator.windows, evaluator.layers),
           "swap_bands": {band: swap_results(model, tok, evaluator.swaps, lens, layers=layers)
                          for band, layers in SWAP_BANDS.items()}}
    if reference is not None:
        out["readout"] = readout_agreement(model, lens, reference, evaluator.activations)
    return out


def run(model, tok, part: str, split: str, experiments=EXPERIMENTS):
    for experiment in experiments:
        lenses = None
        evaluators = {}
        runs = None
        for domain, name in experiment_runs(experiment, _names(experiment)):
            path = out_path(experiment, split, domain, name)
            record = read(path)
            if (part == "fast" and "jacobian_error" in record) or (part == "edits" and "edits" in record):
                continue
            if lenses is None:
                lenses, _, _ = fit_experiment(model, experiment)
            if domain not in evaluators:
                evaluators = {domain: Evaluator(model, tok, domain, split, layers=EXTRA_LAYERS)}
            evaluator, lens = evaluators[domain], lenses[name]
            start = time.perf_counter()
            if part == "fast":
                record.update(score_fast(evaluator, lens, readout_reference(experiment, name, domain, lenses)))
            else:
                record["edits"] = evaluator.edits(lens)
            record.setdefault("seconds", {})[part] = time.perf_counter() - start
            record.update(name=name, domain=domain, split=split, experiment=experiment, layers=EXTRA_LAYERS)
            write(path, record)
            log(f"{part} exp{experiment} {split} {domain} {name}: {record['seconds'][part]:.0f}s")
        del lenses


def _names(experiment: int) -> dict:
    """Lens names without fitting, read from the main run's files (same names, same order of scoring)."""
    names = {}
    for path in sorted((RAW / f"exp{experiment}" / "test").glob("*/*.json")):
        names[json.loads(path.read_text())["name"]] = None
    return names


# ---------------------------------------------------------------------------------------
# Spot check: recomputing saved values at layers 12 and 18 must reproduce them
# ---------------------------------------------------------------------------------------

CHECK = {1: ("wiki", "similarity[wiki]@s0"), 2: ("python", "top_n[python]@s0"), 3: ("stories", "top_n_100[stories]")}


def max_relative(a, b) -> float:
    return max(abs(x - y) / max(abs(y), 1e-9) for x, y in zip(a, b))


def check(model, tok, split: str = "test", edit_windows: int = 3) -> bool:
    ok = True
    for experiment, (domain, name) in CHECK.items():
        saved = json.loads(raw_path(experiment, split, domain, name).read_text())
        lenses, _, _ = fit_experiment(model, experiment)
        lens = lenses[name]
        ev = Evaluator(model, tok, domain, split, layers=MAIN_LAYERS)
        diffs = {}
        new = jacobian_error(lens, ev.windows, MAIN_LAYERS)
        diffs["jacobian_error"] = max(max_relative(new[l], saved["jacobian_error"][str(l)]) for l in MAIN_LAYERS)
        reference = readout_reference(experiment, name, domain, lenses)
        if reference is not None:
            new = readout_agreement(model, lens, reference, ev.activations)
            diffs["overlap"] = max(max_relative(new[l]["overlap"], saved["readout"][str(l)]["overlap"]) for l in MAIN_LAYERS)
            diffs["sym_kl"] = max(max_relative(new[l]["sym_kl"], saved["readout"][str(l)]["sym_kl"]) for l in MAIN_LAYERS)
        rel = []
        for l in MAIN_LAYERS:
            for w in range(edit_windows):
                new = edit_trials(model, lens, ev.windows[w], l, ev.alphas[l])
                old = saved["edits"][str(l)][w]
                rel.append(max_relative([x["actual"] for x in new], [x["actual"] for x in old]))
                rel.append(max_relative([x["predicted"] for x in new], [x["predicted"] for x in old]))
        diffs["edits (actual, predicted)"] = max(rel)
        # The whole-band swap, through the same code path the band swaps use.
        swaps = swap_results(model, tok, ev.swaps, lens, layers=BAND)
        flips = sum(a["pass"] != b["pass"] for alpha in swaps for a, b in zip(swaps[alpha], saved["swap"][alpha]))
        diffs["swap logp_shift"] = max(max_relative([x["logp_shift"] for x in swaps[a]], [x["logp_shift"] for x in saved["swap"][a]])
                                       for a in swaps)
        ranks = pass_ranks(model, ev.prepared, lens)
        rank_changes = sum(r[k][l] != s[k][str(l)] for r, s in zip(ranks, saved["pass"]["ranks"]) for k in r for l in r[k])
        passed = all(v < 1e-3 for v in diffs.values()) and flips == 0 and rank_changes == 0
        ok &= passed
        log(f"check exp{experiment} {domain} {name}: {'OK' if passed else 'MISMATCH'}; max relative differences "
            + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()) + f"; swap pass flips {flips}; pass@k rank changes {rank_changes}")
        del lenses
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "run"])
    parser.add_argument("part", nargs="?", choices=["fast", "edits"])
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--experiments", type=int, nargs="+", default=list(EXPERIMENTS))
    args = parser.parse_args()
    model, tok = load_model()
    if args.command == "check":
        raise SystemExit(0 if check(model, tok, args.split) else 1)
    run(model, tok, args.part, args.split, args.experiments)


if __name__ == "__main__":
    main()
