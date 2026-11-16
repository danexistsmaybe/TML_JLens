"""J-lenses for a bigger model (Qwen2.5-7B) at two layers, computed on an HPC A100.

The plan, and why each step exists, is in hpc/PLAN-7b.md. In short: for each of four pools
(wiki, stories and python fit sets, and a mixed pool of about 333 windows from each), compare a
lens fit on 100 random pool windows with one fit on the 100 windows most similar to a target
domain (top-n selection, our method), plus the logit lens. Only the selected windows' Jacobians
are computed, at two layers.

    python -m src.big_model env                          # GPU, versions, tokenizer, model fits?
    python -m src.big_model timing --precision fp32      # speed, memory, correctness on 2 windows
    python -m src.big_model timing --precision tf32
    python -m src.big_model compare                      # how far TF32 Jacobians are from fp32
    python -m src.big_model layer-check --precision tf32 # is each chosen layer in the workspace band?
    python -m src.big_model select                       # features, similarity scores, selections
    python -m src.big_model estimate                     # windows needed x measured time
    python -m src.big_model jacobians --precision tf32 [--phase 1]   # the long job; resumable
    python -m src.big_model status
    python -m src.big_model fit                          # average the stored Jacobians into lenses

Settings come from environment variables so the same code runs here and on the cluster:
    JLENS_MODEL     model id (default Qwen/Qwen2.5-7B; tests here use Qwen/Qwen2.5-0.5B)
    JLENS_BIG_ROOT  where every output goes (default /localtmp/qeq4kh/tml-j-lens/big/<model>)
    HF_HOME         model download cache (default data/hf_cache, set in src/model.py)

Outputs under JLENS_BIG_ROOT:
    meta.json            model, layers, precision, rows per pass (fixed once Jacobians exist)
    env.json, timing_<precision>.json, compare.json, layer_check.json/.png, estimate.json
    features.pt          mean residual of every fit and centroid window at the two layers
    selection.json       every lens's windows, in rank order, and the order to compute them in
    jacobians/<sha>.pt   {layer: [d, d] float16} per selected window
    lenses/<name>_n<k>.pt  finished lenses (JLens.save format), k = 100 and 50
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import torch

from . import weighting as W
from .corpus import load_windows
from .jlens import SKIP_FIRST, JLens, valid_positions, window_jacobians
from .model import decode, load_model, record_residuals, target_layer

DOMAINS = ("wiki", "stories", "python")
CORPUS = {"wiki": "wikitext", "stories": "tinystories", "python": "python"}
POOLS = DOMAINS + ("mixed",)
FIT_SIZE = 1000                        # fit windows per domain in data/splits.json
MIXED_PER_DOMAIN = {"wiki": 334, "stories": 333, "python": 333}  # the mixed pool: 1000 windows
SELECT_N = 100                         # windows per lens; the first 50 form the half-size lens
HALF_N = 50
LAYER_FRACTIONS = (12 / 24, 18 / 24)   # same relative depth as layers 12 and 18 of the 0.5B model

MODEL_ID = os.environ.get("JLENS_MODEL", "Qwen/Qwen2.5-7B")
ROOT = Path(os.environ.get("JLENS_BIG_ROOT",
                           f"/localtmp/qeq4kh/tml-j-lens/big/{MODEL_ID.split('/')[-1]}"))
JAC_DIR = ROOT / "jacobians"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(obj, indent=1))
    partial.replace(path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


# ---------------------------------------------------------------------------------------
# Precision, model, settings
# ---------------------------------------------------------------------------------------

def set_precision(mode: str) -> torch.dtype:
    """fp32: exact float32 matmuls. tf32: float32 storage, TF32 tensor-core matmuls (A100+).
    bf16: weights and activations in bfloat16 (timing only; not used for the real run)."""
    tf32 = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    return torch.bfloat16 if mode == "bf16" else torch.float32


def load(mode: str = "fp32"):
    dtype = set_precision(mode)
    t0 = time.perf_counter()
    model, tok = load_model(dtype, model_id=MODEL_ID)
    log(f"loaded {MODEL_ID} in {mode} ({time.perf_counter() - t0:.0f}s); "
        f"GPU memory in use {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    return model, tok


def default_layers(n_blocks: int) -> list[int]:
    return [round(f * n_blocks) for f in LAYER_FRACTIONS]


def get_meta(model=None, layers: list[int] | None = None) -> dict:
    """meta.json: the model and layers this folder belongs to. Created on first use."""
    meta = read_json(ROOT / "meta.json")
    if meta is None:
        if model is None:
            raise SystemExit(f"{ROOT}/meta.json missing: run a command that loads the model first")
        meta = {"model": MODEL_ID, "revision": getattr(model.config, "_commit_hash", None),
                "n_blocks": model.config.num_hidden_layers,
                "d": model.config.hidden_size, "skip_first": SKIP_FIRST,
                "layers": layers or default_layers(model.config.num_hidden_layers)}
        write_json(ROOT / "meta.json", meta)
    if meta["model"] != MODEL_ID:
        raise SystemExit(f"{ROOT} belongs to {meta['model']}, not {MODEL_ID}: set JLENS_BIG_ROOT")
    if layers and layers != meta["layers"]:
        if any(JAC_DIR.glob("*.pt")):
            raise SystemExit(f"layers are fixed at {meta['layers']}: Jacobians already exist")
        meta["layers"] = layers
        write_json(ROOT / "meta.json", meta)
        for stale in ("features.pt", "selection.json"):
            (ROOT / stale).unlink(missing_ok=True)
    return meta


def fit_windows(domain: str) -> list:
    return load_windows(CORPUS[domain], "fit", n=FIT_SIZE)


def validation_halves(domain: str) -> tuple[list, list]:
    """Same split as src/experiments.py: first half gives the centroid, second half is held out."""
    windows = load_windows(CORPUS[domain], "val")
    random.Random(f"val-halves-{domain}").shuffle(windows)
    return windows[:25], windows[25:]


def ids_of(windows) -> torch.Tensor:
    return torch.tensor([w.input_ids for w in windows])


def peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / 2**30


# ---------------------------------------------------------------------------------------
# env: what machine is this, and does the model fit?
# ---------------------------------------------------------------------------------------

def cmd_env(args):
    import transformers
    from transformers import AutoTokenizer

    info = {"host": platform.node(), "python": platform.python_version(), "torch": torch.__version__,
            "cuda_build": torch.version.cuda, "transformers": transformers.__version__,
            "cuda_available": torch.cuda.is_available(), "model": MODEL_ID, "root": str(ROOT)}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_gib=round(props.total_memory / 2**30, 1),
                    compute_capability=f"{props.major}.{props.minor}", tf32_hardware=props.major >= 8)
    # The windows were tokenized with the 0.5B tokenizer. The Qwen2.5 family shares one tokenizer;
    # check that this model's tokenizer gives the same ids for a sample of windows.
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ref = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    same_vocab = tok.get_vocab() == ref.get_vocab()
    mismatches = 0
    for d in DOMAINS:
        for w in fit_windows(d)[:20]:
            text = ref.decode(list(w.input_ids))
            mismatches += tok(text, add_special_tokens=False)["input_ids"] != ref(text, add_special_tokens=False)["input_ids"]
    info.update(same_vocab_as_0_5b=same_vocab, retokenize_mismatches_of_60=int(mismatches))
    for k, v in info.items():
        print(f"{k:28s} {v}")
    write_json(ROOT / "env.json", info)
    if not same_vocab:
        print("STOP: the tokenizer differs from the 0.5B one, so the stored windows don't apply.")


# ---------------------------------------------------------------------------------------
# timing: speed, memory and correctness on a couple of windows
# ---------------------------------------------------------------------------------------

def conventions_error(model, ids) -> tuple[float, float]:
    """Hooks equal HF's hidden states; decode(target) equals the model's logits (relative)."""
    L = target_layer(model)
    with torch.no_grad(), record_residuals(model, range(L + 1)) as acts:
        out = model(input_ids=ids, output_hidden_states=True)
    hook = max(((acts[l] - out.hidden_states[l + 1]).norm() / out.hidden_states[l + 1].norm()).item()
               for l in range(L))
    logits = out.logits.float()
    dec = ((decode(model, acts[L]) - logits).norm() / logits.norm()).item()
    return hook, dec


def summed_target(model, ids, layer: int, delta: torch.Tensor | None) -> torch.Tensor:
    """sum over valid positions of the target layer, with delta added at every valid position of `layer`."""
    L = target_layer(model)
    P = valid_positions(ids.shape[1]).to(ids.device)

    def nudge(module, inputs, output):
        h = output if torch.is_tensor(output) else output[0]
        h = h.clone()
        h[:, P] += delta.to(h.dtype)
        return h if torch.is_tensor(output) else (h, *output[1:])

    handle = model.model.layers[layer].register_forward_hook(nudge) if delta is not None else None
    try:
        with torch.no_grad(), record_residuals(model, [L]) as acts:
            model.model(input_ids=ids)
        return acts[L][0, P].double().sum(0)
    finally:
        if handle:
            handle.remove()


def finite_difference_error(model, ids, layer: int, J: torch.Tensor, rel_eps: float = 1e-3) -> float:
    """Nudge every valid position of `layer` by +-eps*u. To first order the summed target moves by
    eps * |P| * J u, because J averages over source positions and sums over target positions.
    Returns |finite difference - prediction| / |prediction|."""
    P = valid_positions(ids.shape[1])
    with torch.no_grad(), record_residuals(model, [layer]) as acts:
        model.model(input_ids=ids)
    scale = acts[layer][0, P.to(ids.device)].float().norm(dim=-1).median().item()
    g = torch.Generator().manual_seed(0)
    u = torch.randn(J.shape[1], generator=g)
    u /= u.norm()
    eps = rel_eps * scale
    plus = summed_target(model, ids, layer, (eps * u).to(ids.device))
    minus = summed_target(model, ids, layer, (-eps * u).to(ids.device))
    fd = ((plus - minus) / (2 * eps)).cpu()
    pred = len(P) * (J.double() @ u.double())
    return ((fd - pred).norm() / pred.norm()).item()


def cmd_timing(args):
    model, _ = load(args.precision)
    meta = get_meta(model)
    layers = meta["layers"]
    windows = [fit_windows(d)[0] for d in DOMAINS][:args.windows]
    device = next(model.parameters()).device
    ids = windows[0].ids_tensor(device)
    result = {"precision": args.precision, "layers": layers, "model": MODEL_ID,
              "gpu": torch.cuda.get_device_name(0), "rows": {}}

    hook, dec = conventions_error(model, ids)
    result.update(hook_rel_error=hook, decode_rel_error=dec)
    log(f"conventions: hooks rel error {hook:.1e}, decode rel error {dec:.1e}")

    # Rows per pass: more rows per backward pass use more memory; find the fastest that fits.
    best = None
    for B in args.rows:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            J = window_jacobians(model, ids, layers, rows_per_pass=B)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
        except torch.cuda.OutOfMemoryError:
            result["rows"][B] = "out of memory"
            log(f"rows per pass {B}: out of memory")
            continue
        result["rows"][B] = {"seconds": seconds, "peak_gib": peak_gib()}
        log(f"rows per pass {B}: {seconds:.1f}s per window, peak {peak_gib():.1f} GiB")
        if best is None or seconds < best[1]:
            best = (B, seconds)
        del J
    if best is None:
        raise SystemExit("no rows-per-pass setting fit in memory")
    result["best_rows_per_pass"] = best[0]

    # Same window and layers again at the best setting, then the rest, saved for `compare`.
    out_dir = ROOT / "timing" / args.precision
    out_dir.mkdir(parents=True, exist_ok=True)
    times, first = [], None
    for w in windows:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        J = window_jacobians(model, w.ids_tensor(device), layers, rows_per_pass=best[0])
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        first = first or J
        torch.save({l: m.half() for l, m in J.items()}, out_dir / f"{w.sha256}.pt")
    result["seconds_per_window"] = sum(times) / len(times)
    log(f"{result['seconds_per_window']:.1f}s per window at {best[0]} rows per pass ({len(times)} windows)")

    if args.precision != "bf16":
        fd = {l: finite_difference_error(model, ids, l, J_l) for l, J_l in first.items()}
        result["finite_difference_rel_error"] = fd
        log("finite-difference check (relative error, want well under 0.05): "
            + ", ".join(f"layer {l}: {e:.2e}" for l, e in fd.items()))
    write_json(ROOT / f"timing_{args.precision}.json", result)
    meta = get_meta()
    meta.setdefault("rows_per_pass", {})[args.precision] = best[0]
    write_json(ROOT / "meta.json", meta)


def cmd_compare(args):
    """TF32 (and bf16) Jacobians against fp32, on the timing windows."""
    ref_dir = ROOT / "timing" / "fp32"
    out = {}
    for mode in ("tf32", "bf16"):
        d = ROOT / "timing" / mode
        if not d.exists():
            continue
        rows = []
        for f in sorted(d.glob("*.pt")):
            a, b = torch.load(ref_dir / f.name, weights_only=True), torch.load(f, weights_only=True)
            for l in a:
                x, y = a[l].float(), b[l].float()
                rows.append({"window": f.stem, "layer": int(l),
                             "rel_frobenius": ((x - y).norm() / x.norm()).item()})
        out[mode] = rows
        worst = max(r["rel_frobenius"] for r in rows)
        log(f"{mode} vs fp32: worst relative difference {worst:.2e} over {len(rows)} matrices")
    write_json(ROOT / "compare.json", out)


# ---------------------------------------------------------------------------------------
# layer-check: the paper's two signs of the workspace band, per layer
# ---------------------------------------------------------------------------------------

def excess_kurtosis(logits: torch.Tensor) -> torch.Tensor:
    """Per row of [N, vocab]: E[(x - mean)^4] / var^2 - 3."""
    x = logits.double()
    x = x - x.mean(-1, keepdim=True)
    var = x.pow(2).mean(-1)
    return (x.pow(4).mean(-1) / var.pow(2) - 3).float()


def cmd_layer_check(args):
    """Fit a rough uniform lens at every layer on a few fit windows, then measure on held-out
    validation windows, per layer: (a) how often the lens's top token is the model's own next-token
    prediction, and (b) the excess kurtosis of the lens's logits. In the paper, kurtosis rises
    about a third of the way in (workspace start) and next-token accuracy jumps in the last few
    layers (workspace end). The chosen layers should sit between the two."""
    model, tok = load(args.precision)
    meta = get_meta(model)
    L = target_layer(model)
    sources = list(range(L))
    device = next(model.parameters()).device
    rows = meta.get("rows_per_pass", {}).get(args.precision, 16)

    fit = [w for d in DOMAINS for w in random.Random(f"layer-check-{d}").sample(fit_windows(d), args.fit_per_domain)]
    total, t0 = None, time.perf_counter()
    for i, w in enumerate(fit):
        while True:  # the full-depth graph needs more memory than timing's two layers did
            try:
                J = window_jacobians(model, w.ids_tensor(device), sources, rows_per_pass=rows)
                break
            except torch.cuda.OutOfMemoryError:
                if rows == 1:
                    raise
                torch.cuda.empty_cache()
                rows //= 2
                log(f"out of memory; retrying with {rows} rows per pass")
        total = J if total is None else {l: total[l] + J[l] for l in sources}
        log(f"layer-check fit window {i + 1}/{len(fit)}, {(time.perf_counter() - t0) / (i + 1):.0f}s per window (all layers)")
    lens = JLens({l: total[l] / len(fit) for l in sources})
    logit_lens = JLens.identity(sources, meta["d"])

    held = [w for d in DOMAINS for w in validation_halves(d)[1][:args.eval_per_domain]]
    sums = {name: {l: {"top1": 0.0, "top10": 0.0, "kurtosis": 0.0} for l in sources} for name in ("jlens", "logit")}
    n = 0
    for w in held:
        ids = w.ids_tensor(device)
        P = valid_positions(ids.shape[1]).to(device)
        with torch.no_grad(), record_residuals(model, sources) as acts:
            out = model(input_ids=ids)
        model_next = out.logits[0, P].float().argmax(-1)
        for name, lz in (("jlens", lens), ("logit", logit_lens)):
            for l in sources:
                lg = lz.logits(model, acts[l][0, P], l)
                top = lg.topk(10, dim=-1).indices
                s = sums[name][l]
                s["top1"] += (top[:, 0] == model_next).sum().item()
                s["top10"] += (top == model_next[:, None]).any(-1).sum().item()
                s["kurtosis"] += excess_kurtosis(lg).sum().item()
        n += len(P)
    curves = {name: {str(l): {k: v / n for k, v in s.items()} for l, s in per.items()} for name, per in sums.items()}

    # (c) The project's own measure: is the prompt's unspoken intermediate concept (e.g. "Italy" in
    # "The people of the country whose capital is Rome speak") in the lens's top 10 at this layer,
    # compared with a control word? Validation prompts only; the test prompts stay untouched.
    from .eval_prompts import pass_ranks, prepare_pass
    prompts = json.loads((Path(__file__).resolve().parents[1] / "data/prompts/pass_at_k.json").read_text())
    items = [x for d in DOMAINS for x in prompts[d]["val"]]
    prepared = prepare_pass(model, tok, items, layers=sources)
    for name, lz in (("jlens", lens), ("logit", logit_lens)):
        ranks = pass_ranks(model, prepared, lz, layers=sources)
        for l in sources:
            for who in ("target", "control"):
                curves[name][str(l)][f"{who}_top10"] = sum(r[who][l] < 10 for r in ranks) / len(ranks)
    result = {"model": MODEL_ID, "precision": args.precision, "n_blocks": meta["n_blocks"],
              "chosen_layers": meta["layers"], "fit_windows": len(fit), "eval_positions": n,
              "concept_prompts": len(items), "curves": curves}
    write_json(ROOT / "layer_check.json", result)

    print(f"\nJ-lens per layer (* = chosen). next1/next10: lens top-1/top-10 contains the model's next-token"
          f"\nprediction. kurt: excess kurtosis of lens logits. concept/control: share of {len(items)} validation"
          f"\nprompts whose intermediate concept (or control word) is in the lens's top 10.")
    print(f"{'layer':>5} {'depth':>6} {'next1':>6} {'next10':>6} {'kurt':>7} {'concept':>8} {'control':>8}")
    for l in sources:
        c = curves["jlens"][str(l)]
        mark = "*" if l in meta["layers"] else ""
        print(f"{l:>5} {l / meta['n_blocks']:6.2f} {c['top1']:6.3f} {c['top10']:6.3f} {c['kurtosis']:7.2f} "
              f"{c['target_top10']:8.3f} {c['control_top10']:8.3f} {mark}")
    plot_layer_check(result, ROOT / "layer_check.png")
    log(f"wrote {ROOT / 'layer_check.json'} and layer_check.png")


def plot_layer_check(result: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = sorted(int(l) for l in result["curves"]["jlens"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for name, color in (("jlens", "#1f77b4"), ("logit", "#7f7f7f")):
        c = result["curves"][name]
        axes[0].plot(layers, [c[str(l)]["top1"] for l in layers], color=color, label=f"{name} top-1")
        axes[0].plot(layers, [c[str(l)]["top10"] for l in layers], color=color, ls="--", label=f"{name} top-10")
        axes[1].plot(layers, [c[str(l)]["kurtosis"] for l in layers], color=color, label=name)
        axes[2].plot(layers, [c[str(l)]["target_top10"] for l in layers], color=color, label=f"{name} concept")
        axes[2].plot(layers, [c[str(l)]["control_top10"] for l in layers], color=color, ls="--", label=f"{name} control")
    for ax in axes:
        for l in result["chosen_layers"]:
            ax.axvline(l, color="#d62728", lw=0.8, ls=":")
        ax.set_xlabel("layer")
        ax.legend(fontsize=7)
    axes[0].set_title("lens agrees with model's next token", fontsize=10)
    axes[1].set_title("excess kurtosis of lens logits", fontsize=10)
    axes[2].set_title("intermediate concept in lens top 10", fontsize=10)
    fig.suptitle(f"{result['model']}: dotted red = chosen layers", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


# ---------------------------------------------------------------------------------------
# select: features, similarity scores, and every lens's windows
# ---------------------------------------------------------------------------------------

def pool_members(pool: str) -> list[tuple[str, int]]:
    """(domain, fit index) of each window in a pool, in a fixed order."""
    if pool in DOMAINS:
        return [(pool, i) for i in range(FIT_SIZE)]
    return [(d, i) for d in DOMAINS
            for i in sorted(random.Random(f"mixed-pool-{d}").sample(range(FIT_SIZE), MIXED_PER_DOMAIN[d]))]


def cmd_select(args):
    from .features import mean_residuals

    model, _ = load(args.precision)
    meta = get_meta(model, args.layers)
    layers = meta["layers"]
    feats_path = ROOT / "features.pt"
    if feats_path.exists():
        feats = torch.load(feats_path, weights_only=True)
    else:
        feats = {}
        for d in DOMAINS:
            log(f"features: {d}")
            feats[f"{d}_fit"] = mean_residuals(model, ids_of(fit_windows(d)), layers, batch_size=args.batch)
            feats[f"{d}_mu"] = mean_residuals(model, ids_of(validation_halves(d)[0]), layers, batch_size=args.batch)
        torch.save(feats, feats_path)

    windows = {d: fit_windows(d) for d in DOMAINS}
    lenses = {}
    for pool in POOLS:
        members = pool_members(pool)
        # Random lens: one draw per pool, the same at both layers and for every target domain.
        order = random.Random(f"random-{pool}").sample(range(len(members)), SELECT_N)
        lenses[f"random_{pool}"] = {"pool": pool, "target": None, "kind": "random",
                                    "windows": {str(l): [members[i] for i in order] for l in layers}}
        for target in (DOMAINS if pool == "mixed" else (pool,)):
            per_layer = {}
            for l in layers:
                phi = torch.stack([feats[f"{d}_fit"][l][i] for d, i in members])
                mu = feats[f"{target}_mu"][l].mean(0)
                score = W.scores(phi, mu, phi.mean(0))
                top = score.topk(SELECT_N).indices.tolist()  # highest first
                per_layer[str(l)] = [members[i] for i in top]
            lenses[f"top_{pool}_{target}"] = {"pool": pool, "target": target, "kind": "top_n", "windows": per_layer}

    # Compute order: every lens's first 50 windows first, so stopping there still gives
    # complete half-size lenses; then the rest.
    order, seen = [], set()
    for rank_range in (range(HALF_N), range(HALF_N, SELECT_N)):
        for spec in lenses.values():
            for l in layers:
                for r in rank_range:
                    key = tuple(spec["windows"][str(l)][r])
                    if key not in seen:
                        seen.add(key)
                        order.append(key)
        if rank_range.start == 0:
            phase1 = len(order)
    compute = [{"domain": d, "index": i, "sha256": windows[d][i].sha256} for d, i in order]

    share = {name: {l: sum(d == spec["target"] for d, _ in spec["windows"][l]) / SELECT_N for l in spec["windows"]}
             for name, spec in lenses.items() if spec["pool"] == "mixed" and spec["target"]}
    overlap = {name: len({tuple(x) for x in spec["windows"][str(layers[0])]} & {tuple(x) for x in spec["windows"][str(layers[1])]})
               for name, spec in lenses.items() if spec["kind"] == "top_n"}
    selection = {"model": MODEL_ID, "layers": layers, "select_n": SELECT_N, "half_n": HALF_N,
                 "lenses": lenses, "compute_order": compute, "phase1_windows": phase1,
                 "mixed_target_share": share, "top_n_layer_overlap": overlap}
    write_json(ROOT / "selection.json", selection)
    log(f"{len(lenses)} lenses (+ logit lens); {len(compute)} distinct windows to compute "
        f"({phase1} for the first {HALF_N} of every lens)")
    log("mixed pool, share of top-n from the target domain: "
        + "; ".join(f"{k}: " + ", ".join(f"{v:.2f}" for v in s.values()) for k, s in share.items()))
    log("top-n windows shared by both layers (of 100): " + ", ".join(f"{k} {v}" for k, v in overlap.items()))


def cmd_estimate(args):
    sel = read_json(ROOT / "selection.json")
    if sel is None:
        raise SystemExit("run select first")
    d = read_json(ROOT / "meta.json")["d"]
    n_all, n_half = len(sel["compute_order"]), sel["phase1_windows"]
    mb = d * d * 2 * len(sel["layers"]) / 1e6
    est = {"windows_all": n_all, "windows_half": n_half, "mb_per_window": mb,
           "storage_gb_all": n_all * mb / 1e3, "storage_gb_half": n_half * mb / 1e3, "hours": {}}
    for mode in ("fp32", "tf32", "bf16"):
        t = read_json(ROOT / f"timing_{mode}.json")
        if t:
            s = t["seconds_per_window"]
            est["hours"][mode] = {"seconds_per_window": s, "all": n_all * s / 3600, "half": n_half * s / 3600}
    write_json(ROOT / "estimate.json", est)
    print(f"windows: {n_all} for 100 per lens, {n_half} for 50 per lens")
    print(f"storage: {mb:.0f} MB per window -> {est['storage_gb_all']:.0f} GB (100 per lens), "
          f"{est['storage_gb_half']:.0f} GB (50 per lens)")
    for mode, h in est["hours"].items():
        print(f"{mode}: {h['seconds_per_window']:.0f}s per window -> {h['all']:.1f} h (100 per lens), {h['half']:.1f} h (50 per lens)")


# ---------------------------------------------------------------------------------------
# jacobians: the long job
# ---------------------------------------------------------------------------------------

def cmd_jacobians(args):
    sel = read_json(ROOT / "selection.json")
    if sel is None:
        raise SystemExit("run select first")
    model, _ = load(args.precision)
    meta = get_meta(model)
    if meta.get("jacobian_precision", args.precision) != args.precision:
        raise SystemExit(f"existing Jacobians use {meta['jacobian_precision']}; don't mix precisions")
    meta["jacobian_precision"] = args.precision
    write_json(ROOT / "meta.json", meta)
    rows = args.rows_per_pass or meta.get("rows_per_pass", {}).get(args.precision, 16)
    layers = sel["layers"]
    windows = {d: fit_windows(d) for d in DOMAINS}
    todo = sel["compute_order"][: sel["phase1_windows"]] if args.phase == 1 else sel["compute_order"]
    JAC_DIR.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    t0, done = time.perf_counter(), 0
    for k, entry in enumerate(todo):
        path = JAC_DIR / f"{entry['sha256']}.pt"
        if path.exists():
            continue
        w = windows[entry["domain"]][entry["index"]]
        assert w.sha256 == entry["sha256"], "manifest changed since select"
        J = window_jacobians(model, w.ids_tensor(device), layers, rows_per_pass=rows)
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        torch.save({l: m.half() for l, m in J.items()}, partial)
        partial.replace(path)
        done += 1
        rate = (time.perf_counter() - t0) / done
        left = sum(not (JAC_DIR / f"{e['sha256']}.pt").exists() for e in todo[k + 1:])
        log(f"{k + 1}/{len(todo)} {entry['domain']}#{entry['index']}: {rate:.0f}s per window, "
            f"about {left * rate / 3600:.1f} h left")
    log(f"finished: {len(todo)} windows ({done} new)")


def cmd_status(args):
    sel = read_json(ROOT / "selection.json")
    if sel is None:
        raise SystemExit("run select first")
    have = {p.stem for p in JAC_DIR.glob("*.pt")} if JAC_DIR.exists() else set()
    order = sel["compute_order"]
    half = sum(e["sha256"] in have for e in order[: sel["phase1_windows"]])
    print(f"done {len(have & {e['sha256'] for e in order})}/{len(order)} windows "
          f"(first-50 phase: {half}/{sel['phase1_windows']})")
    used = sum(p.stat().st_size for p in JAC_DIR.glob("*.pt")) / 1e9 if JAC_DIR.exists() else 0
    print(f"disk: {used:.1f} GB in {JAC_DIR}")


# ---------------------------------------------------------------------------------------
# fit: stored Jacobians -> lenses
# ---------------------------------------------------------------------------------------

def cmd_fit(args):
    sel = read_json(ROOT / "selection.json")
    layers = sel["layers"]
    windows = {d: fit_windows(d) for d in DOMAINS}
    out = ROOT / "lenses"
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in sel["lenses"].items():
        for k in (SELECT_N, HALF_N):
            Js, missing = {}, 0
            for l in layers:
                total = None
                for d, i in spec["windows"][str(l)][:k]:
                    path = JAC_DIR / f"{windows[d][i].sha256}.pt"
                    if not path.exists():
                        missing += 1
                        continue
                    J = torch.load(path, weights_only=True)[l].float()
                    total = J if total is None else total + J
                Js[l] = total / k if total is not None else None
            if missing:
                log(f"skip {name}_n{k}: {missing} Jacobians missing")
                continue
            JLens(Js, info={"name": name, "n_windows": k, "model": MODEL_ID, **{x: spec[x] for x in ("pool", "target", "kind")}}
                  ).save(out / f"{name}_n{k}.pt")
            log(f"wrote {name}_n{k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    p = sub.add_parser("timing")
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], required=True)
    p.add_argument("--rows", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16, 32])
    p.add_argument("--windows", type=int, default=2)
    sub.add_parser("compare")
    p = sub.add_parser("layer-check")
    p.add_argument("--precision", choices=["fp32", "tf32"], required=True)
    p.add_argument("--fit-per-domain", type=int, default=4)
    p.add_argument("--eval-per-domain", type=int, default=4)
    p = sub.add_parser("select")
    p.add_argument("--precision", choices=["fp32", "tf32"], default="fp32")
    p.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--batch", type=int, default=16)
    sub.add_parser("estimate")
    p = sub.add_parser("jacobians")
    p.add_argument("--precision", choices=["fp32", "tf32"], required=True)
    p.add_argument("--phase", type=int, choices=[1, 2], default=2, help="1: only the first 50 of every lens")
    p.add_argument("--rows-per-pass", type=int)
    sub.add_parser("status")
    sub.add_parser("fit")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{args.cmd.replace('-', '_')}"](args)


if __name__ == "__main__":
    main()
