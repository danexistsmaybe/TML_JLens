"""Lens readouts for the viewer: models, lenses, and one prompt -> readout dict.

Shared by viewer/build.py (precompute) and viewer/serve.py --live (free text).

Readout format (what the page draws), for one prompt:
    {"model": "7b", "prompt": str, "concept": str | None, "domain": str | None,
     "tokens": [str, ...],                      # the prompt's tokens as text
     "rows": [layer, ...],                      # lens layers, top (deepest) first
     "final": [[pill, ...] per position],       # the model's own top 5 next tokens
     "lenses": {lens_id: {"top": {layer: [[pill, ...] per position]},
                          "rank": {layer: [rank per position]}}}}   # concept rank, 1-based
    pill = [text, probability, is_concept]  (+ the token's exact text as a 4th item when raw=True)
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from src.eval_prompts import word_tokens
from src.jlens import JLens
from src.model import decode, load_model, residuals

BIG_LENSES = Path(os.environ.get("JLENS_BIG_ROOT", "/localtmp/qeq4kh/tml-j-lens/big/Qwen2.5-7B")) / "lenses"
SMALL_LENSES = Path(os.environ.get("JLENS_VIEWER_LENSES", "/localtmp/qeq4kh/tml-j-lens/viewer_lenses/qwen0.5b"))

MODELS = {
    "7b": {"id": "Qwen/Qwen2.5-7B", "dtype": torch.float16, "layers": [14, 21], "lens_dir": BIG_LENSES,
           "label": "Qwen2.5-7B"},
    "0.5b": {"id": "Qwen/Qwen2.5-0.5B", "dtype": torch.float32, "layers": list(range(9, 23)),
             "lens_dir": SMALL_LENSES, "label": "Qwen2.5-0.5B"},
}

# lens id -> (label, file stem in the lens folder; None = logit lens). Same names on both models.
LENSES = {
    "logit": ("Logit lens", None),
    "uniform": ("Uniform (mixed pool)", "random_mixed_n100"),
    "ours_wiki": ("Ours → wiki", "top_mixed_wiki_n100"),
    "ours_stories": ("Ours → stories", "top_mixed_stories_n100"),
    "ours_python": ("Ours → python", "top_mixed_python_n100"),
    "uniform_wiki": ("Uniform (wiki only)", "random_wiki_n100"),
    "uniform_stories": ("Uniform (stories only)", "random_stories_n100"),
    "uniform_python": ("Uniform (python only)", "random_python_n100"),
}
TOP_K = 5


def load(model_key: str):
    """Model, tokenizer and every lens, on the GPU."""
    spec = MODELS[model_key]
    model, tok = load_model(dtype=spec["dtype"], model_id=spec["id"])
    lenses = {}
    for lens_id, (_, stem) in LENSES.items():
        lens = (JLens.identity(spec["layers"], model.config.hidden_size) if stem is None
                else JLens.load(spec["lens_dir"] / f"{stem}.pt"))
        lens.jacobians = {l: lens.jacobians[l].cuda() for l in spec["layers"]}
        lenses[lens_id] = lens
    return model, tok, lenses


def pill_text(tok, token_id: int) -> str:
    """Token as it should appear in a pill: no leading space, newlines visible."""
    s = tok.decode([token_id])
    s = s.replace("\n", "↵").replace("\t", "⇥")
    return s.strip() or "␣"


@torch.no_grad()
def readout(model_key: str, model, tok, lenses, prompt: str, concept: str | None = None,
            domain: str | None = None, raw: bool = False) -> dict:
    """raw=True adds each pill's exact token text, so the live page can append a clicked token to the prompt."""
    layers = MODELS[model_key]["layers"]
    device = next(model.parameters()).device
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    acts, logits = residuals(model, ids, layers)
    concept_ids = word_tokens(tok, concept) if concept else []
    concept_set = set(concept_ids)
    concept_t = torch.tensor(concept_ids, device=device) if concept_ids else None

    def pills(lg: torch.Tensor):  # [T, V] -> per position list of pills
        probs = lg.softmax(-1)
        p, idx = probs.topk(TOP_K, dim=-1)
        return [[[pill_text(tok, int(i)), round(float(q), 4), int(i) in concept_set]
                 + ([tok.decode([int(i)])] if raw else []) for i, q in zip(ri, rp)]
                for ri, rp in zip(idx.tolist(), p.tolist())]

    def ranks(lg: torch.Tensor):
        if concept_t is None:
            return None
        best = lg[:, concept_t].max(dim=-1, keepdim=True).values
        return ((lg > best).sum(-1) + 1).tolist()

    out = {"model": model_key, "prompt": prompt, "concept": concept, "domain": domain,
           "tokens": [tok.decode([int(i)]) for i in ids[0]],
           "rows": sorted(layers, reverse=True),
           "final": pills(logits[0]), "lenses": {}}
    for lens_id, lens in lenses.items():
        top, rank = {}, {}
        for l in layers:
            lg = decode(model, acts[l][0].float() @ lens.jacobians[l].T)  # [T, V]
            top[l] = pills(lg)
            rank[l] = ranks(lg)
        out["lenses"][lens_id] = {"top": top, "rank": rank}
    return out
