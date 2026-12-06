# Readout viewer

A local web page that compares lens readouts for the same prompt. For any token in a prompt, it
shows the top 5 tokens that each lens reads out at each layer. 2–4 lenses appear side by side,
and the prompt's hidden concept is in bold. The design notes are in `PLAN.md`.

## View it (no GPU needed)

```
python -m viewer.serve            # http://localhost:8000
```

To view from a laptop, run `ssh -L 8000:localhost:8000 <server>` and open http://localhost:8000.
The readouts for all 185 prompts on both models are precomputed in `viewer/data/`, so this step
needs only the Python standard library.

- **Sidebar:** the prompts. Featured comes first, then each domain: picked prompts, then "All".
- **Prompt bubble:** click a token to read that position.
- **Keys:** ↑/↓ change the prompt, ←/→ change the token, F toggles figure mode.
- **Top bar:** the model (7B: layers 14, 21; 0.5B: layers 9–22), the number of panels, and a
  "concept rank" toggle that tags each row with the concept's rank in that readout.
- **Figure mode:** hides everything except the bubble and the panels, ready to screenshot.
- **The URL** stores the whole view (model, prompt, position, lenses, toggles), so you can re-open
  a figure from its link.

## Free text (your own prompts)

```
HF_HOME=<where Qwen2.5-7B is cached> python -m viewer.serve --live     # then open /live.html
```

This loads both models and their lenses onto the GPU (about 16 GB) and reads any prompt you type.
`--models 0.5b` loads only the small model. Without `--live`, the page says the backend is off.

## Lenses

All lenses are fit on 100 windows.

| Label | Windows |
|---|---|
| Logit lens | none (no transport) |
| Uniform (mixed pool) | 100 random windows from the mixed pool (334 wiki, 333 stories, 333 python) |
| Ours → wiki / stories / python | the 100 mixed-pool windows most similar to the target domain (centered cosine of mean residuals), chosen per layer |
| Uniform (wiki / stories / python only) | 100 random windows from one domain |

- **7B:** the lenses fit on the cluster (`src/big_model.py`, `hpc/PLAN-7b.md`).
- **0.5B:** `python -m viewer.build fit-small` refits the same recipe from the cached Jacobians:
  the same random windows, and top-n chosen with the 0.5B model's own features.

## Rebuild the data (GPU)

```
python -m viewer.build fit-small          # 0.5B lenses -> $JLENS_VIEWER_LENSES
python -m viewer.build data --model 7b    # needs HF_HOME with Qwen2.5-7B and the 7B lenses
python -m viewer.build data --model 0.5b
python -m viewer.build index              # prompt list and per-domain picks
```

**Prompts:** the pass@k prompt sets (`data/prompts/pass_at_k.json`), plus four showcase prompts:
Mars (two versions), Tokyo → yen, and the French antonym.

**Domain picks:** a fixed rule on the 7B readout at the last token, using the best rank over the
two layers. Per domain it takes the 2 prompts where ours beats uniform most clearly (ours in the
top 5) and 1 where uniform beats ours. It would also take 1 prompt where every lens, including the
logit lens, gets the concept, but no prompt meets that on 7B.
