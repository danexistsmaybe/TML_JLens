# Readout viewer: plan

The brief (P10) asks for "a viewer comparing lens readouts for the same prompt". This is a local
web page that shows, for one prompt and one token position, what each lens reads out at each layer.
It is laid out so that screenshots work as slide figures.

## What it looks like

- **Top bar:** model toggle (Qwen2.5-7B / Qwen2.5-0.5B), panel count (2–4), a "show concept rank"
  toggle (off by default) and a "figure mode" toggle.
- **Sidebar:** prompt list. **Featured** first: rainbow, Santa, pirate, surprise, snow, factorial,
  Mars, Tokyo→yen, the French antonym. Then **Wiki**, **Stories** and **Python**: about 4 picked
  prompts each, then "all" (every pass@k prompt in that domain). Each entry has a short label
  (the hidden concept) and the start of the prompt. Up and down arrow keys move through the list.
- **Prompt bubble:** the prompt as clickable tokens. Clicking one sets the position for every
  panel. The default is the last token, where pass@k is scored.
- **Panels (2–4 side by side, same layout as the Anthropic figure):** a lens dropdown at the top.
  Rows run from the final layer at the top down to the first layer at the bottom, with **layer
  numbers** (not percentages). Each row holds the top **5** tokens as pills. The hidden concept is
  **bold**, and nothing else is.
  - 7B rows: Final, 21, 14.
  - 0.5B rows: Final, 22, 21 … 9.
  - "Final" is the model's own next-token prediction, so it is the same in every panel.
- **Concept rank (toggle):** a small gray tag per row, e.g. "Mars #10". It shows where the concept
  ranks in that lens's readout at that layer when it isn't in the top 5.
- **Figure mode:** hides the sidebar and controls, leaving only the bubble and panels at a fixed
  width on a light background, ready to screenshot.
- **Default panels:** logit lens | uniform (mixed pool) | ours → the prompt's domain.

## Lenses (both models, all fit on 100 windows)

| Dropdown label | 7B file | What it is |
|---|---|---|
| Logit lens | (identity) | No transport |
| Uniform (mixed pool) | `random_mixed_n100` | 100 random windows from the mixed pool (334 wiki / 333 stories / 333 python) |
| Ours → wiki / stories / python | `top_mixed_{wiki,stories,python}_n100` | The 100 mixed-pool windows most similar to the target domain, chosen per layer |
| *(below a divider)* Uniform wiki / stories / python | `random_{wiki,stories,python}_n100` | 100 random windows from one domain |

- **7B:** these are the cluster lenses at layers 14 and 21, used as they are.
- **0.5B:** I'll build the same lenses from the cached Jacobians, at layers 9–22. They use the same
  random windows. Ours runs the same recipe as the 7B `select` step, scored with the 0.5B
  model's own cached features. All 3,000 fit windows are cached at all 23 layers.
- **Not included:** the n = 50 lenses.

## Prompts

- All 181 pass@k prompts that have a single-token concept, plus the Featured extras.
- Domain picks, chosen by a fixed rule on the 7B ranks, about 4 per domain:
  - 2 where ours beats uniform most clearly;
  - 1 where uniform beats ours;
  - 1 that every lens, including the logit lens, gets.

  I'll show you the list so you can veto or swap prompts.

## Files

```
viewer/
  build.py      precompute: python -m viewer.build [--model 7b|0.5b]  (GPU, run once)
  readout.py    one prompt -> readout JSON (shared by build and the live server)
  serve.py      python -m viewer.serve [--port 8000] [--live]
  static/index.html   the viewer (plain HTML/CSS/JS, no build step, no external libraries)
  static/live.html    free-text page
  data/<model>/<prompt_id>.json, data/<model>/index.json   precomputed readouts (committed)
```

- Each JSON file holds every position × every lens × every row: the top 5 tokens with their
  probabilities, plus the concept rank. That's roughly 100–300 KB per prompt, and a few tens of MB
  in total.
- `serve.py` uses only the Python standard library when serving precomputed data. No GPU is needed
  to browse.
- `--live` loads both models and the lenses onto the GPU (about 16 GB) and adds `/api/readout`.
  `live.html` posts free text to it and draws the same panels. Without `--live`, the page says the
  backend is off.
- 0.5B lenses are saved under `/localtmp/.../viewer_lenses/` for `--live`. The 7B lenses already
  live in `big/Qwen2.5-7B/lenses/`. Neither goes in git, because they're too big.

## Running it from your laptop

```
# on ft2
.venv/bin/python -m viewer.serve            # add --live for free text
# on the laptop
ssh -L 8000:localhost:8000 <ft2 host>   ->   http://localhost:8000
```

## Order of work

1. Fit the 0.5B lenses.
2. Write `readout.py`, then precompute both models.
3. Choose the domain picks and send you the list.
4. Build `index.html` and figure mode, and check that screenshots look right.
5. Add `--live` and `live.html`.
6. Write the README section, and add `viewer/` to CODE.md.
