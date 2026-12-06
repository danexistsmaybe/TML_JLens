# Design checks

Small one-off experiments behind specific design decisions. None of them is part of the main pipeline, and no headline number comes from them. Run each one from the repo root as `python -m analysis.design_checks.<name>`. All of them need a GPU, except `inspect_selected`, which only tokenizes.

| Script | Decision it supports | Result |
|---|---|---|
| `leveling_off.py` | How a window's Jacobian combines positions: **sum over later targets, mean over sources** (`src/jlens.py`) | Of three estimators, only this one keeps a window's Jacobian roughly the same size (0.8–1.15×) for windows of 20 to 128 tokens. Averaging over (source, target) pairs, or over targets, inflates short windows 20–40×. So short and long windows count equally in a lens average. Beyond about 30–50 later tokens the direction barely changes (cosine above 0.95). |
| `edit_linearity.py` | **Edit size of 5% of the activation norm** (moved from 10% before test), and reporting the antisymmetric edit error as an extra number | With a position's exact Jacobian, the antisymmetric part of an edit matches the prediction to 0.03% at 1% of the norm, so the metric code is right. The single-sign error, however, is already 13–20% at 5% and 24–33% at 10%, from the model's curvature. |
| `try_endings.py` | **Read positions** for pass@k prompts | Compares endings on validation prompts only, with 30-window lenses. Python "implied" prompts read at the end of the code, with nothing appended: 4/7 at pass@50 vs 0/7 for the logit lens. Stories end in " The", or in a pronoun where " The" would ask the model to name the target. Pronoun endings alone scored lower, 1/10 vs 5/10 at pass@10. |
| `probe_demo_prompts.py` | The prompts in **`src/demo.py`** | The paper's Mars prompt fails on Qwen2.5-0.5B: the model doesn't answer "red", and "Mars" never surfaces. The French antonym prompt (the J-lens shows "large/big" at layers 18–21) and the Tokyo-currency prompt (currency → Japan → yen) work. |
| `inspect_selected.py` | Disclosure for experiment 3's **wider selection** | The picks are topical: wiki favors road and river articles. Many picks sit next to another pick in the source: 420 of 1000 for wiki, 213 for stories, 271 for python. Only 48, 135 and 51 of them are already in the fit set. |

Output locations:
- `leveling_off.py` saves its data and figure to `analysis/out/` (gitignored); `--plot-only` redraws the figure from the saved data.
- The other scripts print to the terminal.
