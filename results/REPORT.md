# Preliminary results (test, 2026-11-02)

Prompts were reviewed by the user on 2026-11-15 and accepted unchanged. Figures are in `figures/`; paired differences and per-layer numbers are in `tables/`.

## Main findings

1. **Known domains: the methods recover the domain's lens.** Jacobian error reaches the oracle (wiki 0.499 vs 0.498, stories 0.349 vs 0.347, from 0.560 and 0.420 for the uniform pool). Top-10 overlap rises from about 0.65 to about 0.94, near the 0.95–0.97 that a separate 500-window oracle reaches.
2. **Pass@k doesn't respond to the corpus.** The methods leave the AUC gap unchanged in every domain. Even the two oracles mostly can't be told apart, except stories at pass@50. So this metric can't detect a gain here, and we should report it as uninformative about corpus choice.
3. **Swaps go both ways.** Similarity against the uniform pool: wiki +0.04, python +0.09, stories −0.15. On stories, the wiki oracle beats the stories oracle (0.74 vs 0.58), so a matching corpus can hurt. The loss is spread across most templates and mostly fades at α = 2. We have no explanation yet.
4. **New domain: a real gain, far from the ceiling.** On python, Jacobian error falls from 0.762 to 0.701 against an oracle at 0.474, and nearly all the weight lands on wiki windows.
5. **Within a domain: selection doesn't beat random.** At ESS or n of 100, selected windows have higher Jacobian error than random ones in all three domains (for example, wiki 0.524 vs 0.501). Wider selection is worse than the uniform fit on Jacobian error (wiki 0.542 vs 0.498) and shows no swap gain. Python's AUC gap rises slightly with selection (+0.014 to +0.017), which is the one small positive, and it may come from the digit controls.
6. **Very few windows are enough.** An oracle fit on 10 windows has nearly the same AUC gap as one fit on 1000 (wiki 0.656 vs 0.652), and Jacobian error levels off by about 50 windows. That may explain why selection has so little room to help.
7. **Every J-lens beats the logit lens on the window metrics and on swaps.** Those are Jacobian error, overlap and edit error. The AUC gap also favors the J-lens in all three domains, though on python the margin is narrower and the pass@10 gap doesn't separate them.

## Depth: layers 9–22 and swaps within bands

Every metric at each band layer for all 142 lens runs, plus swaps editing only 9–12, 13–16 or 17–22 (added 2026-11-15). Figures: `figures/depth_exp{1,2,3}.png`, `figures/swap_bands.png`, `figures/swap_bands_exp3.png`.

1. **Fit and readouts: the corpus matters less, in absolute terms, deeper in the band.** The uniform pool's Jacobian error minus the domain oracle's falls from 0.13 at layer 9 to 0.02 at layer 22 on wiki, from 0.07 to 0.02 on stories, and from 0.36 to 0.11 on python. Its top-10 overlap with a disjoint oracle rises from about 0.53 to 0.91 on wiki and stories, and from 0.19 to 0.77 on python. In relative terms the picture is mixed: the pool's excess error shrinks on wiki (20% at layer 9, 12% at 22) but grows on stories (13% to 32%) and python (57% to 97%), because all errors fall with depth.
2. **The methods track the oracle at every layer on known domains, and stay far from it on python at every layer.** Similarity and top-n are within 0.003 of the oracle's Jacobian error at all 14 layers on wiki and stories. On python they close about a third of the pool-to-oracle gap at layers 9–11 and about a tenth at 21–22, and their overlap gain is small everywhere (+0.04 to +0.13).
3. **Swaps: with a domain-matched lens, the causal directions sit in the early and middle layers.** On wiki, editing only 9–12 or only 13–16 swaps about as often as editing the whole band at α = 1 (0.63–0.69 against 0.67–0.71), and 17–22 alone about two thirds as often (0.41–0.46). Stories is similar (9–12: 0.55–0.58, 17–22: 0.24–0.27). On python, only the python oracle works early (0.34 in 9–12); the pool and our methods barely swap there (0.01–0.09) and do better in 17–22 (0.20–0.24), like the logit lens, which swaps almost never in 9–16 and a little in 17–22.
4. **Swaps at α = 2: a narrower band beats the whole band for domain-matched lenses.** We expected fewer edited layers to swap less, and at α = 1 that mostly holds. At α = 2, though, 9–12 and 13–16 beat the whole band for every lens on wiki (0.62–0.68 against 0.40–0.43) and stories (0.71–0.79 against 0.56), and for the python oracle (0.51 against 0.32). Doubling the swap at all 14 layers seems to overshoot. Python's mismatched lenses don't show this: their early bands stay at or below the whole band.
5. **Python: the corpus effect on swaps sits in the early layers.** The python oracle beats the uniform pool by 0.33 (9–12) and 0.28 (13–16) at α = 1, but only 0.05 at 17–22, an interval that includes zero. Our methods recover a small part of that: +0.07 in 9–12.
6. **Stories: the swap loss under matched lenses mostly needs the whole band.** On the whole band at α = 1, similarity trails the uniform pool by 0.15. Within single bands the gap is −0.03, −0.07 and −0.03, with intervals that include zero.
7. **Pass@k at a single layer does respond to the corpus, mostly in layers 10–14.** The best-layer headline hides this, because the late layers, where lenses agree, set the best rank. Layer by layer, each known domain's own oracle beats the other domain's oracle at layers 10–14 (by 0.04–0.08 in AUC gap; wiki 10–13, stories 12–14), and the python oracle beats the pool at 7 of the 14 layers (by 0.05–0.10). The stories oracle trails the wiki oracle at 18–22 (−0.02 to −0.04). Our methods' per-layer effects are small and mixed in sign (−0.03 to +0.06). These are many uncorrected comparisons, so single layers shouldn't be read alone.
8. **Within a domain, selection still doesn't help at any layer.** Selected windows (n = 100) have higher Jacobian error than random ones at every layer in all three domains, by 0.003 to 0.031, with the gap shrinking toward layer 22. Band swaps show a few significant differences on stories in 9–16, in both directions (−0.09 to +0.06), and one small python gain (+0.04 for top-n 500 in 9–12, α = 1).
9. **Edits: the lens predicts edits best at layers 17–19, and the corpus matters most at 9–11.** Even the domain oracle's edit error is U-shaped in depth (wiki 0.95 at layer 9, 0.24 at 18, 0.69 at 22). At layers 9–11 the uniform pool's error is about twice the oracle's on wiki (1.7–2.2 against 0.9–1.2), and similarity matches the oracle there; on python the pool reaches 3.2–3.6 against 0.7 for the oracle, and similarity removes 40–66% of the pool's excess error. From layer 20 on, the lenses' differences are small, and only a few remain significant. On stories it goes the other way: the uniform pool predicts edits better than the stories oracle at 9–11 (0.58–0.60 against 0.73–0.84), and slightly better through layer 19. That fits the stories swap puzzle: a stories-matched lens is causally worse at early layers, even though it fits stories Jacobians better.

### Swap success by band, deployed on wiki

| Lens | α=1, 9–12 | 13–16 | 17–22 | 9–22 | α=2, 9–12 | 13–16 | 17–22 | 9–22 |
|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.16 | 0.12 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.19 | 0.20 ± 0.19 |
| Uniform pool | 0.63 ± 0.30 | 0.65 ± 0.29 | 0.41 ± 0.22 | 0.67 ± 0.28 | 0.62 ± 0.25 | 0.63 ± 0.25 | 0.24 ± 0.17 | 0.40 ± 0.17 |
| Random weights | 0.63 ± 0.30 | 0.65 ± 0.29 | 0.40 ± 0.22 | 0.67 ± 0.28 | 0.62 ± 0.25 | 0.63 ± 0.25 | 0.24 ± 0.17 | 0.40 ± 0.17 |
| Random n | 0.63 ± 0.30 | 0.65 ± 0.30 | 0.41 ± 0.22 | 0.67 ± 0.28 | 0.62 ± 0.25 | 0.63 ± 0.25 | 0.24 ± 0.17 | 0.40 ± 0.17 |
| Similarity weighting | 0.67 ± 0.31 | 0.69 ± 0.31 | 0.46 ± 0.23 | 0.71 ± 0.28 | 0.67 ± 0.20 | 0.65 ± 0.22 | 0.25 ± 0.18 | 0.43 ± 0.17 |
| Top-n selection | 0.67 ± 0.31 | 0.69 ± 0.31 | 0.44 ± 0.23 | 0.70 ± 0.27 | 0.67 ± 0.20 | 0.65 ± 0.22 | 0.25 ± 0.18 | 0.43 ± 0.17 |
| Wiki oracle (1000) | 0.66 ± 0.32 | 0.69 ± 0.31 | 0.44 ± 0.23 | 0.70 ± 0.26 | 0.68 ± 0.19 | 0.65 ± 0.22 | 0.25 ± 0.18 | 0.43 ± 0.17 |
| Stories oracle (1000) | 0.44 ± 0.23 | 0.40 ± 0.19 | 0.35 ± 0.21 | 0.63 ± 0.27 | 0.57 ± 0.28 | 0.64 ± 0.27 | 0.26 ± 0.18 | 0.31 ± 0.18 |
| Domain oracle (500) | 0.66 ± 0.32 | 0.69 ± 0.31 | 0.44 ± 0.23 | 0.70 ± 0.26 | 0.68 ± 0.19 | 0.65 ± 0.22 | 0.25 ± 0.18 | 0.43 ± 0.17 |

### Swap success by band, deployed on stories

| Lens | α=1, 9–12 | 13–16 | 17–22 | 9–22 | α=2, 9–12 | 13–16 | 17–22 | 9–22 |
|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.04 ± 0.04 | 0.07 ± 0.07 | 0.03 ± 0.03 | 0.08 ± 0.05 | 0.12 ± 0.08 | 0.12 ± 0.06 |
| Uniform pool | 0.58 ± 0.12 | 0.53 ± 0.08 | 0.26 ± 0.10 | 0.69 ± 0.13 | 0.79 ± 0.10 | 0.74 ± 0.15 | 0.54 ± 0.18 | 0.56 ± 0.14 |
| Random weights | 0.58 ± 0.12 | 0.53 ± 0.08 | 0.27 ± 0.10 | 0.69 ± 0.12 | 0.79 ± 0.10 | 0.74 ± 0.14 | 0.54 ± 0.18 | 0.57 ± 0.15 |
| Random n | 0.59 ± 0.12 | 0.53 ± 0.08 | 0.27 ± 0.10 | 0.67 ± 0.12 | 0.79 ± 0.10 | 0.74 ± 0.14 | 0.54 ± 0.19 | 0.56 ± 0.15 |
| Similarity weighting | 0.55 ± 0.10 | 0.45 ± 0.07 | 0.24 ± 0.09 | 0.54 ± 0.10 | 0.71 ± 0.10 | 0.79 ± 0.13 | 0.52 ± 0.18 | 0.56 ± 0.15 |
| Top-n selection | 0.56 ± 0.11 | 0.47 ± 0.08 | 0.24 ± 0.09 | 0.55 ± 0.11 | 0.72 ± 0.09 | 0.79 ± 0.13 | 0.51 ± 0.18 | 0.56 ± 0.15 |
| Wiki oracle (1000) | 0.58 ± 0.08 | 0.50 ± 0.08 | 0.24 ± 0.09 | 0.74 ± 0.09 | 0.74 ± 0.15 | 0.74 ± 0.12 | 0.53 ± 0.18 | 0.62 ± 0.19 |
| Stories oracle (1000) | 0.57 ± 0.12 | 0.49 ± 0.07 | 0.24 ± 0.09 | 0.58 ± 0.11 | 0.72 ± 0.09 | 0.79 ± 0.13 | 0.51 ± 0.18 | 0.56 ± 0.15 |
| Domain oracle (500) | 0.56 ± 0.11 | 0.48 ± 0.07 | 0.24 ± 0.10 | 0.57 ± 0.11 | 0.72 ± 0.09 | 0.79 ± 0.13 | 0.51 ± 0.18 | 0.56 ± 0.15 |

### Swap success by band, deployed on python

| Lens | α=1, 9–12 | 13–16 | 17–22 | 9–22 | α=2, 9–12 | 13–16 | 17–22 | 9–22 |
|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.01 ± 0.02 | 0.03 ± 0.05 | 0.15 ± 0.16 | 0.17 ± 0.16 | 0.02 ± 0.03 | 0.04 ± 0.06 | 0.19 ± 0.19 | 0.21 ± 0.18 |
| Uniform pool | 0.01 ± 0.02 | 0.09 ± 0.08 | 0.20 ± 0.16 | 0.26 ± 0.17 | 0.11 ± 0.08 | 0.19 ± 0.10 | 0.18 ± 0.17 | 0.27 ± 0.16 |
| Random weights | 0.01 ± 0.02 | 0.09 ± 0.09 | 0.22 ± 0.16 | 0.26 ± 0.17 | 0.12 ± 0.09 | 0.21 ± 0.11 | 0.18 ± 0.17 | 0.26 ± 0.15 |
| Random n | 0.01 ± 0.02 | 0.09 ± 0.09 | 0.21 ± 0.16 | 0.26 ± 0.17 | 0.12 ± 0.09 | 0.18 ± 0.10 | 0.18 ± 0.17 | 0.27 ± 0.15 |
| Similarity weighting | 0.08 ± 0.07 | 0.11 ± 0.09 | 0.23 ± 0.19 | 0.35 ± 0.21 | 0.24 ± 0.10 | 0.30 ± 0.16 | 0.23 ± 0.16 | 0.31 ± 0.15 |
| Top-n selection | 0.09 ± 0.07 | 0.10 ± 0.09 | 0.24 ± 0.19 | 0.36 ± 0.21 | 0.23 ± 0.11 | 0.28 ± 0.14 | 0.22 ± 0.16 | 0.31 ± 0.16 |
| Python oracle (1000) | 0.34 ± 0.14 | 0.37 ± 0.16 | 0.25 ± 0.20 | 0.48 ± 0.19 | 0.51 ± 0.12 | 0.47 ± 0.20 | 0.38 ± 0.19 | 0.32 ± 0.14 |
| Python oracle (500) | 0.34 ± 0.14 | 0.37 ± 0.16 | 0.25 ± 0.20 | 0.48 ± 0.19 | 0.51 ± 0.12 | 0.47 ± 0.20 | 0.38 ± 0.19 | 0.33 ± 0.14 |


## Before relying on this

- **Prompts were reviewed after the run.** The user reviewed them on their text, without per-prompt scores, on 2026-11-15 and accepted them unchanged, so these numbers stand.
- **Stories read positions depart from the paper.** Each story has one added token: a pronoun where “ The” would ask the model to name the described thing, otherwise “ The”. The user reviewed these choices and kept them (2026-11-15). Python implied prompts read at the end of the code, which is closer to the paper.
- **Python evaluate prompts saturate pass@10.** Their digit controls are as plausible as the targets, so control rates are high there. The CSV has per-type rows: on test, implied targets reach 37–41% at pass@50 under J-lenses with 0% control, against 13% for the logit lens.
- **Edit error.** The main size moved from 10% to 5% of activation norm before test, because an exact Jacobian already shows 24–33% error at 10%. With real lenses the two sizes give nearly the same error, so this changed little.
- **Intervals.** Paired differences aren't corrected for multiple comparisons. The three seeds' pools overlap, so seed spread understates true variability. Swap intervals rest on 9 templates and are wide, especially on wiki, where templates mostly score all or nothing.
- **Wider selection is topical.** Wiki picks favor road and river articles, and 420 of 1000 sit next to another pick in the source. That may be why it does poorly.
- **Scope.** One small model, Qwen2.5-0.5B. Jacobians were computed under NVIDIA driver 595, and scoring ran under 580. Correctness checks passed, and a cached Jacobian matched a fresh one to within 2e-4.
- **Depth analysis (2026-11-15).** Weighting settings (ESS and n) were chosen on validation at layers 12 and 18 and reused at every layer; weights are still computed per layer from that layer's features. The three swap bands (9–12, 13–16, 17–22) were set by the user before scoring, not chosen from results. Recomputing saved values at 12 and 18 reproduced them exactly.
- **Antisymmetric edit error now divides by the actual change.** Changed 2026-11-15, after test, as a definition change only (no rerun): it used to divide by the prediction. Numbers in the tables' ± part column changed; the main edit error didn't.

## Experiment 1: known domains

The pool holds 500 wiki and 500 stories windows. The lens is deployed on one of them, and an unlabeled validation sample picks the windows. Settings: ESS 400 and n = 400 for both.

### Deployed on wiki

| Lens | Jacobian error | Pass@10 | Control | Pass@50 gap | AUC gap | Swap α=1 | Swap α=2 | Top-10 overlap | Sym. KL | Edit error |
|---|---|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.941 ± 0.003 | 0.16 ± 0.09 | 0.00 ± 0.00 | 0.62 ± 0.14 | 0.490 ± 0.063 | 0.12 ± 0.14 | 0.20 ± 0.19 | 0.057 ± 0.004 | 7.698 ± 0.128 | 1.51 ± 0.13 |
| Uniform pool | 0.560 ± 0.017 | 0.62 ± 0.14 | 0.02 ± 0.03 | 0.94 ± 0.07 | 0.650 ± 0.061 | 0.67 ± 0.28 | 0.40 ± 0.17 | 0.631 ± 0.008 | 0.625 ± 0.026 | 0.43 ± 0.06 |
| Random weights | 0.560 ± 0.017 | 0.62 ± 0.13 | 0.02 ± 0.03 | 0.94 ± 0.07 | 0.650 ± 0.061 | 0.67 ± 0.28 | 0.40 ± 0.17 | 0.631 ± 0.008 | 0.623 ± 0.026 | 0.43 ± 0.06 |
| Random n | 0.559 ± 0.017 | 0.62 ± 0.14 | 0.02 ± 0.03 | 0.94 ± 0.07 | 0.650 ± 0.061 | 0.67 ± 0.28 | 0.40 ± 0.17 | 0.632 ± 0.008 | 0.620 ± 0.026 | 0.42 ± 0.05 |
| **Similarity weighting** | 0.499 ± 0.016 | 0.57 ± 0.13 | 0.02 ± 0.03 | 0.90 ± 0.09 | 0.648 ± 0.061 | 0.71 ± 0.28 | 0.43 ± 0.17 | 0.933 ± 0.001 | 0.011 ± 0.000 | 0.46 ± 0.06 |
| **Top-n selection** | 0.499 ± 0.016 | 0.55 ± 0.13 | 0.00 ± 0.00 | 0.91 ± 0.08 | 0.647 ± 0.058 | 0.70 ± 0.27 | 0.43 ± 0.17 | 0.940 ± 0.001 | 0.009 ± 0.000 | 0.46 ± 0.06 |
| Wiki oracle (1000) | 0.498 ± 0.017 | 0.60 ± 0.13 | 0.00 ± 0.00 | 0.92 ± 0.07 | 0.652 ± 0.057 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.977 ± 0.001 | 0.001 ± 0.000 | 0.45 ± 0.06 |
| Stories oracle (1000) | 0.711 ± 0.017 | 0.60 ± 0.13 | 0.02 ± 0.03 | 0.92 ± 0.09 | 0.634 ± 0.066 | 0.63 ± 0.27 | 0.31 ± 0.18 | 0.374 ± 0.008 | 1.977 ± 0.070 | 0.69 ± 0.08 |
| Domain oracle (500) | 0.498 ± 0.017 | 0.61 ± 0.13 | 0.00 ± 0.00 | 0.92 ± 0.07 | 0.656 ± 0.057 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.953 ± 0.001 | 0.005 ± 0.000 | 0.46 ± 0.06 |

### Deployed on stories

| Lens | Jacobian error | Pass@10 | Control | Pass@50 gap | AUC gap | Swap α=1 | Swap α=2 | Top-10 overlap | Sym. KL | Edit error |
|---|---|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.924 ± 0.001 | 0.16 ± 0.10 | 0.04 ± 0.05 | 0.28 ± 0.14 | 0.306 ± 0.097 | 0.07 ± 0.07 | 0.12 ± 0.06 | 0.056 ± 0.003 | 7.205 ± 0.087 | 1.54 ± 0.11 |
| Uniform pool | 0.420 ± 0.008 | 0.28 ± 0.12 | 0.02 ± 0.03 | 0.40 ± 0.14 | 0.361 ± 0.093 | 0.69 ± 0.13 | 0.56 ± 0.14 | 0.663 ± 0.008 | 0.469 ± 0.028 | 0.29 ± 0.03 |
| Random weights | 0.417 ± 0.008 | 0.27 ± 0.12 | 0.02 ± 0.03 | 0.40 ± 0.14 | 0.360 ± 0.092 | 0.69 ± 0.12 | 0.57 ± 0.15 | 0.669 ± 0.008 | 0.452 ± 0.027 | 0.29 ± 0.03 |
| Random n | 0.421 ± 0.008 | 0.27 ± 0.12 | 0.02 ± 0.03 | 0.40 ± 0.14 | 0.358 ± 0.092 | 0.67 ± 0.12 | 0.56 ± 0.15 | 0.662 ± 0.008 | 0.475 ± 0.028 | 0.29 ± 0.03 |
| **Similarity weighting** | 0.349 ± 0.013 | 0.30 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.369 ± 0.094 | 0.54 ± 0.10 | 0.56 ± 0.15 | 0.937 ± 0.002 | 0.011 ± 0.000 | 0.32 ± 0.03 |
| **Top-n selection** | 0.349 ± 0.013 | 0.29 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.368 ± 0.094 | 0.55 ± 0.11 | 0.56 ± 0.15 | 0.944 ± 0.001 | 0.008 ± 0.000 | 0.32 ± 0.03 |
| Wiki oracle (1000) | 0.587 ± 0.008 | 0.22 ± 0.12 | 0.02 ± 0.03 | 0.34 ± 0.15 | 0.343 ± 0.094 | 0.74 ± 0.09 | 0.62 ± 0.19 | 0.416 ± 0.009 | 1.834 ± 0.088 | 0.40 ± 0.06 |
| Stories oracle (1000) | 0.347 ± 0.012 | 0.30 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.369 ± 0.095 | 0.58 ± 0.11 | 0.56 ± 0.15 | 0.983 ± 0.001 | 0.001 ± 0.000 | 0.30 ± 0.03 |
| Domain oracle (500) | 0.347 ± 0.012 | 0.28 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.367 ± 0.094 | 0.57 ± 0.11 | 0.56 ± 0.15 | 0.966 ± 0.001 | 0.003 ± 0.000 | 0.30 ± 0.03 |

## Experiment 2: new domain

The same pool, deployed on python, which it doesn't contain. Settings: ESS 25, n = 50. The python oracle is out of the method's reach and marks the ceiling.

### Deployed on python

| Lens | Jacobian error | Pass@10 | Control | Pass@50 gap | AUC gap | Swap α=1 | Swap α=2 | Top-10 overlap | Sym. KL | Edit error |
|---|---|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.942 ± 0.003 | 0.18 ± 0.11 | 0.10 ± 0.09 | 0.16 ± 0.10 | 0.218 ± 0.068 | 0.17 ± 0.16 | 0.21 ± 0.18 | 0.057 ± 0.006 | 8.863 ± 0.160 | 1.79 ± 0.18 |
| Uniform pool | 0.762 ± 0.014 | 0.30 ± 0.13 | 0.18 ± 0.11 | 0.32 ± 0.13 | 0.299 ± 0.068 | 0.26 ± 0.17 | 0.27 ± 0.16 | 0.236 ± 0.007 | 3.722 ± 0.087 | 0.99 ± 0.12 |
| Random weights | 0.763 ± 0.015 | 0.31 ± 0.13 | 0.19 ± 0.11 | 0.32 ± 0.13 | 0.295 ± 0.068 | 0.26 ± 0.17 | 0.26 ± 0.15 | 0.239 ± 0.006 | 3.703 ± 0.091 | 1.00 ± 0.12 |
| Random n | 0.762 ± 0.014 | 0.30 ± 0.13 | 0.18 ± 0.10 | 0.32 ± 0.13 | 0.299 ± 0.067 | 0.26 ± 0.17 | 0.27 ± 0.15 | 0.238 ± 0.007 | 3.690 ± 0.086 | 1.00 ± 0.11 |
| **Similarity weighting** | 0.701 ± 0.015 | 0.28 ± 0.13 | 0.22 ± 0.12 | 0.30 ± 0.12 | 0.295 ± 0.060 | 0.35 ± 0.21 | 0.31 ± 0.15 | 0.340 ± 0.008 | 2.781 ± 0.099 | 0.87 ± 0.11 |
| **Top-n selection** | 0.702 ± 0.015 | 0.30 ± 0.13 | 0.22 ± 0.12 | 0.29 ± 0.12 | 0.295 ± 0.061 | 0.36 ± 0.21 | 0.31 ± 0.16 | 0.335 ± 0.008 | 2.879 ± 0.106 | 0.87 ± 0.10 |
| Python oracle (1000) | 0.474 ± 0.026 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.32 ± 0.12 | 0.300 ± 0.067 | 0.48 ± 0.19 | 0.32 ± 0.14 | 0.979 ± 0.001 | 0.001 ± 0.000 | 0.57 ± 0.06 |
| Python oracle (500) | 0.475 ± 0.026 | 0.32 ± 0.13 | 0.22 ± 0.12 | 0.34 ± 0.13 | 0.303 ± 0.067 | 0.48 ± 0.19 | 0.33 ± 0.14 | 0.959 ± 0.001 | 0.004 ± 0.000 | 0.58 ± 0.06 |

## Experiment 3: within a domain

No domain shift. Windows close to the domain's centroid against random windows from the same domain, at fixed budgets. Wider selection takes the top 1000 of a much larger candidate set. Readout agreement doesn't apply here, because the uniform fit is itself the reference.

### Deployed on wiki

| Lens | Jacobian error | Pass@10 | Control | Pass@50 gap | AUC gap | Swap α=1 | Swap α=2 | Edit error |
|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.941 ± 0.003 | 0.16 ± 0.09 | 0.00 ± 0.00 | 0.62 ± 0.14 | 0.490 ± 0.063 | 0.12 ± 0.14 | 0.20 ± 0.19 | 1.51 ± 0.13 |
| Uniform fit (1000) | 0.498 ± 0.017 | 0.60 ± 0.13 | 0.00 ± 0.00 | 0.92 ± 0.07 | 0.652 ± 0.057 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.45 ± 0.06 |
| Random weights, ESS 100 | 0.501 ± 0.018 | 0.61 ± 0.13 | 0.01 ± 0.01 | 0.92 ± 0.07 | 0.654 ± 0.058 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.46 ± 0.06 |
| Random n = 100 | 0.500 ± 0.017 | 0.59 ± 0.13 | 0.01 ± 0.01 | 0.91 ± 0.08 | 0.653 ± 0.056 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.47 ± 0.06 |
| **Similarity, ESS 100** | 0.524 ± 0.013 | 0.62 ± 0.13 | 0.00 ± 0.00 | 0.90 ± 0.09 | 0.641 ± 0.057 | 0.71 ± 0.29 | 0.43 ± 0.19 | 0.48 ± 0.07 |
| **Top-n, n = 100** | 0.527 ± 0.013 | 0.54 ± 0.13 | 0.00 ± 0.00 | 0.90 ± 0.09 | 0.632 ± 0.058 | 0.71 ± 0.29 | 0.42 ± 0.18 | 0.47 ± 0.07 |
| Random weights, ESS 500 | 0.498 ± 0.017 | 0.61 ± 0.13 | 0.00 ± 0.00 | 0.92 ± 0.07 | 0.654 ± 0.057 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.46 ± 0.06 |
| Random n = 500 | 0.498 ± 0.017 | 0.61 ± 0.13 | 0.00 ± 0.00 | 0.92 ± 0.07 | 0.653 ± 0.057 | 0.70 ± 0.26 | 0.43 ± 0.17 | 0.45 ± 0.06 |
| **Similarity, ESS 500** | 0.501 ± 0.014 | 0.56 ± 0.14 | 0.00 ± 0.00 | 0.90 ± 0.09 | 0.649 ± 0.060 | 0.70 ± 0.27 | 0.43 ± 0.17 | 0.47 ± 0.06 |
| **Top-n, n = 500** | 0.500 ± 0.014 | 0.56 ± 0.14 | 0.00 ± 0.00 | 0.90 ± 0.09 | 0.647 ± 0.059 | 0.70 ± 0.27 | 0.44 ± 0.17 | 0.47 ± 0.06 |
| **Wider selection (top 1000)** | 0.542 ± 0.013 | 0.64 ± 0.13 | 0.00 ± 0.00 | 0.90 ± 0.09 | 0.641 ± 0.057 | 0.71 ± 0.29 | 0.41 ± 0.17 | 0.51 ± 0.08 |

### Deployed on stories

| Lens | Jacobian error | Pass@10 | Control | Pass@50 gap | AUC gap | Swap α=1 | Swap α=2 | Edit error |
|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.924 ± 0.001 | 0.16 ± 0.10 | 0.04 ± 0.05 | 0.28 ± 0.14 | 0.306 ± 0.097 | 0.07 ± 0.07 | 0.12 ± 0.06 | 1.54 ± 0.11 |
| Uniform fit (1000) | 0.347 ± 0.012 | 0.30 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.369 ± 0.095 | 0.58 ± 0.11 | 0.56 ± 0.15 | 0.30 ± 0.03 |
| Random weights, ESS 100 | 0.349 ± 0.012 | 0.29 ± 0.12 | 0.02 ± 0.03 | 0.45 ± 0.14 | 0.366 ± 0.094 | 0.58 ± 0.10 | 0.57 ± 0.15 | 0.30 ± 0.03 |
| Random n = 100 | 0.349 ± 0.012 | 0.29 ± 0.12 | 0.02 ± 0.03 | 0.44 ± 0.14 | 0.365 ± 0.093 | 0.57 ± 0.10 | 0.58 ± 0.15 | 0.30 ± 0.03 |
| **Similarity, ESS 100** | 0.365 ± 0.015 | 0.28 ± 0.12 | 0.02 ± 0.03 | 0.44 ± 0.14 | 0.357 ± 0.094 | 0.54 ± 0.09 | 0.56 ± 0.16 | 0.32 ± 0.04 |
| **Top-n, n = 100** | 0.366 ± 0.015 | 0.28 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.368 ± 0.095 | 0.54 ± 0.09 | 0.57 ± 0.16 | 0.31 ± 0.04 |
| Random weights, ESS 500 | 0.347 ± 0.012 | 0.29 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.369 ± 0.095 | 0.57 ± 0.11 | 0.56 ± 0.15 | 0.31 ± 0.03 |
| Random n = 500 | 0.348 ± 0.012 | 0.30 ± 0.12 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.367 ± 0.094 | 0.57 ± 0.10 | 0.56 ± 0.15 | 0.30 ± 0.03 |
| **Similarity, ESS 500** | 0.352 ± 0.014 | 0.30 ± 0.13 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.369 ± 0.093 | 0.53 ± 0.11 | 0.58 ± 0.16 | 0.31 ± 0.03 |
| **Top-n, n = 500** | 0.352 ± 0.014 | 0.30 ± 0.13 | 0.02 ± 0.03 | 0.46 ± 0.14 | 0.369 ± 0.094 | 0.53 ± 0.11 | 0.58 ± 0.16 | 0.31 ± 0.03 |
| **Wider selection (top 1000)** | 0.365 ± 0.016 | 0.32 ± 0.12 | 0.02 ± 0.03 | 0.44 ± 0.14 | 0.369 ± 0.096 | 0.53 ± 0.08 | 0.57 ± 0.14 | 0.31 ± 0.03 |

### Deployed on python

| Lens | Jacobian error | Pass@10 | Control | Pass@50 gap | AUC gap | Swap α=1 | Swap α=2 | Edit error |
|---|---|---|---|---|---|---|---|---|
| Logit lens | 0.942 ± 0.003 | 0.18 ± 0.11 | 0.10 ± 0.09 | 0.16 ± 0.10 | 0.218 ± 0.068 | 0.17 ± 0.16 | 0.21 ± 0.18 | 1.79 ± 0.18 |
| Uniform fit (1000) | 0.474 ± 0.026 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.32 ± 0.12 | 0.300 ± 0.067 | 0.48 ± 0.19 | 0.32 ± 0.14 | 0.57 ± 0.06 |
| Random weights, ESS 100 | 0.476 ± 0.026 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.33 ± 0.13 | 0.301 ± 0.068 | 0.49 ± 0.19 | 0.34 ± 0.14 | 0.59 ± 0.06 |
| Random n = 100 | 0.476 ± 0.026 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.33 ± 0.13 | 0.301 ± 0.067 | 0.49 ± 0.19 | 0.33 ± 0.14 | 0.58 ± 0.06 |
| **Similarity, ESS 100** | 0.493 ± 0.029 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.34 ± 0.14 | 0.318 ± 0.065 | 0.47 ± 0.18 | 0.35 ± 0.14 | 0.64 ± 0.07 |
| **Top-n, n = 100** | 0.495 ± 0.029 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.38 ± 0.14 | 0.317 ± 0.065 | 0.47 ± 0.18 | 0.36 ± 0.14 | 0.63 ± 0.07 |
| Random weights, ESS 500 | 0.474 ± 0.026 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.33 ± 0.13 | 0.299 ± 0.067 | 0.49 ± 0.19 | 0.34 ± 0.14 | 0.59 ± 0.06 |
| Random n = 500 | 0.475 ± 0.026 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.33 ± 0.13 | 0.301 ± 0.067 | 0.48 ± 0.19 | 0.34 ± 0.14 | 0.58 ± 0.06 |
| **Similarity, ESS 500** | 0.481 ± 0.028 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.36 ± 0.13 | 0.314 ± 0.065 | 0.49 ± 0.19 | 0.36 ± 0.14 | 0.60 ± 0.07 |
| **Top-n, n = 500** | 0.482 ± 0.028 | 0.34 ± 0.12 | 0.22 ± 0.12 | 0.36 ± 0.13 | 0.314 ± 0.065 | 0.49 ± 0.19 | 0.36 ± 0.14 | 0.60 ± 0.07 |
| **Wider selection (top 1000)** | 0.498 ± 0.029 | 0.34 ± 0.13 | 0.22 ± 0.12 | 0.40 ± 0.14 | 0.315 ± 0.067 | 0.47 ± 0.18 | 0.36 ± 0.14 | 0.64 ± 0.08 |
