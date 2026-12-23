HYPOTHESIS NOT SUPPORTED UNDER TESTED CONSTRAINTS

# FlyBrain Trial 8 · fixed-connectome DNg02 study

The eight-condition primary experiment and the separate six-condition yaw-withheld experiment completed all four development folds. All candidate models failed the preregistered stability requirement. None qualified for refitting. The biological steering hypothesis remains open under other physiological assumptions.

## Primary results

Each row uses the same 80 out-of-fold textures and neural seed 7. Each fold trained on 60 whole textures with seeds 1, 3 and 5. Every evaluation included matched static controls, stimulation and recovery. The gates require 72 paired yaw reversals and 64 bilateral regressive responses here. One directional hit requires all four correctly signed side changes with at least 0.5 spikes/s/cell each after static correction. The calcium ceiling was 0.11669, given an original RMSE of 0.12965.

| Model | Paired yaw | Regressive | Stable | Recovered | Mean saturated groups during static | Calcium RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 36 | 0 | 0 | 349.86 | 0.12965 |
| December shared threshold | 0 | 37 | 0 | 0 | 350.45 | 0.12900 |
| M0 conductances | 0 | 8 | 0 | 0 | 192.04 | 0.12886 |
| A · group saturation penalty | 0 | 20 | 0 | 8 | 47.23 | 0.20355 |
| B · A plus partial normalization | 0 | 10 | 0 | 57 | 26.09 | 0.12793 |
| C · B plus lower visual offset and pathway gains | 0 | 21 | 0 | 65 | 19.49 | 0.14021 |

B achieved the lowest trained calcium error. This was 1.33% lower than the original and worse than predicting the scalar training mean (0.12195) or zero (0.12679). C reduced the average number of saturated groups by 89.9% versus M0. Every static movie still had at least one saturated group. The fixed observer covers all 25 cells, while Namiki et al. recorded a labeled subset. No inference of absolute biological amplitude is justified.

**Directional diagnosis.** Under C, the mean left/right changes were +1.630/+0.531 Hz per cell for left yaw and +1.794/+0.620 for right yaw. Both sides increased on average. Only four textures had the intended differential ordering for both turns, and zero had all four required signs even before applying margins. During regressive motion the means were +0.691/+0.471. Texture pairs remain the unit of success.

**Exploratory localization.** The independent visual audit reproduced all 320 release hashes. At the lower tonic offset the T4b response had the expected across-side ordering for 75/80 pairs. Direct excitatory entry drive to H2 exhibited that ordering on 7/80 using unnormalized counts, 47/80 with partial normalization, and 63/80 when divided by each recipient's total positive visual weight in an offline calculation. This last quantity is a diagnostic of the arriving signal. None of these comparisons measures DNg02 yaw. The H2 pair has 7,439 and 12,920 units of positive visual input weight. There is no direct H2-to-DNg02 edge. In model C, mean H2 spikes favored the right for both rotations. The strongest imbalance comes before movement decoding.

**Optimistic ceiling.** For every texture separately, a linear program checked whether arbitrary nonnegative mixtures totaling one on each side could satisfy both opposed responses from those same saved spike trains. Even with this extra freedom, the maximum numbers of feasible texture pairs were 30, 38 and 30 for A, B and C. This rules out rescuing these fixed responses by population averaging alone. It says nothing about retraining the physiology. No mixture was used to drive or score the model.

**Ablations and identifiability.** Each C gain was reset to unity independently. Additional checks restored the original incoming-weight transform, visual offset or all four pathway gains together. None achieved even one paired yaw reversal. Removing the normalization raised regressive hits to 33 but increased calcium RMSE to 0.28015. The PS080 perturbation had zero sensitivity on the registered training batches in all four folds. Sixteen groups saturated on all 80 static controls in C, with no direct mapped input to these groups. This association motivates a separate test of recurrent drive.

## Secondary results

The yaw-withheld fits A, B and C achieved 15, 14 and 8 bilateral regressive successes respectively, with zero fully stable textures. Resetting C's four pathway gains together improved bilateral responses to 18 and RMSE to 0.11913. The validation response remained unstable. No secondary checkpoint qualified, so zero-shot yaw transfer was not evaluated.

## Architecture and interpretation

```text
LED movie → eye sampling → frozen FlyVis → 11,822 mapped entry cells
  → signed, directed FAFB v783 brain (139,255 cells, 2,700,513 pairs)
  → 13 left + 12 right DNg02 spike trains
  → spike margins and fixed calcium observer → comparison with published means
  → only after validation, bilateral neural yaw → Webots
```

| Source | Components |
|---|---|
| Anatomical data | Graph, synapse counts, annotated identities and sides |
| Physiological data | [Namiki et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9206711/) condition means |
| Engineered assumptions | Input conversion, transmitter-to-sign rule, conductance dynamics, normalization, loss, fixed calcium kernel, decoder |
| Learned | Two shared gains for A and B. C also learns PS041, PS080 and PS249 onto DNg02 plus T4b/T5b onto H2. All are dimensionless, initially 1 and constrained to 0.5–2. |

The input normalization uses the square root of 596 divided by total incoming absolute weight above that reference. The tonic offset is 10 Hz equivalent for A and B and 5 for C. The highest sustained group rates above 225 Hz/cell incur a training penalty. The hard threshold remains 300 Hz/cell in adjacent one-second bins. Exact integer-count decisions follow the prior count erratum. Code, splits, priors, constants and trajectory hashes are in the registration and receipts.

The prespecified eligibility check excluded all models. No all-development refit, locked metrics, locked bootstrap interval, Webots claim or movement comparison is available. Locked textures test generalization to new simulated visual inputs, not to new biological individuals. Seeds 1 and 3 replayed identically on the same batch. Identical deterministic trajectories cannot establish neural-noise robustness.

## Verification and files

There were 1,080 completed Adam updates and 600 audited four-texture evaluation batches across the two arms. Nine local checks passed. The GPU replay reproduced all 6,248 legacy spikes. Independent scoring validated all saved optimizer trajectories, model decisions, timing receipts and batch hashes. Runtime interruptions were resumed from complete receipts. Opening balance 144.77 units, last release receipt 68.10. L4 and T4 runtimes were used when A100 was unavailable. No purchase.

- [Preregistration](../../dng02_trial8/preregistration.v2.json) · [hash](../../dng02_trial8/preregistration.v2.sha256) · [development manifest](../../dng02_trial7_design/development.json) · [tests](../../dng02_trial8/checks.log)
- [Primary audit](primary/verified.json) · [secondary audit](secondary/verified.json) · [primary scores and ablations](primary/analysis/scores.csv) · [secondary scores](secondary/analysis/scores.csv)
- [Primary folds](primary/analysis/folds.csv) · [all texture, condition and side results](primary/analysis/trials.csv) · [temporal and correlation metrics](primary/analysis/sides.csv) · [saturation](primary/analysis/saturation.csv)
- [Parameters and losses](primary/analysis/training.csv) · [training curves](primary/analysis/learning.png) · [A traces](primary/analysis/A.png) · [B traces](primary/analysis/B.png) · [C traces](primary/analysis/C.png)
- [Directional contrast](primary/analysis/direction.csv) · [optimistic limits](primary/analysis/optimistic_limits.csv) · [visual replay](primary/visual/diagnosis.csv) · [individual neurons](primary/analysis/cells.csv) · [pathway probes](primary/analysis/probes.csv)


[Offline replay and full development reproduction](../../README.md)
