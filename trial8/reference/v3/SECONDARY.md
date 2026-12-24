# Trial 8D · Yaw-withheld development results

**No checkpoint qualified for zero-shot yaw transfer.** All four models trained on non-yaw motion converged to silent DNg02 output on their respective validation folds. Across 80 distinct validation textures there were no DNg02 spikes. The active visual relays H2, LPi09 and LPi14 still responded, but neither member of the monitored PS041, PS080 or PS249 pairs fired. Only six of the 318 direct DNg02 afferents were monitored individually. The observations do not isolate one causal synapse.

| Intervention | Stable / 80 | Bilateral regressive / 80 | Saturation-free / 80 | Calcium RMSE |
|---|---:|---:|---:|---:|
| Original simulator | 0 | 36 | 0 | 0.12374 |
| December threshold | 0 | 37 | 0 | 0.12420 |
| M0 fixed conductance | 0 | 8 | 0 | 0.12735 |
| D fitted | 0 | 0 | 80 | 0.12403 |
| Reset excitatory gain | 7 | 0 | 80 | 0.13687 |
| Reset inhibitory gain | 0 | 0 | 80 | 0.12403 |
| Reset visual gain | 0 | 0 | 80 | 0.12403 |
| Remove recurrent compression | 0 | 15 | 0 | 0.12663 |
| Remove bilateral input balancing | 0 | 0 | 80 | 0.12403 |
| Reset all three gains | 6 | 0 | 80 | 0.13981 |

The silent prediction equaled zero calcium change and failed the minimum baseline guard on all 80 textures. Static drift and recovery passed trivially. Resetting excitation alone returned some spikes on every texture, but did not restore bilateral activation. Removing compression restored bilateral responses in 15 cases and restored saturation in all 80. All three local sensitivity norms were zero at the fitted point on each of the four prespecified training batches. The learned gains cannot be uniquely interpreted as physiological estimates.

These data concern the six non-yaw conditions. The eight-condition primary question remains separate. No locked scores were accessed. Completed 180 Adam steps and 200 four-texture evaluation batches. Checkpoints were restored across interrupted Colab allocations. The control and ablation comparisons use the same held-out folds and seed 7.

[Scores and ablations](secondary/analysis/scores.csv) · [Individual folds](secondary/analysis/folds.csv) · [Relay activity](secondary/analysis/pathway.csv) · [Spike and calcium traces](secondary/analysis/D.png) · [Training trajectories](secondary/analysis/training.csv) · [Audit and hashes](secondary/verified.json)

Recompute all available v3 scores with `python trial8/replay.py v3` from the repository root.
