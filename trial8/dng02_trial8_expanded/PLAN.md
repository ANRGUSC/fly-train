# Trial 8E · Expanded physiological experiment

**Question.** Does giving each stage different synaptic efficacy, temporal integration and spike sensitivity let the preserved fly circuit reverse its output?

Earlier fits often increased both sides for either rotation. The C model also had persistent saturation in groups without direct mapped inputs. A global excitation change acts on the visual recipients, recurrent cells and descending neurons together. E separates these mechanisms while keeping the exact connectome and targets.

## Twenty degrees of freedom

Group membership follows a strict priority. The 25 DNg02 cells come first, then their 318 direct afferents, then 5,417 other mapped-input recipients, then the remaining 121,673 internal neurons. The 11,822 clamped visual inputs are separate. Each group shares parameters across left and right sides. The saved parameter order runs from the remaining internal cells to DNg02. The [code](src/physiology.py) maps coefficients to physical units.

| Parameters | Count | Initial | Limits | Rationale |
|---|---:|---:|---:|---|
| Excitatory efficacy by receiving group | 4 | 1× | 0.5–2× | Separate sensory drive from recurrent amplification |
| Inhibitory efficacy by receiving group | 4 | 1× | 0.5–2× | Let suppression vary independently by stage |
| Output gains of T4/T5 pairs a, b, c, d | 4 | 1× | 0.5–2× | Preserve distinct visual channels through the existing synapses |
| Membrane time constant by receiving group | 4 | 20 ms | 10–40 ms | Change temporal integration |
| Firing threshold by receiving group | 4 | −45 mV | −47.05 to −42.10 mV | Change sensitivity while keeping reset and refractory period fixed |

Cell identities and edges are anatomical inputs. The grouping, normalization, initial values, bounds, priors and time discretization are engineered assumptions. All 20 multipliers are learned. Conductances are positive scalings of signed pathways. Spike thresholds use −52 + 7√g mV, where g is the fitted multiplier. The same fixed calcium kernel scores the same published condition means.

## Design and attribution

E preserves D's fixed normalization, the 80-texture development pool, four folds, ordered static, motion and recovery windows, and all eligibility gates. The secondary arm uses six non-yaw conditions. The primary uses all eight. Each fold shuffles 60 training textures once, cycling training seeds 1, 3, 5 over 15 four-texture batches. Seed 7 evaluates the other 20. V2 and D used three passes. Earlier repeated seeds gave identical trajectories. The new learning rate schedule of 0.060 to 0.006 triples the per-step rate and preserves the total scheduled step size. The trajectory can change. Any cross-version change can reflect both the optimizer and model family.

Six ablations reset the E/I block, visual block, membrane times, thresholds, tie the four groups to shared geometric means, or return every multiplier to one. Local sensitivity uses 20 single-coordinate perturbations and one common center per fold. Similar fits with dissimilar values or zero sensitivity limit mechanistic interpretation. No ablation is eligible for selection. On the research host, 60 hash-verified v2 control batches per arm are reusable. A clean rerun recomputes those controls.

The expansion runs only after D fails development eligibility. Use the [parent instructions](../README.md) and [machine-readable protocol](preregistration.v4.json). The bundled direct GPU runner uses the existing GPU. The host-specific after_v3.py script additionally requires the original audited working directories. The guarded final test and Webots stage remain separate.
