# Data sources and attribution

## Namiki et al. calcium data

Shigehiro Namiki, Ivo Ros, Carmen Morrow, William Rowell, Gwyneth Card, Wyatt Korff, and Michael Dickinson, data for *A population of descending neurons that regulate the flight motor of Drosophila*. Version 1, Mendeley Data, [doi:10.17632/7g984jm2zc.1](https://data.mendeley.com/datasets/7g984jm2zc/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/namiki_2022/fig4D_dataset.hdf5` is the unmodified Figure 4D file. `condition_means.json` selects the eight documented groups, takes the two published grand means, and interpolates them onto a 20 ms time grid.

## FlyWire FAFB v783

FlyWire Consortium, [Dorkenwald et al. 2024](https://doi.org/10.1038/s41586-024-07558-y), [Schlegel et al. 2024](https://doi.org/10.1038/s41586-024-07686-5), and [Matsliah, Yu et al. 2024](https://doi.org/10.1038/s41586-024-07981-1). The connection counts and the column table come from [FlyWire Codex](https://codex.flywire.ai/api/download?dataset=fafb). The prepared neuron table joins the v783 neurotransmitter, cell type, and hierarchy annotations listed in `data/provenance/flywire_sources.json`. The simulator filters unmapped IDs, coalesces duplicate edge pairs, and applies an inhibitory sign to GABA and GLUT annotations. The source excludes neurons and edges according to the Codex filtered table convention. See [FlyWire's public release terms](https://flywire.ai/guidelines) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Thanks to the Princeton FlyWire team and the Murthy and Seung labs for developing and maintaining FlyWire, supported by BRAIN Initiative grant MH117815. See [FlyWire credits](https://edit.flywire.ai/credits.html) for the underlying EM, synapse, and transmitter references.

## Eye geometry and visual input

Eye ray inputs come from the [Eyemap Archive, snapshot `637b743`](https://github.com/artxz/eyemap-archive/tree/637b743100ed6ffd4c5f078fcec1cb85c1c5e081), dataset `eyemap_783_20240701`, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [Zhao et al. 2025](https://doi.org/10.1038/s41586-025-09276-5) and [Nern et al. 2025](https://doi.org/10.1038/s41586-025-08746-0). The archive CSVs retain their upstream license.

[Lappalainen et al. 2024](https://doi.org/10.1038/s41586-024-07939-3) developed the [FlyVis](https://github.com/TuragaLab/flyvis) model. The four Trial 6 release archives carry the resulting synthetic visual handoff and the graph inputs. The handoff selects motion outputs from pretrained `flow/0000/001`, maps them to FlyWire cell indices, and converts them to graded release with `clip(10 + 20 × FlyVis, 0, 150)` Hz. The original FlyVis weights are available from FlyVis and are verified by `data/provenance/flyvis.json` during regeneration. The frozen labels describe measured DNg02 calcium, while the starfield movies were synthesized for this experiment.
