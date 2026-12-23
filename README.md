# FlyTrain · DNg02 supervised training

Reproduce the Trial 6 pilot with frozen binocular **FlyVis 1.2.0** motion responses, the **FlyWire FAFB v783** connectome, and a **snnTorch** spiking model. All eight T4/T5 channels feed 11,822 mapped cells on the 139,255 neuron graph. The output is the firing of 13 left and 12 right DNg02 cells. The calcium traces used for supervision are from Namiki et al., Figure 4D.

The optimized pilot parameter is a firing threshold shared by all 25 DNg02 cells. It moved from **−45.000 mV to −45.279 mV**. Both models passed **0/2** locked yaw reversal tests, and the fitted threshold slightly worsened locked calcium error. This release reproduces the completed small pilot with one yaw holdout. [Reference results](reference/locked_summary.json)

## Setup

Use Python 3.10 or 3.11. The pinned requirements reflect the environment used to check this package. Use a CUDA enabled PyTorch build on an NVIDIA GPU machine.

```sh
git clone https://github.com/ANRGUSC/fly-train.git
cd fly-train
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m flybrain.fetch_data
```

The fetch command installs about 611 MB of [release assets](https://github.com/ANRGUSC/fly-train/releases/tag/trial6-pilot-v1) into `.data/` and verifies SHA-256 checksums. Add `--split training`, `--split development`, or `--split locked` to fetch just that split and the common graph. To reuse downloaded archives, pass `--archives /path/to/archives`. Use `--verify` to check the installed data offline. Commands that use data accept `--data /path/to/dataset`.

## Reproduce training and evaluation

```sh
# Refit the pilot threshold from the original −45 mV baseline.
python -m flybrain.train --out runs/retrained

# Compare the retrained model with the baseline and freeze the candidate.
python -m flybrain.evaluate development --parameters runs/retrained/parameters.json --out runs/retrained-eval
python -m flybrain.evaluate locked --parameters runs/retrained/parameters.json --out runs/retrained-eval
```

The training command does one pass through 12 batches of two textures, using the same deterministic shuffle as the pilot. To try one complete batch, add `--max-batches 1`. Run the command again with the same output directory and omit the cap to resume. `--device cuda` puts the sparse snnTorch training on the GPU. Evaluation uses the original CPU simulator and emits JSON summaries, traces, and locked figures. The original training batches took about 59 minutes on the project's Mac. Timing and spike agreement can vary with hardware and PyTorch builds.

To evaluate the saved pilot parameters immediately, run the two evaluation commands with their defaults. `models/trial6-threshold.json` contains the exact fitted scalar and reconstructs the model with the same immutable graph, so a large serialized model is unnecessary.

```sh
python -m flybrain.evaluate development
python -m flybrain.evaluate locked
```

Use a separate `--out` directory for new settings. `--family`, `--epochs`, `--learning-rate`, and `--chunk-frames` expose small experiments. Use the development split to compare settings, and interpret scores from the already published locked split as reproduction. A new generalization claim needs fresh scenes.

## Inputs, labels, and model parameters

| Split | Starfields | Motion movies | Matched static movies | Motion conditions |
|---|---:|---:|---:|---|
| Training | 4 | 24 | 4 | Both rolls, both pitches, progressive, regressive |
| Development | 2 | 12 | 2 | The same six motion conditions |
| Locked test | 2 | 16 | 2 | The six above plus both yaw directions |

- [Frozen protocol](config/pilot.json) records the sample seeds, the holdout, the optimization settings, and the scoring window. Neural seed 7 is shared. The cached visual handoff is deterministic.
- Each `.npz` contains ordered FlyWire tensor indices in `targets` and a float32 `300 × 11822` release rate array per stimulus, in Hz. Frames are 20 ms apart. The first 150 frames are static, followed by 150 motion frames. The static control uses the same texture and initial input throughout.
- [Training targets](data/namiki_2022/condition_means.json) give the published left and right mean ΔF/F traces on the simulation's 20 ms grid. Every synthetic texture of a given motion shares the same two biological target traces. The original HDF5 and [condition mapping](data/provenance/condition_manifest.json) are included. The ambiguous `Llr` group is excluded.
- [Graph provenance](data/provenance/graph.json) and the [FlyVis to FlyWire map](data/provenance/flyvis_to_flywire.csv.gz) pin node ordering, graph weights, the DNg02 readout, and the visual input columns. [Baseline parameters](models/baseline.json), [physiology values](models/physiology.json), and [trained parameters](models/trial6-threshold.json) document the fixed and fitted values. The model implementation is in [trial6_snn.py](flybrain/trial6_snn.py).

Training uses hard spikes and a fast sigmoid surrogate gradient, with gradients truncated to two visual frames. It matches the mean calcium prediction over the two textures using the Huber loss over 0.5–2.5 seconds after motion onset. The locked primary score instead compares the firing rate with matched static activity over the same window. A paired yaw pass requires four correctly oriented responses. Regressive flow requires both sides to increase. The margin criterion requires each effect to reach 0.5 spikes/s/cell in the expected direction. The published imaging population's correspondence to all 25 modeled cells is unresolved. The inherited inhibitory dynamics can also produce unphysiological voltages.

## Generate another visual input

The released input arrays preserve the exact training and evaluation examples. To build another starfield, download the same pretrained FlyVis checkpoint through FlyVis and run the generator. It uses the same eye geometry, starfield rules, column mapping and rate conversion as the original pilot.

```sh
python -m pip install 'flyvis[pretrained]==1.2.0'
export FLYVIS_ROOT_DIR="$PWD/.data/flyvis"
flyvis download-pretrained
python -m flybrain.generate_inputs --texture 640001 --out runs/visual/640001.npz
```

To include a new texture in an experiment, place its file under `visual/<split>/<seed>.npz` in your dataset folder and use a copy of the protocol with updated texture IDs. Provide all conditions required by that split. Keep the new data and outputs separate from the published dataset when comparing protocols.

[Data sources and licenses](DATA_SOURCES.md) · [Historical training history](reference/training.jsonl) · [Historical development results](reference/development_summary.json)

## License

The [BSD 3-Clause License](LICENSE) covers original project code only. For datasets, models, and other third-party material, see [Data sources and attribution](DATA_SOURCES.md).
