# Reliableformer

Code, parameter files, trained checkpoint and processed results for

> R. Bhattacharyya and A. Kumar, "Reliableformer: A Device-to-System Simulation Framework for
> Reliable Memristor-Crossbar Transformer Accelerators", *Advanced Intelligent Systems*
> (manuscript AISY-26-01629, revised version).

Everything here is simulation. No hardware was fabricated.

## Contents

| Path | What it is |
|---|---|
| `NeuroSIM/` | DNN+NeuroSim V2.1 C++ core, commit `18289cb` of github.com/neurosim/DNN_NeuroSim_V2.1, with our settings in `Param.cpp` (8-bit training configuration) |
| `NeuroSIM_changes_vs_18289cb.diff` | Every change we made to the NeuroSim C++ core and to its Python wrapper (`utee/`, `modules/`, `cifar/`) |
| `models/ViT_CIFAR.py`, `models/quantized_attention.py` | The 6-block, 6-head Vision Transformer with the cascaded (ReCAT) attention crossbars |
| `utee/wage_quantizer.py` | 8-bit quantizers: scale-matched weight grid, per-row stochastic error quantizer (`--error_quant hw_row`) |
| `train_transformer.py`, `launch_stageD.sh` | Quantization-aware training (reference recipe, seed 117) |
| `inference_transformer.py`, `sweep_neurosim.py`, `tier1_accuracy.py` | Tier-1 device sweep on the NeuroSim inference path |
| `neurosim_token_aware.py` | Token-aware NeuroSim layer description and runs (inference mode, per image; write-cost and redundancy runs) |
| `fast_simulator.py`, `inference_fast.py` | NumPy re-implementation of the array-physics simulator (MNA IR-drop, variation, retention, SAF, AD/DA) |
| `mitigated_simulator.py`, `inference_mitigated.py` | Separate mitigated pipeline |
| `rf_engine.py` | GPU engine used for every array-physics and mitigation accuracy in the revised article: exact IR-drop by transfer matrices, chip instances, stochastic retention, mitigations |
| `revision_campaign.py` | All array-physics experiments of the revised article (resumable) |
| `recat_arch_model.py`, `plot_recat.py` | Architecture-level schedule of the cascaded datapath |
| `revision_AISY-26-01629/scripts/` | Validation (`test_engine.py`), tables and figures (`make_outputs.py`, `make_figures.py`), full-test-set re-runs of the replaced 36-image panels (`afm_fullset.py`, `plot_fullset_panels.py`) and of the other subset-evaluated panels (`fullset_remaining.py`, `plot_fullset_remaining.py`, `compose_fullset_figures.py`), Figure 3 with per-image costs (`plot_fig3_perimage.py`), Figure 4 with the token-aware ratios (`plot_fig4_tokenaware.py`), NeuroSim run scripts, release builder |
| `revision_AISY-26-01629/results/` | Processed outputs: `campaign.jsonl`, `fullset_36img_panels.jsonl` (full-test-set re-runs of the five panels of the initial submission that used 36 images), `fullset_remaining.jsonl` (full-test-set re-runs of the panels that used 150 to 500 images), `tier1_accuracy.jsonl`, NeuroSim `result.json` and `stdout.txt` per run, ReCAT schedule |
| `revision_AISY-26-01629/figures/` | TikZ sources of the schematic figures; `fullset_panels/` holds the full-test-set replacement panels, one file per panel, and their values (`fullset_panel_values.csv`); `published/` holds the published multi-panel figures the panels are pasted into |
| `log/transformer_cifar10/error_quant=hw_row/best-190.pth` | Trained checkpoint (seed 117, epoch 190, 85.39 % test accuracy) |
| `sweep_results_CIFAR/results.csv` | Original full-test-set Tier-1 accuracies |

## Environment used for the article

* Ubuntu 24.04.4 LTS under Windows Subsystem for Linux 2 (kernel 6.6.87)
* Python 3.12.3, PyTorch 2.12.0 with CUDA 13.0, torchvision 0.27.0, NumPy 2.4.6, SciPy 1.17.1,
  Matplotlib 3.10.9, threadpoolctl 3.8.0
* g++ 13.3.0 (`-O3 -fopenmp -std=c++0x`, see `NeuroSIM/makefile`)
* AMD Ryzen 7 7445HS (12 threads), 8 GB RAM; NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB
* TeX Live 2023 for the TikZ figures

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make -C NeuroSIM            # builds NeuroSIM/main
```

CIFAR-10 is downloaded by torchvision to `/tmp/public_dataset/pytorch` on first use (170 MB).

## Reproducing representative results

All commands run from the repository root. Times are for the machine above.

| Case | Command | Time | Expected output |
|---|---|---|---|
| Engine validation | `python revision_AISY-26-01629/scripts/test_engine.py` | 3 min | relative error about 1e-15 against the per-token MNA solve; 100 % prediction agreement with the NumPy pipeline on 200 images |
| Baseline (ideal arrays, 8-bit AD/DA) | `python revision_campaign.py --only ref/` | 2 min | `ref/ideal_NB8_w8` 83.15 %, `ref/ideal_NB0_w0` 85.06 % |
| Non-ideality sweep (IR-drop) | `python revision_campaign.py --only ir/` | 15 min | e.g. `ir/base/R8.0` 57.76 %, `ir/mit/R8.0` 78.60 % |
| Retention | `python revision_campaign.py --only ret/` | 25 min | accuracy versus time at 85 and 125 °C, baseline and with time-aware scaling |
| Mitigation case | `python revision_campaign.py --only d2d/` | 70 min | mean and SD over five chip instances, baseline and with R = 3 redundancy |
| Full campaign | `python revision_campaign.py --groups all` | about 10 h | `revision_AISY-26-01629/results/campaign.jsonl` |
| NeuroSim per-image cost | `python neurosim_token_aware.py --out runs/adc5 --adc 5 --cell 2 --onoff 10` | 4 min | about 28.2 uJ, 3.0 ms, 64 mm^2 per image |
| Tier-1 accuracy, variation seeds | `python tier1_accuracy.py` | 2 h | `tier1_accuracy.jsonl` |
| Training (one seed) | `bash launch_stageD.sh` (seed 117); seeds 118 and 119 use the same command with `--seed`, see `revision_AISY-26-01629/train_seeds/run_seeds.sh` | 5.4 h | about 85.2-85.4 % test accuracy |
| Replaced 36-image panels (Figures 5d, 6b, 6c, 11a, 11f) | `python revision_AISY-26-01629/scripts/afm_fullset.py`, then `python revision_AISY-26-01629/scripts/plot_fullset_panels.py` | 40 min | `fullset_36img_panels.jsonl`, e.g. `gain/base/R5.0/B1.5` 69.94 %; panels in `revision_AISY-26-01629/figures/fullset_panels/` |
| Figure 3 with per-image costs | `python neurosim_token_aware.py --out revision_AISY-26-01629/results/neurosim_token_aware/adc5_cell2_onoff20 --adc 5 --cell 2 --onoff 20` for each sweep point, then `python revision_AISY-26-01629/scripts/plot_fig3_perimage.py` | 4 min per point | `Fig3_sweep_combined_perimage.png` and one file per cost panel in `revision_AISY-26-01629/figures/fullset_panels/` |
| Figure 4 with token-aware ratios | `python revision_AISY-26-01629/scripts/plot_fig4_tokenaware.py` (reads `revision_AISY-26-01629/results/recat_token_aware/recat_results.csv`) | seconds | `Fig4_recat_combined_tokenaware.png` and `Fig4{a,b,c,d}_tokenaware.png` in `revision_AISY-26-01629/figures/fullset_panels/`; overall speed-up 1.43x |
| Replaced 150- to 500-image panels (Figures 5f-i, 6a, 10, 11b-e, 12) | `python revision_AISY-26-01629/scripts/fullset_remaining.py`, then `python revision_AISY-26-01629/scripts/plot_fullset_remaining.py` and `python revision_AISY-26-01629/scripts/compose_fullset_figures.py` | 75 min (reuses the campaign points) | `fullset_remaining.jsonl`, e.g. `tradeoff/sa1_0.02/R5` 36.8 % (five chips, as along the whole redundancy curve); individual panels and the composite figures in `revision_AISY-26-01629/figures/fullset_panels/` |
| Tables and figures | `python revision_AISY-26-01629/scripts/make_outputs.py --figs` | 1 min | `revision_AISY-26-01629/manuscript/generated/*.tex`, `revision_AISY-26-01629/manuscript/images/fig_*.pdf` |

Memory: the GPU engine needs about 2 GB of GPU memory and 2 GB of RAM; a NeuroSim run needs
about 40 MB; training needs about 3 GB of GPU memory.

Results are appended to `revision_AISY-26-01629/results/campaign.jsonl`; a run skips the labels
already present, so delete or rename that file to recompute from scratch.

## Random seeds

* Training: 117 (reference checkpoint), 118, 119.
* Array physics: chip seeds 0-4 (five instances) at the mitigation operating points of
  main-text Table 10, and 0-2 (three instances) for all other stochastic points (variation and
  fault sweeps, redundancy trade-off, stochastic retention, factorial, and leave-one-out runs).
  Deterministic points use one instance (seed 0).
* Test images per run: all 10,000, except the sensitivity sweeps (`sens*`, 5,000) and the
  factorial and leave-one-out runs (`fact`, `loo`, `loo2`, 2,000). Static-array variation and fault maps are drawn once per chip
  seed; buffer-array write noise comes from a second generator seeded with
  `seed * 1000003 + 17`.
* NeuroSim: the C++ core seeds its generator with 0.

## Licensing

See `LICENSE.md`. Files derived from DNN+NeuroSim V2.1 remain under CC BY-NC 4.0.
