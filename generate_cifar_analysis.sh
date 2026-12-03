#!/usr/bin/env bash
# Full CIFAR-10 (Stage D) performance-analysis regeneration into separate folders
# mirroring the MNIST deliverables.  FULLY RESUMABLE: every stage and every panel
# skips already-completed work, so an interruption (e.g. power loss) resumes
# instead of restarting.  Re-run this same script to resume.
#
#   sweep_results_CIFAR/            device sweep (results.csv, report.md, figures/)
#   sweep_results_mitigated_CIFAR/  mitigated pipeline (report.md, figures/)
#   manuscript_figures_CIFAR/       recat / fast / mit combined + panel figures
#
# RESEARCH-STANDARD resolution: the FAST/mitigated image counts and MINRES/LU
# solver settings match the MNIST methodology (FAST_ReCAT_ViT_Analysis.tex,
# FAST_Update_Report.tex, source paper s11432-024-4240-x): N_FAST=500 / N_MNA=150
# (FAST) and 300/120 (mitigated) via each script's own defaults; full sweep-point
# grids; LU for N<=96 and MINRES (tol 1e-8) for N>96.  This is a long run
# (~12-18 h) but resumable — re-run this script to resume.
set -u
cd /home/rupanjan/projects/DNN_NeuroSim_V2.1/Training_pytorch
PY=./.venv/bin/python
# Full device-sweep accuracy eval (no subset cap); hardware metrics are from the
# C++ per-layer trace regardless.
export SWEEP_NUM_IMAGES=0
export RECAT_RESULTS="$PWD/sweep_results_CIFAR/recat_results.csv"
export RECAT_FIGS="$PWD/manuscript_figures_CIFAR"
export FAST_FIGS="$PWD/manuscript_figures_CIFAR"
mkdir -p sweep_results_CIFAR/figures sweep_results_mitigated_CIFAR/figures manuscript_figures_CIFAR
ts() { date '+%m-%d %H:%M:%S'; }

echo "[$(ts)] === 1/5  ReCAT architecture comparison ==="
if [ ! -s manuscript_figures_CIFAR/recat_combined.png ]; then
  $PY recat_arch_model.py && $PY plot_recat.py
fi
echo "[$(ts)] recat done"

echo "[$(ts)] === 2/5  FAST non-ideality analysis (N_FAST=500 N_MNA=36 (Config B), resumable) ==="
$PY -u fast_analysis.py --resume \
    >> sweep_results_CIFAR/fast_analysis.log 2>&1
echo "[$(ts)] fast_analysis done"

echo "[$(ts)] === 3/5  Mitigated pipeline analysis (N_FAST=300 N_MNA=36 (Config B), resumable) ==="
MIT_FIGS="$PWD/sweep_results_mitigated_CIFAR/figures" \
  $PY -u mitigated_analysis.py --resume \
    >> sweep_results_mitigated_CIFAR/mit_analysis.log 2>&1
cp -f sweep_results_mitigated_CIFAR/figures/mit_combined*.png manuscript_figures_CIFAR/ 2>/dev/null || true
echo "[$(ts)] mitigated done"

echo "[$(ts)] === 4/5  Device-parameter sweep (NeuroSim, resumable per config) ==="
SWEEP_RES_DIR="$PWD/sweep_results_CIFAR" \
  $PY -u sweep_neurosim.py >> sweep_results_CIFAR/sweep_run.log 2>&1
echo "[$(ts)] sweep done"

echo "[$(ts)] === 5/5  Sweep figures + report ==="
SWEEP_RES_DIR="$PWD/sweep_results_CIFAR" $PY -u plot_sweep.py \
    >> sweep_results_CIFAR/plot.log 2>&1
echo "[$(ts)] plot_sweep done"

echo "[$(ts)] === CIFAR-10 ANALYSIS COMPLETE ==="
echo "GENERATE_CIFAR_DONE"
