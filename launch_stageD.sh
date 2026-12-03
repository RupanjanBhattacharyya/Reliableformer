#!/usr/bin/env bash
# Stage D — full 200-epoch run with the ENTIRE datapath 8-bit on the crossbar.
#
# Difference vs Stage C: Stage C reached >80% but only by DISABLING the backward
# error quantiser (--wl_error -1), which weakens the hardware claim.  Stage D
# keeps wl_error=8 and instead fixes QE properly (--error_quant hw_row).
#
# Root cause of the original collapse (measured on 38 real error tensors):
#   the WAGE QE returns x/shift(max|x|) and never restores that scale.  Per-layer
#   |q|/|g| ranged 0.50..512 and COMPOUNDED to 1.03e24 over 38 layers.  The
#   gradient DIRECTION was fine throughout (cos-sim 0.9995) -- the defect was
#   magnitude, not resolution.  That un-restored division has no hardware
#   counterpart; a real ADC read restores the full-scale reference.
#
# --error_quant hw_row models the real analog backward read:
#   (1) error vector drives the array at a per-vector full-scale reference,
#   (2) ADC returns integer codes in [-128,127] with stochastic rounding
#       (LFSR dither at the comparator; unbiased, bias 0.0046 vs 0.062),
#   (3) digital periphery multiplies the code back by the known full-scale.
# Per-ROW scaling is required: per-tensor scaling lets one outlier set the
# full scale and uses only 6 of 256 codes (~2.5 bits); per-row uses 255.
#
# Verified at 10 epochs (seed 117): FP ceiling 49.21 | hw_row 48.98 (backward
# QUANTISED) | wl_error=-1 48.63 | original WAGE QE 37.80.
set -eu
cd /home/rupanjan/projects/DNN_NeuroSim_V2.1/Training_pytorch

# Match only real python interpreters (never this script or a shell wrapper,
# whose command line would otherwise contain this pattern and self-match).
if pgrep -f "bin/python.*train_transformer\.py" >/dev/null; then
  echo "ERROR: a training run is still active — refusing to clobber its CSVs."; exit 1
fi

RECIPE="--ablate --wl_weight 8 --wl_grad 8 --wl_activate 8 --wl_error 8 \
        --ADCprecision 8 --init_bits 16 --scale_aware_w --error_quant hw_row \
        --strong_aug 1 --seed 117"

STAMP=$(date +%Y%m%d_%H%M%S)
ARCH="stageC_final_${STAMP}"
mkdir -p "$ARCH"
for f in PythonWrapper_Output.csv NeuroSim_Output.csv weight_dist.csv delta_dist.csv \
         input_activity.csv stageC_full.log; do
  [ -e "$f" ] && cp -a "$f" "$ARCH/"
done
echo "Stage C results archived -> $ARCH"

echo "=== gate: 1-epoch NeuroSim smoke in Stage D config ==="
./.venv/bin/python -u train_transformer.py \
    $RECIPE --epochs 1 --neurosim_every 1 \
    > stageD_smoke.log 2>&1 || { echo "GATE FAILED: python exited non-zero"; tail -25 stageD_smoke.log; exit 1; }

if grep -qiE "segmentation fault|bus error|core dumped|Traceback" stageD_smoke.log; then
  echo "GATE FAILED: crash in smoke run"; grep -iE "segmentation fault|bus error|core dumped|Traceback" stageD_smoke.log; exit 1
fi
if [ "$(wc -l < NeuroSim_Output.csv)" -lt 2 ]; then
  echo "GATE FAILED: NeuroSim_Output.csv has no data row"; exit 1
fi
echo "gate passed: NeuroSim ran clean, metrics row written"

rm -f PythonWrapper_Output.csv NeuroSim_Output.csv

nohup ./.venv/bin/python -u train_transformer.py \
    $RECIPE --epochs 200 --neurosim_every 10 \
    > stageD_full.log 2>&1 &
echo "Stage D launched, PID $!  (log: stageD_full.log)"
