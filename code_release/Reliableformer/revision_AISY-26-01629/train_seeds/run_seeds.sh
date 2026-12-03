#!/usr/bin/env bash
# Two additional Stage-D training runs (seeds 118, 119) for the repeated-trial
# statistics requested by Reviewer 1.  Identical recipe to launch_stageD.sh
# (seed 117); NeuroSim is not invoked during training (--neurosim_every 0),
# so the runs are isolated from the analysis CSVs in the main folder.
set -u
R=/home/rupanjan/projects/DNN_NeuroSim_V2.1/Training_pytorch/revision_AISY-26-01629/train_seeds
PY=/home/rupanjan/projects/DNN_NeuroSim_V2.1/Training_pytorch/.venv/bin/python
for s in 118 119; do
  cd $R/seed$s
  nice -n 5 $PY -u train_transformer.py --ablate --wl_weight 8 --wl_grad 8 --wl_activate 8 \
     --wl_error 8 --ADCprecision 8 --init_bits 16 --scale_aware_w --error_quant hw_row \
     --strong_aug 1 --seed $s --epochs 200 --neurosim_every 0 > train_seed$s.log 2>&1
  echo "seed $s exit $?" >> $R/seeds_done.txt
done
