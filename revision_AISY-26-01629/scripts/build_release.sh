#!/usr/bin/env bash
# Assemble the GitHub-ready code release and the Supporting Information archive.
# Output: code_release_v2/Reliableformer/ (staging copy, synced into the GitHub working tree
#         with rsync --delete --exclude .git) and code_release_v2/Reliableformer_code_SI.zip
# The layout mirrors Training_pytorch/ so every script runs unchanged from the
# repository root.
set -eu
TP=/home/rupanjan/projects/DNN_NeuroSim_V2.1/Training_pytorch
REV=$TP/revision_AISY-26-01629_updated
OUT=$REV/code_release_v2/Reliableformer
rm -rf "$OUT"
mkdir -p "$OUT"
cp_clean() { rsync -a --exclude '__pycache__' --exclude '*Zone.Identifier' --exclude '*.o' "$@"; }

# DNN+NeuroSim V2.1 C++ core (CC BY-NC 4.0) with our changes, and the diff against 18289cb
cp_clean --exclude 'main' --exclude '*.bak' --exclude 'NeuroSim_Results_Each_Epoch' $TP/NeuroSIM/ "$OUT/NeuroSIM/"
cp $TP/NeuroSIM/Param.cpp.bak "$OUT/NeuroSIM/Param_training_8bit.cpp.txt" 2>/dev/null || true
( cd /home/rupanjan/projects/DNN_NeuroSim_V2.1 && git diff 18289cb -- Training_pytorch/NeuroSIM Training_pytorch/utee \
    Training_pytorch/modules Training_pytorch/cifar > "$OUT/NeuroSIM_changes_vs_18289cb.diff" )

# Network, quantizers, hooks, data loader
for d in models modules utee cifar; do cp_clean $TP/$d/ "$OUT/$d/"; done

# Training, inference, NeuroSim drivers, array-physics and mitigation engines, plotting
for f in train_transformer.py inference_transformer.py inference_fast.py inference_mitigated.py \
         fast_simulator.py mitigated_simulator.py fast_analysis.py mitigated_analysis.py \
         sweep_neurosim.py plot_sweep.py recat_arch_model.py plot_recat.py plot_style.py \
         generate_cifar_analysis.sh launch_stageD.sh \
         rf_engine.py revision_campaign.py neurosim_token_aware.py tier1_accuracy.py; do
  cp $TP/$f "$OUT/"
done

# Revision scripts, figure sources, processed results
R="$OUT/revision_AISY-26-01629"
mkdir -p "$R/scripts" "$R/figures" "$R/results/neurosim_token_aware" "$R/train_seeds"
cp $REV/scripts/*.py $REV/scripts/*.sh "$R/scripts/"; rm -f "$R/scripts/build_release_v2.sh"; mkdir -p "$R/figures/fullset_panels"; cp $REV/figures/fullset_panels/*.png $REV/figures/fullset_panels/*.csv "$R/figures/fullset_panels/" 2>/dev/null || true
cp $REV/figures/*.tex "$R/figures/"
# published figures that compose_fullset_figures.py and plot_fullset_remaining.py paste the
# full-test-set panels into
mkdir -p "$R/figures/published"
cp $REV/manuscript_updated/images/{fast_combined_fullset_aligned,mit_combined_fullset_aligned,mit_tradeoff,sweep_combined,recat_combined}.png "$R/figures/published/"
cp $REV/train_seeds/run_seeds.sh "$R/train_seeds/"
cp $REV/results/campaign.jsonl $REV/results/fullset_36img_panels.jsonl $REV/results/fullset_remaining.jsonl $REV/results/tier1_accuracy.jsonl "$R/results/" 2>/dev/null || true
for d in $REV/results/neurosim_token_aware/*/; do
  n=$(basename $d); [ -f $d/result.json ] || continue
  mkdir -p "$R/results/neurosim_token_aware/$n"; cp $d/result.json $d/stdout.txt "$R/results/neurosim_token_aware/$n/"
done
cp -r $REV/results/recat_token_aware "$R/results/"
for s in 118 119; do
  [ -f $REV/train_seeds/seed$s/train_seed$s.log ] && cp $REV/train_seeds/seed$s/train_seed$s.log "$R/results/" || true
done
mkdir -p "$OUT/sweep_results_CIFAR" "$OUT/manuscript_figures_CIFAR"
cp $TP/sweep_results_CIFAR/results.csv "$OUT/sweep_results_CIFAR/"
cp $TP/recat_results.csv "$OUT/"   # initial ReCAT ratios, used by plot_fig4_tokenaware.py to check the layout
cp $TP/manuscript_figures_CIFAR/_fast_cache.pkl "$OUT/manuscript_figures_CIFAR/"
cp $TP/stageD_full.log "$R/results/training_seed117_stageD.log"

# Trained checkpoint (seed 117, epoch 190), at the path the scripts search
CK=$(find $TP/log -path "*error_quant=hw_row*" -name "best-190.pth" | head -1)
mkdir -p "$OUT/log/transformer_cifar10/error_quant=hw_row"
cp "$CK" "$OUT/log/transformer_cifar10/error_quant=hw_row/best-190.pth"

cp $REV/manuscript_updated/README_release.md "$OUT/README.md"
cat > "$OUT/requirements.txt" <<'EOF2'
torch==2.12.0
torchvision==0.27.0
numpy==2.4.6
scipy==1.17.1
matplotlib==3.10.9
threadpoolctl==3.8.0
pillow==12.2.0
EOF2
cat > "$OUT/LICENSE.md" <<'EOF2'
# Licensing

* `NeuroSIM/` and the Python files derived from DNN+NeuroSim V2.1 (`utee/`, `modules/`,
  `train_transformer.py`, `inference_transformer.py`, `sweep_neurosim.py`) come from
  DNN+NeuroSim V2.1 (https://github.com/neurosim/DNN_NeuroSim_V2.1, Prof. Shimeng Yu's group,
  Georgia Institute of Technology) and remain under the Creative Commons
  Attribution-NonCommercial 4.0 International Public License required by that project.
* All other files were written by the authors of this work. No license is granted for
  these author-owned files. All rights are reserved by their authors.
EOF2

# Make the shell drivers location-independent (they cd to the repository root)
ROOTCD='cd "$(dirname "$0")"'
sed -i "s#^cd /home/[^ ]*/Training_pytorch\$#$ROOTCD#" "$OUT/launch_stageD.sh" "$OUT/generate_cifar_analysis.sh"
sed -i "s#^cd /home/[^ ]*/Training_pytorch\$#cd \"\$(dirname \"\$0\")/../..\"; mkdir -p revision_AISY-26-01629/logs#" \
    "$R/scripts/run_neurosim_sweep.sh" "$R/scripts/run_ns_redundancy.sh"
sed -i -e 's#^R=/home/[^ ]*/train_seeds$#R="$(cd "$(dirname "$0")" \&\& pwd)"   \# each seedNNN/ is a copy of the repository root#' \
       -e 's#^PY=/home/[^ ]*/python$#PY="${PY:-python}"#' "$R/train_seeds/run_seeds.sh"
if grep -rl "/home/" --include=*.py --include=*.sh "$OUT" | grep -v build_release; then
  echo "absolute paths remain"; exit 1; fi

cd "$OUT/.."
rm -f Reliableformer_code_SI.zip
zip -qr Reliableformer_code_SI.zip Reliableformer
du -sh Reliableformer Reliableformer_code_SI.zip
