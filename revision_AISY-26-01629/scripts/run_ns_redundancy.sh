#!/usr/bin/env bash
# NeuroSim cost of R=3 row-replica redundancy (5-bit ADC), token-aware, inference mode.
cd "$(dirname "$0")/../.."; mkdir -p revision_AISY-26-01629/logs
O=revision_AISY-26-01629/results/neurosim_token_aware
env RF_NO_POOL=1 ./.venv/bin/python -u -c "
import neurosim_token_aware as N
N.prepare('$O/layers_R3', rep=3)
r = N.run('$O/adc5_cell2_onoff10_R3', 5, 2, 10.0, '$O/layers_R3')
print(r['chip'])
" > revision_AISY-26-01629/logs/ns_R3.log 2>&1
echo NS_R3_DONE >> revision_AISY-26-01629/logs/ns_R3.log
