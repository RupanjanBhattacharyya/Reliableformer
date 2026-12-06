#!/usr/bin/env bash
# Token-aware NeuroSim hardware points (inference mode, per image) for the
# Tier-1 sweep table and the write-cost run.  Three runs in parallel.
cd "$(dirname "$0")/../.."; mkdir -p revision_AISY-26-01629/logs
O=revision_AISY-26-01629/results/neurosim_token_aware
PY="env RF_NO_POOL=1 ./.venv/bin/python -u"
run() { $PY neurosim_token_aware.py --out $O/adc$1_cell$2_onoff$3 --adc $1 --cell $2 --onoff $3 > revision_AISY-26-01629/logs/ns_adc$1_cell$2_onoff$3.log 2>&1; }
(run 2 2 10; run 3 2 10; run 4 2 10; run 6 2 10) &
(run 7 2 10; run 8 2 10; run 5 1 10) &
(run 5 2 2; run 5 2 100; $PY -c "import neurosim_token_aware as N; r=N.run_write('$O/write_adc5', '$O/layers'); print(r['chip'])" > revision_AISY-26-01629/logs/ns_write.log 2>&1) &
wait
echo NS_SWEEP_DONE
