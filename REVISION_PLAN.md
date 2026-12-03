# AISY-26-01629 major revision — working plan

Historical plan and run-state notes. See [REVISION_STATUS.md](REVISION_STATUS.md) for the verified current status.

Decision letter: 26 Nov 2026, Dr. Wei Feng. Revision due 17 Dec 2026.
Source manuscript: `../Manuscript in AIS format/Memristor_Transformer_Preprint_AIS.tex` (built by `build_ais.py`).
All revision outputs live in this folder.

## Findings from the code audit (must be disclosed in the response letter)
1. **NeuroSim token accounting.** `NetWork_Transformer.csv` encodes every layer as a 1x1 IFM, so
   `numInVector = 1` (Chip.cpp:699) and the input trace is the first token only. Per-image latency/energy
   were charged for one token vector per layer (and one query of one head for Q.K^T / A.V) instead of
   64 tokens x 6 heads. Energy per operation (TOPS/W) is unaffected to first order; absolute per-image
   energy/latency and the dynamic-array area are under-counted. Fix: token-aware layer description
   (8x8 IFM, 1x1 kernel -> 64 vectors) and one dynamic layer per head, inference mode.
2. **"Forward energy" was per training epoch.** `trainingEstimation=true`, so NeuroSim multiplies by
   `batchSize x numIteration` = 200 x 300 = 60,000 images and TOPS/W includes AG/WG/WU energy.
3. **FAST randomness.** D2D variation and SAF maps were re-drawn on every crossbar call, i.e. for each
   batch, instead of being frozen per chip instance. Retention drift was also applied to the dynamically
   re-written K^T/V buffers, which hold data for only microseconds.
4. **Idealized mitigations.** SA1 zero-mapping assumes a known fault map with perfect relocation of used
   cells. Retention compensation assumes exact knowledge of t and T. IR calibration uses an all-ones probe.

## Analyses
- A. GPU engine `rf_engine.py`: exact IR-drop through per-tile transfer matrices (linear MNA), static
  variation/SAF frozen per chip seed, fresh write noise per dynamic write, no drift on dynamic buffers,
  full 10k test set, multiple seeds, Wilson CI + seed std.
- B. Validate the engine against `inference_fast.py` (ideal path and an MNA subset).
- C. Re-run every accuracy result: IR-drop, D2D, random gamma, retention, SAF, on/off, AD/DA,
  redundancy trade-off.
- D. Stochastic retention (per-cell Ea dispersion) kept separate from static D2D (R2.2).
- E. Factorial ablation/interaction study (R1).
- F. Sensitivity across literature ranges: Ea, T, beta, Gmin/Gmax, crossbar size (R1).
- G. NeuroSim corrected re-run in inference mode with a full per-component energy breakdown (R1).
- H. Dynamic-array write analysis: writes per input, write energy/latency, endurance, lifetime (R1).
- I. Digital periphery energy estimate for softmax/LN/GELU/residual (R1).
- J. Training seeds 118/119 (5.4 h each), run in an isolated copy (R1).
- K. Literature values for the device parameters and the transformer-accelerator comparison (R1).

## Manuscript items
New title/abstract/ToC; methodology + reproducibility section; parameter table; mapping figure;
operation classification table; circuit macro-model schematics (SI); energy breakdown table; statistics
everywhere; stochastic retention; ablations; sensitivity; contextual comparison (not "realism check");
transformer-accelerator comparison table; expanded limitations; redrawn Fig 1 and Fig 6 (R2.5);
DOIs; acronyms. Response letter + SI + code archive + GitHub-ready repo (push needs the user's OK).

## Run state (26 Nov 2026)
- Campaign: `revision_campaign.py --groups all` -> results/campaign.jsonl (log logs/campaign.log).
- Training seeds 118/119 PAUSED with SIGSTOP (PIDs 288744, 350558-350561, driver run_seeds.sh 288743).
  Resume with `kill -CONT <pids>` once the campaign core is done.
- NeuroSim token-aware sweep: scripts/run_neurosim_sweep.sh -> results/neurosim_token_aware/*/result.json.
- ReCAT schedule re-run on token-aware primitives: results/recat_token_aware/ (ReCAT 1.43x, was 1.47x).
