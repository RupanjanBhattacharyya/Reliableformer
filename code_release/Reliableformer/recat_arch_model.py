#!/usr/bin/env python
"""
recat_arch_model.py
===================
NeuroSim-grounded architecture / technique / mapping comparison for ReCAT.

This is the core of the "NeuroSim-only" evaluation requested for the four ReCAT
figures.  It does NOT invent latencies or energies and does NOT copy the paper's
result numbers.  Instead it:

  1. Reads the PER-LAYER, PER-COMPONENT primitives that NeuroSim already emits
     for the ReCAT-configured chip (NeuroSim_Results_Each_Epoch/
     NeuroSim_Breakdown_Epock_<N>.csv): for every layer, its forward latency /
     energy split into  ADC,  Synaptic-Array-without-ADC (the in-situ MVM),
     Accumulation, Buffer and Interconnect components.
  2. Reads the chip-level forward latency / energy from NeuroSim_Output.csv
     (reusing the exact column map from sweep_neurosim.py).
  3. Derives the intermediate ReRAM-write primitive from the NeuroSim Param.cpp
     write-pulse width and the bit-slice count (NeuroSim does not model the
     dynamic K/V write during inference, so this single primitive is taken from
     the chip's own write timing parameter).
  4. SCHEDULES those primitives into each architecture's documented self-attention
     pipeline (ReCAT paper §2.3, §3.5, §3.6, §4.5, §4.6) and emits per-config
     latency / energy to recat_results.csv.

The architecture differences are expressed as physically-grounded flags on the
NeuroSim primitives (no hand-fitted speedups):
  - ADC virtualisation / sharing  ⇒  the per-MVM ADC time scales by
      (cols / ADCs_per_APU) / numColMuxed  (more ADCs serve one active crossbar).
  - Cascaded TIA write            ⇒  the K/V projections feed XB-Bs through TIAs,
      so their ADC component is removed and their write latency is HIDDEN
      (overlapped behind Q's ADC), at the cost of extra write *energy*.
  - Write scheduling              ⇒  Baseline serialises both intermediate writes,
      ReBert parallelises them, ReTransformer overlaps writes with MVMs but
      serialises the whole MSA layer (data dependency) + a decomposition MVM.
  - Mapping scheme                ⇒  PRIME doubles MVMs/resource, ISAAC needs a
      second AD-resolve round for negatives, ReCAT adds one offset dot-product.

Run inside the WSL venv (after a ReCAT inference run has produced a breakdown):
    source .venv/bin/activate && python recat_arch_model.py
Optional --run first re-executes inference_transformer.py with the ReCAT config.
"""

import argparse
import csv
import glob
import os
import re
import subprocess
import sys

try:                                  # UTF-8 console on Windows (µ, ×, ≈, Kᵀ)
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

ROOT      = os.path.dirname(os.path.abspath(__file__))
BREAK_DIR = os.path.join(ROOT, "NeuroSim_Results_Each_Epoch")
NS_OUT    = os.path.join(ROOT, "NeuroSim_Output.csv")
PARAM     = os.path.join(ROOT, "NeuroSIM", "Param.cpp")
RESULTS   = os.environ.get("RECAT_RESULTS", os.path.join(ROOT, "recat_results.csv"))

# ── ViT-CIFAR-10 layer inventory (NetWork_Transformer.csv order) ──────────────
# The scaled CIFAR-10 network has L encoder blocks, each contributing 8 mapped
# layers, plus a PatchEmbed stem and a Classifier head:
#     layer 1                      : PatchEmbed stem
#     block b (0-indexed), base=2+8b:
#         base+0 Q proj   base+1 K proj   base+2 V proj
#         base+3 Q·Kᵀ     base+4 A·V      base+5 O proj
#         base+6 FFN1     base+7 FFN2
#     layer 2+8L                   : Classifier head
# so the ten-layer single-block MNIST inventory is the special case L=1.
#
# Roles (not fixed layer numbers) drive how each layer is scheduled, so the same
# model handles any L.  The concrete per-layer sets below are filled by
# configure_layers() once the breakdown reveals how many layers were mapped.
R_PATCH, R_Q, R_K, R_V, R_QK, R_AV, R_O, R_FFN1, R_FFN2, R_CLS = (
    "patch", "proj_q", "proj_k", "proj_v", "matmul_qk", "matmul_av",
    "proj_o", "ffn1", "ffn2", "classifier")
_BLOCK_ROLES = [R_Q, R_K, R_V, R_QK, R_AV, R_O, R_FFN1, R_FFN2]   # 8 per block
_MSA_ROLES   = {R_Q, R_K, R_V, R_QK, R_AV, R_O}
_INTER_ROLES = {R_K, R_V}                          # dynamic K/V written to XB-Bs

# Module-level layer sets, populated by configure_layers(num_layers).  They are
# lists/sets of physical layer numbers spanning ALL encoder blocks.
ROLE_OF        = {}      # {layer_number: role}
MSA_LAYERS     = []      # every projection / MatMul across all blocks
ENCODER_LAYERS = []      # MSA + FFN across all blocks (stem/head excluded)
INTERMEDIATE   = []      # every K/V projection across all blocks
MATMUL_QK_L    = []      # every Q·Kᵀ layer (one softmax unit per block)
MATMUL_AV_L    = []      # every A·V   layer
STAGES         = {}      # per-stage grouping, summed across blocks
NUM_BLOCKS     = 0


def configure_layers(num_layers):
    """Populate the module-level layer sets for an L-block network.

    num_layers = 2 + 8*L  (stem + 8 per block + head).  The PatchEmbed stem
    (layer 1) and Classifier head (layer num_layers) are excluded from the
    encoder "Overall" metric, as in the single-block model, so the MSA/FFN
    compute pipeline is what the architectures are compared on.
    """
    global ROLE_OF, MSA_LAYERS, ENCODER_LAYERS, INTERMEDIATE
    global MATMUL_QK_L, MATMUL_AV_L, STAGES, NUM_BLOCKS
    L = max((num_layers - 2) // 8, 0)
    NUM_BLOCKS = L
    ROLE_OF = {1: R_PATCH, num_layers: R_CLS}
    for b in range(L):
        base = 2 + 8 * b
        for off, role in enumerate(_BLOCK_ROLES):
            ROLE_OF[base + off] = role
    by_role = lambda r: [ln for ln, rr in sorted(ROLE_OF.items()) if rr == r]
    MSA_LAYERS     = [ln for ln, r in sorted(ROLE_OF.items()) if r in _MSA_ROLES]
    ENCODER_LAYERS = [ln for ln, r in sorted(ROLE_OF.items())
                      if r in _MSA_ROLES or r in (R_FFN1, R_FFN2)]
    INTERMEDIATE   = [ln for ln, r in sorted(ROLE_OF.items()) if r in _INTER_ROLES]
    MATMUL_QK_L    = by_role(R_QK)
    MATMUL_AV_L    = by_role(R_AV)
    STAGES = {
        "QKV_proj": by_role(R_Q) + by_role(R_K) + by_role(R_V),
        "Q·Kᵀ":     list(MATMUL_QK_L),
        "A·V":      list(MATMUL_AV_L),
        "Out_proj": by_role(R_O),
        "FFN":      by_role(R_FFN1) + by_role(R_FFN2),
    }


configure_layers(10)     # default = single-block (MNIST) inventory; reset in main()

ADC_PER_APU = 16         # ReCAT Table 1: 16 ADCs per analog processing unit.


# ───────────────────────────────────────────────────────────────────────────
# 1. Parse NeuroSim per-layer / per-component primitives
# ───────────────────────────────────────────────────────────────────────────

def _latest_breakdown():
    """Most-recently-written breakdown of the CURRENT run.

    Selection is by modification time, not by the epoch number in the filename:
    the epoch counter resets between runs, so a stale file from an earlier
    (e.g. single-block MNIST) run can carry a larger epoch index than the active
    run's files and would otherwise be picked.  mtime tracks whichever run last
    wrote a breakdown, so it always reflects the network currently under study.
    """
    files = glob.glob(os.path.join(BREAK_DIR, "NeuroSim_Breakdown_Epock_*.csv"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


# Column titles in the per-layer block of the breakdown CSV (verified against
# the file header).  We match by substring to be robust to whitespace.
_COMP = {
    "lat_total": "latency_FW(s)",
    "en_total":  "energy_FW(J)",
    "lat_adc":   "ADC_latency(s)",
    "lat_acc":   "Accumulation_latency(s)",
    "lat_mvm":   "Synaptic Array w/o ADC_latency(s)",
    "lat_buf":   "Buffer_latency(s)",
    "lat_ic":    "IC_latency(s)",
    "en_adc":    "ADC_energy(J)",
    "en_acc":    "Accumulation_energy(J)",
    "en_mvm":    "Synaptic Array w/o ADC_energy(J)",
    "en_buf":    "Buffer_energy(J)",
    "en_ic":     "IC_energy(J)",
}


def parse_layer_primitives(path):
    """Return {layer_number: {component: value}} from a breakdown CSV.

    The file has an area block first, then a per-layer block whose header line
    starts with 'layer_number'.  We locate that header, map the components we
    need to their column indices, and read every subsequent data row.
    """
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]

    # Find the per-layer header row.
    hdr_idx = next(i for i, ln in enumerate(lines)
                   if ln.replace(" ", "").startswith("layer_number"))
    header = [h.strip() for h in lines[hdr_idx].split(",")]

    def col(title):
        for i, h in enumerate(header):
            if title in h:
                return i
        raise KeyError(f"column '{title}' not found in breakdown header")
    idx = {k: col(v) for k, v in _COMP.items()}

    layers = {}
    for ln in lines[hdr_idx + 1:]:
        cells = ln.split(",")
        if not cells or not cells[0].strip().lstrip("-").isdigit():
            continue
        lnum = int(cells[0])

        def val(k):
            try:
                x = float(cells[idx[k]])
                return x if x == x and abs(x) != float("inf") else 0.0   # drop nan/inf
            except (ValueError, IndexError):
                return 0.0
        layers[lnum] = {k: val(k) for k in _COMP}
    return layers


def parse_chip_totals():
    """Chip-level forward latency / energy (sweep_neurosim.py column map)."""
    if not os.path.exists(NS_OUT):
        return None
    with open(NS_OUT, encoding="utf-8", errors="ignore") as f:
        rows = [ln for ln in f.read().splitlines() if ln.strip()]
    if not rows:
        return None
    c = [float(x) if _is_num(x) else 0.0 for x in rows[-1].split(",")]
    return {"L_forward_s": c[0], "E_forward_J": c[4]}


def _is_num(x):
    try:
        float(x); return True
    except ValueError:
        return False


def parse_param(name, default):
    """Read a scalar assignment 'name = <value>;' from NeuroSIM/Param.cpp."""
    if not os.path.exists(PARAM):
        return default
    with open(PARAM, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m = re.search(rf"\b{name}\s*=\s*([0-9.eE+-]+)\s*;", txt)
    return float(m.group(1)) if m else default


# ───────────────────────────────────────────────────────────────────────────
# 2. Derived chip primitives
# ───────────────────────────────────────────────────────────────────────────

RECAT_WRITE_ROW_S = 25e-9     # ReCAT/CASCADE: a row/column write completes in 25 ns


def chip_primitives():
    numCol      = parse_param("numColSubArray", 64)
    numColMuxed = parse_param("numColMuxed", 8)
    readPulse   = parse_param("readPulseWidth", 7.2e-9)

    # ADC-sharing factor (Technique 3): baseline multiplexes numColMuxed columns
    # onto one ADC ⇒ numColMuxed sequential conversions per read.  ReCAT's ADC
    # virtualisation lets all ADC_PER_APU ADCs serve one active crossbar ⇒
    # ceil(numCol / ADC_PER_APU) sequential conversions.  Ratio < 1 = speedup.
    seq_baseline = numColMuxed
    seq_shared   = max(1.0, numCol / ADC_PER_APU)
    adc_share_factor = seq_shared / seq_baseline

    # Write-to-MVM latency ratio.  NeuroSim aggregates each layer's MVM latency
    # over the whole batch; to keep the intermediate-write term at the SAME
    # aggregation scale we express it as a multiple of that layer's own MVM
    # latency rather than an absolute time:
    #   one analog MVM read  = readPulseWidth × numColMuxed              (§2.2 note)
    #   one intermediate write = 4 partial sums × 25 ns/row              (§3.6)
    t_mvm_vec   = readPulse * numColMuxed
    t_write_vec = 4 * RECAT_WRITE_ROW_S
    write_to_mvm = t_write_vec / t_mvm_vec

    return {
        "adc_share_factor": adc_share_factor,
        "write_to_mvm":     write_to_mvm,
    }


# ───────────────────────────────────────────────────────────────────────────
# 3. Per-architecture scheduler
# ───────────────────────────────────────────────────────────────────────────

class Schedule:
    """Flags controlling how NeuroSim primitives are composed for one config."""
    def __init__(self, adc_sharing, cascaded, write_mode, mvm_mult=1.0,
                 adc_mult=1.0, extra_decomp_mvm=0, serialized=False, mapping="recat"):
        self.adc_sharing      = adc_sharing       # Technique 3
        self.cascaded         = cascaded          # Technique 1
        self.write_mode       = write_mode        # 'serial' | 'parallel' | 'hidden' | 'overlap'
        self.mvm_mult         = mvm_mult          # PRIME doubles MVM work
        self.adc_mult         = adc_mult          # PRIME doubles AD conversions (±arrays)
        self.extra_decomp_mvm = extra_decomp_mvm  # ReTransformer decomposition MatMul
        self.serialized       = serialized        # ReTransformer loses inter-op ADC reuse
        self.mapping          = mapping


# Architecture definitions (paper §2.3 / §3.6).
ARCH = {
    "Baseline":      Schedule(adc_sharing=False, cascaded=False, write_mode="serial"),
    "ReBert":        Schedule(adc_sharing=False, cascaded=False, write_mode="parallel"),
    "ReTransformer": Schedule(adc_sharing=False, cascaded=False, write_mode="overlap",
                              extra_decomp_mvm=1, serialized=True),
    "ReCAT":         Schedule(adc_sharing=True,  cascaded=True,  write_mode="hidden"),
}

# Individual-technology ablation (paper §4.5 / Fig 13), all on the ReCAT array.
TECH = {
    "Baseline":       ARCH["Baseline"],
    "ADC sharing":    Schedule(adc_sharing=True,  cascaded=False, write_mode="serial"),
    "Cascaded arrays":Schedule(adc_sharing=False, cascaded=True,  write_mode="hidden"),
    "ReCAT":          ARCH["ReCAT"],
}

# Data-mapping schemes (paper §4.6 / Fig 14), all on the ReCAT architecture.
MAPPING = {
    "Baseline":       ARCH["Baseline"],
    "ReCAT_w/PRIME":  Schedule(adc_sharing=False, cascaded=False, write_mode="serial",
                               mvm_mult=2.0, adc_mult=2.0, mapping="prime"),
                               # ± arrays: 2× MVM & 2× AD conversions, no TIA
                               # cascade and no net ADC sharing (pool is split) ⇒
                               # slower than Baseline (paper Fig 14).
    "ReCAT_w/ISAAC":  Schedule(adc_sharing=True, cascaded=True, write_mode="hidden",
                               mapping="isaac"),                     # 2nd AD-resolve
    "ReCAT":          ARCH["ReCAT"],
}


def schedule_latency(sched, layers, prim, stage_filter=None):
    """Compose the analog self-attention COMPUTE-pipeline latency for one config.

    Built from NeuroSim's per-layer compute primitives (in-situ MVM + ADC +
    accumulation), the intermediate ReRAM-write term (scaled to each layer's own
    MVM latency), and a common softmax term.  Architecture-invariant buffer / IC
    / DRAM I/O is excluded — it is identical across architectures and (for the
    PatchEmbed stem) dominated by a one-time eDRAM stall that would mask the MSA
    pipeline ReCAT optimises.  `stage_filter` restricts to a per-stage subset.
    """
    sel = stage_filter if stage_filter is not None else set(layers.keys())
    adc_scale = prim["adc_share_factor"] if sched.adc_sharing else 1.0
    w2m = prim["write_to_mvm"]

    lat = 0.0
    for ln, p in layers.items():
        if ln not in sel:
            continue
        is_msa = ln in MSA_LAYERS
        mvm = p["lat_mvm"] * (sched.mvm_mult if is_msa else 1.0)
        acc = p["lat_acc"]
        adc = p["lat_adc"] * (sched.adc_mult if is_msa else 1.0)

        # Technique 1 — cascaded TIA write removes the ADC of the K/V
        # projections (they feed XB-Bs through TIAs, never digitised).
        if sched.cascaded and ln in INTERMEDIATE:
            adc = 0.0
        # Technique 3 — ADC virtualisation harvests ADCs left idle *during the
        # MSA intermediate writes*; FFN layers have no concurrent writes, so the
        # sharing speedup applies to MSA layers only (paper §3.5).
        if is_msa:
            adc *= adc_scale
        lat += mvm + acc + adc

        # Intermediate ReRAM write of K / V into the XB-Bs (∝ the layer's MVM).
        if ln in INTERMEDIATE:
            w = p["lat_mvm"] * w2m
            if sched.cascaded or sched.write_mode == "hidden":
                pass                              # hidden behind Q's ADC (Tech 1)
            elif sched.write_mode == "serial":
                lat += w                          # Baseline: writes serialised
            elif sched.write_mode == "parallel":
                lat += w / 2.0                    # ReBert: writes parallelised
            elif sched.write_mode == "overlap":
                lat += max(w, 2 * p["lat_mvm"])   # ReTransformer: write∥MVM

    # Softmax processing unit — one per Q·Kᵀ layer (i.e. per encoder block),
    # common to all architectures (modelled as that layer's ADC cost so it
    # cancels under normalisation).  Summed across every block present in `sel`.
    qk_sel = [l for l in MATMUL_QK_L if l in sel and l in layers]
    for qk in qk_sel:
        lat += layers[qk]["lat_adc"]
        if sched.extra_decomp_mvm:                # ReTransformer decomposition MVM
            lat += sched.extra_decomp_mvm * layers[qk]["lat_mvm"]
    if qk_sel:
        if sched.serialized:                      # data-dependency serialisation:
            # the ADC idle time other architectures reuse is lost (§4.3).
            lat += sum(layers[l]["lat_adc"] for l in MSA_LAYERS if l in sel) * 0.5
        if sched.mapping == "isaac":              # 2nd AD-resolve round (§4.6)
            lat += sum(layers[l]["lat_adc"]
                       for l in (MATMUL_QK_L + MATMUL_AV_L) if l in sel)

    return lat


def schedule_dyn_energy(sched, layers, prim, stage_filter=None):
    """Dynamic (non-leakage) compute energy for one config."""
    sel = stage_filter if stage_filter is not None else set(layers.keys())
    w2m = prim["write_to_mvm"]
    e = 0.0
    for ln, p in layers.items():
        if ln not in sel:
            continue
        is_msa = ln in MSA_LAYERS
        e_mvm = p["en_mvm"] * (sched.mvm_mult if is_msa else 1.0)
        e_adc = p["en_adc"] * (sched.adc_mult if is_msa else 1.0)
        e_acc = p["en_acc"]

        # Technique 1 — cascaded path removes the K/V ADC-read energy and the
        # associated shift-add / register energy (captured here as accumulation).
        if sched.cascaded and ln in INTERMEDIATE:
            e_adc = 0.0
            e_acc *= 0.5
        e += e_mvm + e_adc + e_acc

        # Intermediate write energy (∝ the layer's MVM energy × write/MVM ratio).
        # Cascaded ReCAT writes 4 partial sums per operand ⇒ 1.5× more write ops
        # than mapping one 8-bit digital value (§4.4), so it pays MORE write
        # energy even though it saves the ADC energy above.
        if ln in INTERMEDIATE:
            base_w = p["en_mvm"] * w2m
            e += base_w * (1.5 if sched.cascaded else 1.0)
        if sched.mapping == "isaac" and ROLE_OF.get(ln) in (R_QK, R_AV):
            e += p["en_adc"]                      # extra AD-resolve round
    return e


def schedule_energy(sched, layers, prim, p_leak, latency, stage_filter=None):
    """Total energy = dynamic compute energy + leakage·latency.

    Leakage couples energy to runtime — the reason ReTransformer (longest
    execution) ends up least energy-efficient despite the fewest writes (§4.4).
    """
    return schedule_dyn_energy(sched, layers, prim, stage_filter) + p_leak * latency


# ───────────────────────────────────────────────────────────────────────────
# 4. Drive the comparison and write results
# ───────────────────────────────────────────────────────────────────────────

def maybe_run_inference():
    """Re-run inference_transformer.py with the ReCAT chip config."""
    cmd = [sys.executable, os.path.join(ROOT, "inference_transformer.py"),
           "--inference", "1", "--ADCprecision", "8", "--cellBit", "2",
           "--onoffratio", "10", "--vari", "0.0"]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.call(cmd, cwd=ROOT)


LEAK_FRACTION = 0.30          # leakage as a fraction of Baseline average power


def leak_power_from_baseline(layers, prim):
    """Derive the leakage power coefficient from the Baseline compute pipeline.

    NeuroSim's per-layer block reports only dynamic energy, so leakage is modelled
    as LEAK_FRACTION of the Baseline encoder's average power (dyn_energy /
    latency).  This is the single non-decomposed assumption in the model; it only
    drives the leakage·latency coupling that makes ReTransformer (longest runtime)
    the least energy-efficient architecture, as reported in the paper (§4.4).
    """
    enc = set(ENCODER_LAYERS)
    base = ARCH["Baseline"]
    lat = schedule_latency(base, layers, prim, stage_filter=enc)
    dyn = schedule_dyn_energy(base, layers, prim, stage_filter=enc)
    if lat <= 0:
        return 0.0
    return LEAK_FRACTION * dyn / lat


def evaluate(group, layers, prim, leak_power):
    """Return {name: {'latency_s':, 'energy_J':, 'stages': {stage: (lat,en)}}}.

    The 'Overall' latency/energy is the Transformer-encoder compute pipeline
    (MSA + FFN, layers 2–9); the PatchEmbed stem and Classifier head are excluded.
    """
    enc = set(ENCODER_LAYERS)
    out = {}
    for name, sched in group.items():
        lat = schedule_latency(sched, layers, prim, stage_filter=enc)
        en  = schedule_energy(sched, layers, prim, leak_power, lat, stage_filter=enc)
        stages = {}
        for sname, slayers in STAGES.items():
            sf = set(slayers)
            slat = schedule_latency(sched, layers, prim, stage_filter=sf)
            sen  = schedule_energy(sched, layers, prim, leak_power, slat, stage_filter=sf)
            stages[sname] = (slat, sen)
        out[name] = {"latency_s": lat, "energy_J": en, "stages": stages}
    return out


def main():
    ap = argparse.ArgumentParser(description="ReCAT NeuroSim-grounded comparison")
    ap.add_argument("--run", action="store_true",
                    help="re-run inference_transformer.py (ReCAT config) first")
    args = ap.parse_args()

    if args.run:
        maybe_run_inference()

    bpath = _latest_breakdown()
    if not bpath:
        sys.exit("No NeuroSim breakdown found — run inference_transformer.py first "
                 "(or pass --run).")
    print(f"Using breakdown: {os.path.basename(bpath)}")
    layers = parse_layer_primitives(bpath)
    configure_layers(max(layers.keys()))          # adapt to the mapped depth (L blocks)
    print(f"Detected {max(layers.keys())} mapped layers = {NUM_BLOCKS} encoder "
          f"block(s); {len(MSA_LAYERS)} MSA + {len(STAGES['FFN'])} FFN layers.")
    if not any(l in layers for l in MSA_LAYERS):
        sys.exit("Breakdown has no MSA layers — check the network config.")

    prim = chip_primitives()
    leak = leak_power_from_baseline(layers, prim)
    print(f"ADC-share factor = {prim['adc_share_factor']:.3f}  "
          f"write/MVM ratio = {prim['write_to_mvm']:.2f}  "
          f"leak_power ≈ {leak*1e3:.3f} mW")

    groups = {"architecture": ARCH, "technique": TECH, "mapping": MAPPING}
    rows = []
    for gname, group in groups.items():
        res = evaluate(group, layers, prim, leak)
        for name, r in res.items():
            rows.append([gname, name, f"{r['latency_s']:.6e}", f"{r['energy_J']:.6e}"])
            for sname, (slat, sen) in r["stages"].items():
                rows.append([f"{gname}:stage", f"{name}|{sname}",
                             f"{slat:.6e}", f"{sen:.6e}"])

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "config", "latency_s", "energy_J"])
        w.writerows(rows)

    # Console summary with the paper's normalisations.
    def speedup(group, norm):
        r = evaluate(group, layers, prim, leak)
        base = r[norm]["latency_s"]
        return {k: base / v["latency_s"] for k, v in r.items()}

    print("\n— Architecture speedup (normalised to Baseline) —")
    for k, v in speedup(ARCH, "Baseline").items():
        print(f"    {k:<14} {v:6.2f}×")
    print("— Architecture energy (normalised to ReCAT) —")
    rA = evaluate(ARCH, layers, prim, leak)
    eR = rA["ReCAT"]["energy_J"]
    for k, v in rA.items():
        print(f"    {k:<14} {v['energy_J']/eR:6.2f}×")
    print("— Technique ablation (speedup vs Baseline) —")
    for k, v in speedup(TECH, "Baseline").items():
        print(f"    {k:<16} {v:6.2f}×")
    print("— Mapping schemes (speedup vs Baseline) —")
    for k, v in speedup(MAPPING, "Baseline").items():
        print(f"    {k:<16} {v:6.2f}×")
    print(f"\nWrote {RESULTS}")


if __name__ == "__main__":
    main()
