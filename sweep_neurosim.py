#!/usr/bin/env python
"""
sweep_neurosim.py
=================
Tier-1 device-parameter sweep for the NeuroSim memristor self-attention transformer.

For each parameter value it:
  1. (if a C++ knob) edits NeuroSIM/Param.cpp and recompiles `make -C NeuroSIM`,
  2. runs inference_transformer.py (full CIFAR-10) with the matching Python CLI args,
  3. parses accuracy (inference_results.csv), hardware latency/energy/TOPS
     (last row of NeuroSim_Output.csv) and chip-area breakdown (C++ stdout),
  4. appends one fully-labelled row to sweep_results/results.csv.

Param.cpp is backed up to Param.cpp.bak and restored on exit (even on error).

Knobs swept (kept physically consistent across Python <-> C++):
  on/off ratio  : Param.cpp resistanceOff = ratio*resistanceOn ; --onoffratio
  ADC precision : Param.cpp levelOutput   = 2**bits            ; --ADCprecision
  cell bits     : Param.cpp cellBit + maxNumLevelLTP/LTD=2**c  ; --cellBit
  variation     : (Python only, no recompile)                 ; --vari

Run inside the WSL venv:
  source .venv/bin/activate && python sweep_neurosim.py
"""
import csv
import glob
import os
import re
import shutil
import subprocess
import sys

ROOT      = os.path.dirname(os.path.abspath(__file__))
PARAM     = os.path.join(ROOT, "NeuroSIM", "Param.cpp")
PARAM_BAK = PARAM + ".bak"
NS_OUT    = os.path.join(ROOT, "NeuroSim_Output.csv")
INF_OUT   = os.path.join(ROOT, "inference_results.csv")
# Output routing overridable (SWEEP_RES_DIR) so the same driver serves the MNIST
# and CIFAR-10 result sets; the CIFAR driver points it at sweep_results_CIFAR/.
RES_DIR   = os.environ.get("SWEEP_RES_DIR", os.path.join(ROOT, "sweep_results"))
RESULTS   = os.path.join(RES_DIR, "results.csv")

RON = 100e3   # resistanceOn is fixed at 100 kOhm (paper Table 2)

# Nominal (paper Table 2) operating point — every sweep varies ONE knob from here.
NOMINAL = dict(onoffratio=10.0, ADCprecision=5, cellBit=2, vari=0.0)

SWEEPS = {
    "onoffratio":   [2.0, 5.0, 10.0, 20.0, 50.0, 100.0],
    "ADCprecision": [2, 3, 4, 5, 6, 7],
    "cellBit":      [1, 2],
    "vari":         [0.0, 0.05, 0.10, 0.15, 0.20, 0.30],
}

RESULT_FIELDS = [
    "sweep_param", "value",
    "onoffratio", "ADCprecision", "cellBit", "vari",
    "accuracy_pct", "avg_loss",
    "L_forward_s", "E_forward_J", "EDP_Js",
    "TOPS", "TOPS_per_W", "Peak_TOPS", "Peak_TOPS_per_W",
    "ChipArea_um2", "Area_ADC_um2", "Area_IC_um2",
    "Area_Accum_um2", "Area_Other_um2", "Area_WG_um2",
]


# ---------------------------------------------------------------- Param.cpp edits
def set_cpp(field, literal):
    """Replace the RHS of `<field> = ...;` (first occurrence) in Param.cpp."""
    with open(PARAM) as f:
        txt = f.read()
    pat = re.compile(r"(\b%s\s*=\s*)[^;]+;" % re.escape(field))
    new, n = pat.subn(r"\g<1>%s;" % literal, txt, count=1)
    if n != 1:
        raise RuntimeError(f"set_cpp: pattern for '{field}' matched {n} times")
    with open(PARAM, "w") as f:
        f.write(new)


def apply_cpp_params(onoffratio, ADCprecision, cellBit, **_):
    """Write all C++-side knobs consistently, starting from the pristine backup."""
    shutil.copy(PARAM_BAK, PARAM)                      # reset to original each time
    set_cpp("resistanceOff", repr(onoffratio * RON))  # Roff = ratio * Ron
    set_cpp("levelOutput",   2 ** int(ADCprecision))  # ADC levels = 2^bits
    set_cpp("cellBit",       int(cellBit))
    set_cpp("maxNumLevelLTP", 2 ** int(cellBit))
    set_cpp("maxNumLevelLTD", 2 ** int(cellBit))


def rebuild():
    r = subprocess.run(["make", "-C", os.path.join(ROOT, "NeuroSIM")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
        raise RuntimeError("NeuroSim build failed")


# ---------------------------------------------------------------- run + parse
def find_checkpoint():
    # CIFAR-10 checkpoints only — the legacy MNIST ones (log/transformer)
    # have a 49→64 patch stem incompatible with the 3-channel CIFAR-10 model.
    cks = glob.glob(os.path.join(
        ROOT, "log/transformer_cifar10/**/subArray=64/**/best-*.pth"), recursive=True)
    if not cks:                                        # fall back to any best / latest
        cks = glob.glob(os.path.join(ROOT, "log/transformer_cifar10/**/best-*.pth"),
                        recursive=True)
    if not cks:
        raise RuntimeError("no CIFAR-10 checkpoint found — run train_transformer.py first")
    return max(cks, key=os.path.getmtime)


def run_inference(ckpt, onoffratio, ADCprecision, cellBit, vari, **_):
    if os.path.exists(NS_OUT):
        os.remove(NS_OUT)                              # fresh file -> last row is ours
    cmd = [sys.executable, "inference_transformer.py",
           "--model_path", ckpt,
           "--onoffratio", str(onoffratio),
           "--ADCprecision", str(ADCprecision),
           "--cellBit", str(cellBit),
           "--vari", str(vari),
           # Cap accuracy eval per config (hardware metrics come from the C++
           # trace, unaffected); keeps the 20-config sweep tractable.
           "--num_images", os.environ.get("SWEEP_NUM_IMAGES", "1000")]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return r.stdout + "\n" + r.stderr


def parse_accuracy():
    with open(INF_OUT) as f:
        row = list(csv.DictReader(f))[-1]
    return float(row["accuracy (%)"]), float(row["avg_loss"])


def parse_hw():
    # NeuroSim's C++ core appends data rows with ios::app and never writes a header,
    # so we parse the last row by FIXED column index (order is stable across versions).
    #   0 L_forward  4 E_forward  16 TOPS/W  17 TOPS  18 Peak TOPS/W  19 Peak TOPS
    with open(NS_OUT) as f:
        last = [ln for ln in f.read().splitlines() if ln.strip()][-1]
    c = [float(x) for x in last.split(",")]
    return {
        "L_forward_s":     c[0],
        "E_forward_J":     c[4],
        "TOPS":            c[17],
        "TOPS_per_W":      c[16],
        "Peak_TOPS":       c[19],
        "Peak_TOPS_per_W": c[18],
    }


_AREA_PATS = {
    "ChipArea_um2":    r"ChipArea\s*:\s*([\d.eE+-]+)\s*um\^2",
    "Area_ADC_um2":    r"Total ADC[^:]*:\s*([\d.eE+-]+)\s*um\^2",
    "Area_IC_um2":     r"Total IC Area[^:]*:\s*([\d.eE+-]+)\s*um\^2",
    "Area_Accum_um2":  r"Total Accumulation Circuits[^:]*:\s*([\d.eE+-]+)\s*um\^2",
    "Area_Other_um2":  r"Other Peripheries[^:]*:\s*([\d.eE+-]+)\s*um\^2",
    "Area_WG_um2":     r"Weight Gradient Calculation\s*:\s*([\d.eE+-]+)\s*um\^2",
}


def parse_area(stdout):
    out = {}
    for k, p in _AREA_PATS.items():
        m = re.search(p, stdout)
        out[k] = float(m.group(1)) if m else float("nan")
    return out


# ---------------------------------------------------------------- driver
def main():
    os.makedirs(RES_DIR, exist_ok=True)
    if not os.path.exists(PARAM_BAK):
        shutil.copy(PARAM, PARAM_BAK)
    ckpt = find_checkpoint()
    print(f"checkpoint: {ckpt}")

    # Build the full run list: nominal baseline first, then one knob varied at a time.
    runs = [("baseline", "nominal", dict(NOMINAL))]
    for param, values in SWEEPS.items():
        for v in values:
            cfg = dict(NOMINAL); cfg[param] = v
            runs.append((param, v, cfg))

    # Resumability: a completed (sweep_param, value) row already in results.csv is
    # skipped, so an interrupted sweep (e.g. power loss) resumes instead of
    # restarting the 20 C++-rebuild+inference configs from scratch.
    done = set()
    if os.path.exists(RESULTS):
        try:
            with open(RESULTS, newline="") as f:
                for r in csv.DictReader(f):
                    done.add((r["sweep_param"], str(r["value"])))
        except Exception:
            done = set()
    if done:
        print(f"[resume] {len(done)} configs already in results.csv — skipping them", flush=True)

    rows = []
    try:
        if not os.path.exists(RESULTS) or os.path.getsize(RESULTS) == 0:
            with open(RESULTS, "w", newline="") as f:
                csv.DictWriter(f, RESULT_FIELDS).writeheader()

        for i, (param, value, cfg) in enumerate(runs, 1):
            if (param, str(value)) in done:
                print(f"[{i}/{len(runs)}] {param}={value}  (cached, skip)", flush=True)
                continue
            needs_cpp = param in ("baseline", "onoffratio", "ADCprecision", "cellBit")
            tag = f"[{i}/{len(runs)}] {param}={value}"
            print(f"\n=== {tag} :: {cfg} ===", flush=True)
            if needs_cpp:
                apply_cpp_params(**cfg)
                rebuild()
            stdout = run_inference(ckpt, **cfg)
            try:
                acc, loss = parse_accuracy()
                hw = parse_hw()
                area = parse_area(stdout)
            except Exception as e:
                print(f"  PARSE ERROR: {e}\n  --- stdout tail ---\n{stdout[-1500:]}")
                continue
            row = dict(sweep_param=param, value=value,
                       onoffratio=cfg["onoffratio"], ADCprecision=cfg["ADCprecision"],
                       cellBit=cfg["cellBit"], vari=cfg["vari"],
                       accuracy_pct=acc, avg_loss=loss,
                       EDP_Js=hw["L_forward_s"] * hw["E_forward_J"], **hw, **area)
            rows.append(row)
            with open(RESULTS, "a", newline="") as f:
                csv.DictWriter(f, RESULT_FIELDS).writerow(row)
            print(f"  acc={acc:.2f}%  L_fwd={hw['L_forward_s']:.4g}s  "
                  f"E_fwd={hw['E_forward_J']:.4g}J  TOPS/W={hw['TOPS_per_W']:.3f}  "
                  f"Area={area['ChipArea_um2']:.4g}um^2", flush=True)
    finally:
        if os.path.exists(PARAM_BAK):
            shutil.copy(PARAM_BAK, PARAM)              # always restore pristine Param.cpp
            rebuild()                                  # leave a clean binary behind
            print("\nParam.cpp restored from backup and rebuilt.")
    print(f"\nDone: {len(rows)} runs -> {RESULTS}")


if __name__ == "__main__":
    main()
