#!/usr/bin/env python
"""
make_outputs.py
===============
Turns the revision results into the manuscript inputs:
  manuscript/generated/numbers.tex   \\res{key} values used in the text
  manuscript/generated/tab_*.tex     tables
  manuscript/images/fig_*.pdf        figures
Inputs: results/campaign.jsonl (rf_engine), results/tier1_accuracy.jsonl,
results/neurosim_token_aware/*/result.json, train_seeds/*/train_seed*.log.
Missing results are printed as "--" so the manuscript always compiles.
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
ROOT = os.path.dirname(REV)
RES = os.path.join(REV, "results")
MAN = os.path.join(REV, "manuscript")
GEN = os.path.join(MAN, "generated")
IMG = os.path.join(MAN, "images")
os.makedirs(GEN, exist_ok=True)
sys.path.insert(0, ROOT)

NUM = {}          # \res keys


def put(k, v):
    NUM[k] = v


# ───────────────────────────────────────────────────────────── loading
def load_jsonl(p, key="label"):
    d = {}
    if os.path.exists(p):
        for ln in open(p):
            try:
                r = json.loads(ln)
                d[r[key]] = r
            except Exception:
                pass
    return d


C = load_jsonl(os.path.join(RES, "campaign.jsonl"))
T1 = load_jsonl(os.path.join(RES, "tier1_accuracy.jsonl"))
NS = {}
for p in glob.glob(os.path.join(RES, "neurosim_token_aware", "*", "result.json")):
    NS[os.path.basename(os.path.dirname(p))] = json.load(open(p))


def c(label):
    return C.get(label)


def f1(x, nd=1):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def acc_str(r, sd=True, ci=False, nd=1):
    """mean (+- SD over chips) [Wilson CI]."""
    if r is None:
        return "--"
    s = f"{r['mean']:.{nd}f}"
    if sd and len(r["seeds"]) > 1:
        s += f"\\,$\\pm$\\,{r['std']:.{nd}f}"
    if ci:
        s += f" [{r['wilson_lo']:.{nd}f}, {r['wilson_hi']:.{nd}f}]"
    return s


def m(label):
    r = c(label)
    return None if r is None else r["mean"]


# ───────────────────────────────────────────────────────────── training
def training():
    accs = {117: 85.39}
    finals = {117: 85.20}
    for s in (118, 119):
        lg = os.path.join(REV, "train_seeds", f"seed{s}", f"train_seed{s}.log")
        if not os.path.exists(lg):                     # location in the code release
            lg = os.path.join(RES, f"train_seed{s}.log")
        if not os.path.exists(lg):
            continue
        txt = open(lg, errors="ignore").read()
        ep = re.findall(r"Epoch (\d+) Test: .*?\(([\d.]+)%\)", txt)
        if ep and int(ep[-1][0]) >= 199:
            vals = [float(a) for _, a in ep]
            accs[s] = max(vals)
            finals[s] = vals[-1]
    put("acc.sw", "85.39")
    if len(accs) > 1:
        v = np.array(list(finals.values()))
        put("seeds.text", "final-epoch accuracies " + ", ".join(f"{finals[k]:.2f}\\%" for k in sorted(finals))
            + f" for seeds {', '.join(str(k) for k in sorted(finals))}, i.e. "
            + f"{v.mean():.2f}\\,$\\pm$\\,{v.std(ddof=1):.2f}\\%")
        put("train.acc", f"{85.39:.2f}\\% (seed 117, epoch 190), final epoch "
            + f"{v.mean():.2f}\\,$\\pm$\\,{v.std(ddof=1):.2f}\\% over {len(v)} seeds")
    else:
        put("seeds.text", "results pending")
        put("train.acc", "85.39\\% (seed 117, epoch 190), 85.20\\% at epoch 200")


# ───────────────────────────────────────────────────────────── NeuroSim
def ns(tag):
    return NS.get(tag)


DIG = {}


def digital_estimate():
    """Element-wise digital units, 16-bit fixed point, energies of
    Horowitz (ISSCC 2014, 45 nm): add 0.05 pJ, multiply 0.8 pJ (16 bit, between
    the 8-bit 0.2 pJ and 32-bit 3.1 pJ values), small-LUT access 1.0 pJ."""
    n, d, dff, h, L = 64, 192, 384, 6, 6
    e_add, e_mul, e_lut = 0.05e-12, 0.8e-12, 1.0e-12
    ln_el = (2 * L + 2) * n * d                     # 14 LayerNorms
    e_ln = ln_el * (4 * e_add + 3 * e_mul) + (2 * L + 2) * n * 10 * e_mul
    sm_el = L * h * n * n
    e_sm = sm_el * (2 * e_mul + 3 * e_add + e_lut)
    e_ge = L * n * dff * (e_lut + e_mul)
    e_res = (2 * L * n * d + n * d + n * d) * e_add
    tot = e_ln + e_sm + e_ge + e_res
    DIG.update(ln=e_ln, sm=e_sm, gelu=e_ge, res=e_res, tot=tot)
    return tot


def dyn_write_layers():
    """[(network index, layer dict)] of the 12 buffer layers from the write run:
    the dynamic-only run if present, else the full-network run."""
    r = ns("write_dyn1_adc5")
    if r and len(r["layers"]) == 12:
        # weight-update figures are per epoch (numIteration = 300 updates)
        out = []
        for k, l in enumerate(r["layers"]):
            l = dict(l); l["wu_pJ"] = l["wu_pJ"] / 300.0; l["wu_ns"] = l["wu_ns"] / 300.0
            out.append((1 + 8 * (k // 2) + 3 + (k % 2), l))
        return out
    r = ns("write_dyn_adc5")
    if r and len(r["layers"]) == 12:
        return [(1 + 8 * (k // 2) + 3 + (k % 2), l) for k, l in enumerate(r["layers"])]
    r = ns("write_adc5")
    if r:
        return [(i, l) for i, l in enumerate(r["layers"]) if i >= 1 and (i - 1) % 8 in (3, 4) and i < 49]
    return []


def write_cost():
    """Dynamic-buffer rewrite cost from the NeuroSim weight-update run: sum of
    the per-layer write energy of the 12 attention layers (head-0 arrays) times
    6 heads; latency summed over the 12 layers with heads written in parallel."""
    out = dict(cells=6 * 6 * 2 * 2048 * 4)
    dyn = dyn_write_layers()
    if dyn:
        dyn = [l for _, l in dyn]
        e = sum(l.get("wu_pJ", 0) or 0 for l in dyn) * 6 * 1e-12
        t = sum(l.get("wu_ns", 0) or 0 for l in dyn) * 1e-9
        out.update(E=e, L=t, nlayers=len(dyn))
    # ReCAT/CASCADE timing: 64 vectors x 4 slices x 25 ns, K and V, 6 blocks
    out["L_recat"] = 6 * 2 * 64 * 4 * 25e-9
    # analytical cross-check with the NeuroSim cell parameters: V_w = 1 V,
    # 7.2 ns pulses, mean |level change| of 1.25 pulses between random 2-bit
    # states, mean cell conductance (1 + 10) / 2 uS
    out["E_analytic"] = out["cells"] * 1.25 * 1.0 ** 2 * 5.5e-6 * 7.2e-9
    if "E" not in out:
        out["E"] = out["E_analytic"]
        out["L"] = out["L_recat"]
        out["source"] = "analytic"
    else:
        out["source"] = "NeuroSim"
    return out


def neurosim_numbers():
    nom = ns("adc5_cell2_onoff10")
    r8 = ns("adc8_cell2_onoff10")
    dig = digital_estimate()
    wr = write_cost()
    put("wr.cellsM", f"{wr['cells'] / 1e6:.2f}")
    put("wr.life1e10", f"{1e10 / 1000 / 86400:.0f}")
    put("wr.life1e12", f"{1e12 / 1000 / 86400 / 365.25:.0f}")
    put("dig.EnJ", f"{dig * 1e9:.0f}")
    for tag, r in (("ns", nom), ("ns8", r8)):
        if not r:
            continue
        ch = r["chip"]
        E = ch["energy_pJ"] * 1e-12
        put(f"{tag}.E", f"{E * 1e6:.1f}")
        put(f"{tag}.Eleak", f"{ch['leak_pJ'] * 1e-6:.2f}")
        put(f"{tag}.L", f"{ch['latency_ns'] * 1e-6:.2f}")
        put(f"{tag}.A", f"{ch['area_um2'] * 1e-6:.1f}")
        put(f"{tag}.fps", f"{ch['fps']:.0f}")
        put(f"{tag}.topsw", f"{ch['tops_w']:.2f}")
        put(f"{tag}.ptopsw", f"{ch['peak_tops_w']:.2f}")
        for k in ("adc", "accum", "array", "buffer", "ic", "dram"):
            put(f"{tag}.{k}Epct", f"{100 * ch[k + '_pJ'] / ch['energy_pJ']:.0f}")
        for k in ("adc", "accum", "array", "ic", "other"):
            put(f"{tag}.{k}Apct", f"{100 * ch['area_' + k + '_um2'] / ch['area_um2']:.0f}")
        if tag == "ns":
            put("dig.pct", f"{100 * dig / E:.1f}")
            if "E" in wr:
                put("wr.EnJ", f"{wr['E'] * 1e9:.0f}")
                put("wr.EuJ", f"{wr['E'] * 1e6:.1f}")
                put("wr.Lus", f"{wr['L'] * 1e6:.0f}")
                put("wr.Epct", f"{100 * wr['E'] / E:.1f}")
                put("wr.Lpct", f"{100 * wr['L'] / (ch['latency_ns'] * 1e-9):.1f}")
            put("wr.Lrecat", f"{wr['L_recat'] * 1e6:.1f}")
            put("wr.EanalyticnJ", f"{wr['E_analytic'] * 1e9:.0f}")
            put("wr.source", wr["source"])
            acc8 = m("ref/ideal_NB8_w8")
            put("cmp.this", f"{E * 1e6:.1f}\\,$\\mu$J and {ch['latency_ns'] * 1e-6:.2f}~ms per image, "
                f"{ch['area_um2'] * 1e-6:.0f}~mm$^2$ (5-bit ADC); "
                f"{ch['tops_w']:.1f}~TOPS/W; accuracy {85.39:.1f}\\% (software, 8 bit)")
    return nom, r8, wr


def tab_energy(nom, r8, wr):
    if not nom:
        return
    rows = []
    def col(r):
        ch = r["chip"]
        E = ch["energy_pJ"] * 1e-12
        L = ch["latency_ns"] * 1e-9
        d = dict(
            adc=ch["adc_pJ"] * 1e-12, accum=ch["accum_pJ"] * 1e-12, array=ch["array_pJ"] * 1e-12,
            buffer=ch["buffer_pJ"] * 1e-12, ic=ch["ic_pJ"] * 1e-12, dram=ch["dram_pJ"] * 1e-12,
            leak=ch["leak_pJ"] * 1e-12, E=E, L=L)
        d["other"] = E - sum(d[k] for k in ("adc", "accum", "array", "buffer", "ic", "dram"))
        return d
    a, b = col(nom), col(r8) if r8 else None
    W = wr.get("E", float("nan"))
    D = DIG["tot"]
    def line(name, key, note=""):
        va = a[key] if key in a else float("nan")
        vb = b[key] if (b and key in b) else float("nan")
        return (f"{name} & {va * 1e6:.2f} & {100 * va / a['E']:.1f} & "
                f"{'--' if b is None else f'{vb * 1e6:.2f}'} & {'--' if b is None else f'{100 * vb / b[chr(69)]:.1f}'} & {note}\\\\")
    body = [line("ADC (sense amplifiers)", "adc", "NS"),
            line("Accumulation (shift-add)", "accum", "NS"),
            line("Arrays, drivers, MUX", "array", "NS"),
            line("Buffers", "buffer", "NS"),
            line("Interconnect (H-tree, bus)", "ic", "NS"),
            line("Off-chip memory (HBM2)", "dram", "NS"),
            line("Other (activation unit)", "other", "NS")]
    tot = (f"\\textbf{{Forward read energy}} & \\textbf{{{a['E'] * 1e6:.2f}}} & 100 & "
           f"\\textbf{{{(b['E'] * 1e6) if b else float('nan'):.2f}}} & 100 & NS\\\\")
    extra = [f"Leakage over one inference & {a['leak'] * 1e6:.2f} & {100 * a['leak'] / a['E']:.1f} & "
             f"{(b['leak'] * 1e6) if b else float('nan'):.2f} & {(100 * b['leak'] / b['E']) if b else float('nan'):.1f} & NS\\\\",
             f"$K^{{\\mathsf T}}$, $V$ buffer rewrites & {W * 1e6:.2f} & {100 * W / a['E']:.1f} & {W * 1e6:.2f} & "
             f"{(100 * W / b['E']) if b else float('nan'):.1f} & NS write run\\\\",
             f"Softmax, LN, GELU, residual & {D * 1e6:.2f} & {100 * D / a['E']:.1f} & {D * 1e6:.2f} & "
             f"{(100 * D / b['E']) if b else float('nan'):.1f} & Est.\\\\"]
    grand_a = a["E"] + a["leak"] + W + D
    grand_b = (b["E"] + b["leak"] + W + D) if b else float("nan")
    tex = r"""\begin{table}[t]
\centering
\caption{Energy per image at the $5$-bit nominal point and with the deployed $8$-bit
ADC. NS, token-aware DNN$+$NeuroSim (inference mode); Est., estimate with $45$~nm
operation energies~\cite{horowitz2014energy}. The forward read energy includes the
crossbar reads, converters, accumulation, buffers, interconnect, and off-chip traffic
of all $50$ layers; the rows below it are added to obtain the total.}
\label{tab:energy}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lrrrrl@{}}
\toprule
& \multicolumn{2}{c}{5-bit ADC} & \multicolumn{2}{c}{8-bit ADC} & \\
Component & $\mu$J & \% & $\mu$J & \% & Source\\
\midrule
""" + "\n".join(body) + "\n\\addlinespace[2pt]\n" + tot + "\n\\addlinespace[2pt]\n" + "\n".join(extra) + \
        f"\n\\addlinespace[2pt]\n\\textbf{{Total per image}} & \\textbf{{{grand_a * 1e6:.2f}}} & & \\textbf{{{grand_b * 1e6:.2f}}} & & \\\\\n" + \
        f"Latency per image (ms) & {a['L'] * 1e3:.2f} & & {(b['L'] * 1e3) if b else float('nan'):.2f} & & NS\\\\\n" + \
        r"""\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(GEN, "tab_energy.tex"), "w").write(tex)
    put("tot.E5", f"{grand_a * 1e6:.1f}")
    put("tot.E8", f"{grand_b * 1e6:.1f}")


# ───────────────────────────────────────────────────────────── Tier-1
import csv as _csv
SW = {}
_p = os.path.join(ROOT, "sweep_results_CIFAR", "results.csv")
if os.path.exists(_p):
    for r in _csv.DictReader(open(_p)):
        SW[(r["sweep_param"], r["value"])] = float(r["accuracy_pct"])


def t1(label):
    """Deterministic Tier-1 accuracies (full test set) from the original sweep,
    which the re-run reproduces exactly; ADC 8 bit is the trained model."""
    if label == "nominal":
        return SW.get(("baseline", "nominal"))
    if label == "adc8":
        return 85.39
    mm = re.match(r"(adc|cell|onoff)(\d+)", label)
    if not mm:
        return None
    key = {"adc": "ADCprecision", "cell": "cellBit", "onoff": "onoffratio"}[mm.group(1)]
    val = mm.group(2) if key != "onoffratio" else f"{float(mm.group(2))}"
    return SW.get((key, val))


def t1_var(v):
    """Seeds 0-2 of the re-run plus the original seed-117 point."""
    xs = [T1[f"vari{v}_s{s}"]["acc"] for s in range(5) if f"vari{v}_s{s}" in T1]
    o = SW.get(("vari", f"{v}"))
    if o is not None:
        xs.append(o)
    return xs


def tab_tier1():
    rows = []
    def hw(tag):
        r = ns(tag)
        if not r:
            return "-- & -- & -- & --"
        ch = r["chip"]
        return (f"{ch['area_um2'] * 1e-6:.1f} & {ch['energy_pJ'] * 1e-6:.1f} & "
                f"{ch['latency_ns'] * 1e-6:.2f} & {ch['tops_w']:.2f}")
    def acc_det(label, fallback=None):
        a = t1(label)
        if a is None:
            return "--"
        import rf_engine as E
        lo, hi = E.wilson(int(round(a * 100)), 10000)
        return f"{a:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
    for b in (2, 3, 4, 5, 6, 7, 8):
        lab = "nominal" if b == 5 else f"adc{b}"
        bold = b == 5
        rows.append(("ADC precision" if b == 2 else "", f"{b} bit", acc_det(lab), hw(f"adc{b}_cell2_onoff10"), bold))
    rows.append(("Cell precision", "1 bit", acc_det("cell1"), hw("adc5_cell1_onoff10"), False))
    rows.append(("", "2 bit", acc_det("nominal"), hw("adc5_cell2_onoff10"), True))
    for r_ in (2, 10, 100):
        lab = "nominal" if r_ == 10 else f"onoff{r_}"
        rows.append(("On/off ratio" if r_ == 2 else "", f"{r_}", acc_det(lab), hw(f"adc5_cell2_onoff{r_}"), r_ == 10))
    for v in (0.05, 0.1, 0.15, 0.2, 0.3):
        xs = t1_var(v)
        a = f"{np.mean(xs):.1f}\\,$\\pm$\\,{np.std(xs, ddof=1):.1f}" if len(xs) > 1 else (f"{xs[0]:.1f}" if xs else "--")
        rows.append(("Variation $\\sigma$" if v == 0.05 else "", f"{v:.2f}", a, hw("adc5_cell2_onoff10"), False))
    body = []
    for knob, val, acc, h, bold in rows:
        cells = [knob, val, acc] + h.split(" & ")
        if bold:
            cells = [cells[0]] + [f"\\textbf{{{x}}}" for x in cells[1:]]
        body.append(" & ".join(cells) + "\\\\")
    tex = r"""\begin{table*}[t]
\centering
\caption{Tier-1 sweep (nominal point in bold). Accuracy on all $10{,}000$ test images,
with the Wilson $95\%$ confidence interval for deterministic points and the mean
$\pm$ SD over five seeds for variation. Area, energy, and latency are per image from
the token-aware DNN$+$NeuroSim model in inference mode; TOPS/W is the sustained
efficiency including leakage.}
\label{tab:tier1}
\small
\begin{tabular}{llccccc}
\toprule
Knob & Value & Accuracy (\%) & Area (mm$^2$) & Energy ($\mu$J) & Latency (ms) & TOPS/W\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    open(os.path.join(GEN, "tab_tier1.tex"), "w").write(tex)
    for b in (2, 3, 4, 6, 7, 8):
        put(f"t1.adc{b}", f1(t1(f"adc{b}")))
    put("t1.nom", f1(t1("nominal")))
    put("t1.cell1", f1(t1("cell1")))
    for v in (0.05, 0.1, 0.2, 0.3):
        xs = t1_var(v)
        put(f"t1.var{v}", f"{np.mean(xs):.1f}" if xs else "--")


# ───────────────────────────────────────────────────────────── baseline vs mitigated
MIT_ROWS = [
    ("IR-drop", "$R_{\\mathrm{line}}=2\\,\\Omega$", "ir/base/R2.0", "ir/mit/R2.0"),
    ("", "$R_{\\mathrm{line}}=5\\,\\Omega$", "ir/base/R5.0", "ir/mit/R5.0"),
    ("", "$R_{\\mathrm{line}}=8\\,\\Omega$", "ir/base/R8.0", "ir/mit/R8.0"),
    ("On/off under IR-drop", "$2\\times$, $3\\,\\Omega$", "onoff/base/R3.0/r2", "onoff/mit/R3.0/r2"),
    ("", "$100\\times$, $3\\,\\Omega$", "onoff/base/R3.0/r100", "onoff/mit/R3.0/r100"),
    ("D2D variation", "$\\gamma=0.1$", "d2d/base/g0.1", "d2d/mit/g0.1"),
    ("", "$\\gamma=0.2$", "d2d/base/g0.2", "d2d/mit/g0.2"),
    ("", "$\\gamma=0.3$", "d2d/base/g0.3", "d2d/mit/g0.3"),
    ("Random per-cell $\\gamma$", "$\\bar\\gamma=0.15$", "d2drand/base/g0.15", "d2drand/mit/g0.15"),
    ("", "$\\bar\\gamma=0.3$", "d2drand/base/g0.3", "d2drand/mit/g0.3"),
    ("Retention, 85\\,\\textdegree C", "$10^4$\\,s", "ret/base/85C/t1e+04", "ret/mit/85C/t1e+04"),
    ("", "$10^5$\\,s", "ret/base/85C/t1e+05", "ret/mit/85C/t1e+05"),
    ("", "$10^6$\\,s", "ret/base/85C/t1e+06", "ret/mit/85C/t1e+06"),
    ("Stochastic retention", "$\\sigma_{E_a}=0.05$\\,eV, $10^5$\\,s", "stochret/base/s0.05/t1e+05", "stochret/mit/s0.05/t1e+05"),
    ("Stuck-at faults", "SA1 $1\\%$", "saf/base/sa1/0.01", "saf/mit/sa1/0.01"),
    ("", "SA1 $2\\%$", "saf/base/sa1/0.02", "saf/mit/sa1/0.02"),
    ("", "SA0 $4\\%$", "saf/base/sa0/0.04", "saf/mit/sa0/0.04"),
    ("", "measured$^{\\mathrm{a)}}$", "saf/base/measured", "saf/mit/measured"),
]


def tab_mit():
    body = []
    for name, point, b, mi in MIT_ROWS:
        rb, rm = c(b), c(mi)
        gain = "--" if (rb is None or rm is None) else f"{rm['mean'] - rb['mean']:+.1f}"
        body.append(f"{name} & {point} & {acc_str(rb, ci=False)} & {acc_str(rm, ci=False)} & {gain}\\\\")
    ref = c("ref/ideal_NB8_w8")
    tex = r"""\begin{table}[t]
\centering
\caption{Baseline versus mitigated accuracy (\%) on all $10{,}000$ test images. Stochastic
points give the mean $\pm$ SD over five chip instances; the Wilson $95\%$ interval of a
single point is about $\pm0.8$ points. Mitigated: $R=3$, all countermeasures on.
Ideal arrays with 8-bit AD/DA: """ + acc_str(ref) + r"""\%.}
\label{tab:mit}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}llccc@{}}
\toprule
Non-ideality & Point & Baseline & Mitigated & $\Delta$\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}
\item[$^{\mathrm{a)}}$] SA0 $1.75\%$ and SA1 $9.04\%$, the defect rates measured on a ReRAM array~\cite{chen2015rramdefect}.
\end{tablenotes}
\end{table}
"""
    open(os.path.join(GEN, "tab_mit.tex"), "w").write(tex)
    for name, point, b, mi in MIT_ROWS:
        for lab in (b, mi):
            r = c(lab)
            if r:
                put("acc." + lab, f"{r['mean']:.1f}")
                put("sd." + lab, f"{r['std']:.1f}")
                put("ci." + lab, f"[{r['wilson_lo']:.1f}, {r['wilson_hi']:.1f}]")


def all_points_table():
    """Supporting Information: every campaign point."""
    rows = []
    # full-test-set re-runs of the panels that the initial submission evaluated on 36
    # images (scripts/afm_fullset.py); points reused from the campaign and the two
    # reproducibility checks are already listed under their campaign labels
    FS = {k: v for k, v in load_jsonl(os.path.join(RES, "fullset_36img_panels.jsonl")).items()
          if v.get("source") == "run" and not k.startswith("check/")}
    # full-test-set re-runs of the remaining small-sample panels (fullset_remaining.py)
    FR = {k: v for k, v in load_jsonl(os.path.join(RES, "fullset_remaining.jsonl")).items()
          if v.get("source") == "run"}
    ALL = dict(C); ALL.update(FS); ALL.update(FR)
    for lab in sorted(ALL):
        r = ALL[lab]
        ci_seed = (f"[{r['ci_seed_lo']:.2f}, {r['ci_seed_hi']:.2f}]" if "ci_seed_lo" in r else "--")
        rows.append(f"\\texttt{{{lab.replace('_', chr(92) + '_')}}} & {len(r['seeds'])} & {r['n']} & {r['mean']:.2f} & "
                    f"{r['std']:.2f} & [{r['wilson_lo']:.2f}, {r['wilson_hi']:.2f}] & {ci_seed}\\\\")
    tex = (r"""\begin{longtable}{@{}lrrrrll@{}}
\caption{All array-physics results. Seeds: chip instances; $n$: test images per
instance; SD over chips; Wilson: $95\%$ interval over the pooled images; $t$: $95\%$
interval of the chip mean. Labels \texttt{gain/base/R$x$/B$b$}: fixed current gain $B=b$ at
$\Rline=x\,\Omega$; \texttt{onoff/base} and \texttt{onoff/mit/R$x$/r$r$}: on/off ratio $r$
with $\Gmax=100\,\mu$S at $\Rline=x\,\Omega$; \texttt{mitref/clean}: mitigated pipeline
without non-idealities; \texttt{d2drand/base/fixed0.05-0.25}: random variation drawn uniformly
in $[0.05,0.25]$.}\label{tab:S_all}\\
\toprule
Label & Seeds & $n$ & Mean (\%) & SD & Wilson & $t$ interval\\
\midrule
\endfirsthead
\toprule
Label & Seeds & $n$ & Mean (\%) & SD & Wilson & $t$ interval\\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}
""")
    open(os.path.join(GEN, "tabS_all.tex"), "w").write(tex)


# ───────────────────────────────────────────────────────────── factorial
FACT = ("NB", "IR", "D2D", "RET", "SAF")


def factorial():
    out = {}
    for pipe in ("base", "mit"):
        y, X = [], []
        for lab, r in C.items():
            mm = re.match(rf"fact/{pipe}/([01]{{5}})$", lab)
            if mm:
                bits = [int(b) for b in mm.group(1)]
                y.append(r["mean"])
                X.append([2 * b - 1 for b in bits])
        if len(y) < 32:
            continue
        X = np.array(X, float)
        y = np.array(y)
        eff = {}
        for i, f in enumerate(FACT):
            eff[f] = float(np.mean(y[X[:, i] > 0]) - np.mean(y[X[:, i] < 0]))
        for i in range(5):
            for j in range(i + 1, 5):
                xx = X[:, i] * X[:, j]
                eff[f"{FACT[i]}x{FACT[j]}"] = float(np.mean(y[xx > 0]) - np.mean(y[xx < 0]))
        out[pipe] = dict(eff=eff, y=y, X=X)
    names = list(FACT) + [f"{FACT[i]}x{FACT[j]}" for i in range(5) for j in range(i + 1, 5)]
    labels = {"NB": "ADC/DAC $8\\rightarrow5$ bit", "IR": "IR-drop $R_{\\mathrm{line}}=5\\,\\Omega$",
              "D2D": "D2D $\\gamma=0.15$", "RET": "Retention $10^5$\\,s, 85\\,\\textdegree C",
              "SAF": "SAF $1\\%+1\\%$"}
    def lab(n):
        if "x" in n:
            a, b = n.split("x")
            short = {"NB": "ADC"}          # the converter factor, as in the main-effect row
            return f"{short.get(a, a)} $\\times$ {short.get(b, b)}"
        return labels[n]
    body = []
    for n in names:
        eb = out.get("base", {}).get("eff", {}).get(n)
        em = out.get("mit", {}).get("eff", {}).get(n)
        body.append(f"{lab(n)} & {f1(eb)} & {f1(em)}\\\\" + ("\n\\addlinespace[2pt]" if n == "SAF" else ""))
    tex = r"""\begin{table}[t]
\centering
\caption{Effects of the five non-idealities in the $2^5$ factorial experiment
(accuracy points). A main effect is the mean accuracy at the high level minus that at
the low level, averaged over the other factors; a two-factor interaction is half the
difference between the effect of one factor at the high and low levels of the other.
$2{,}000$ test images per run, three chip seeds for stochastic runs.}
\label{tab:fact}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrr@{}}
\toprule
Effect & Baseline & Mitigated\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(GEN, "tab_fact.tex"), "w").write(tex)
    for pipe in out:
        for n, v in out[pipe]["eff"].items():
            put(f"fact.{pipe}.{n}", f"{v:.1f}")
        put(f"fact.{pipe}.allhigh", f"{out[pipe]['y'][np.all(out[pipe]['X'] > 0, axis=1)][0]:.1f}")
        put(f"fact.{pipe}.alllow", f"{out[pipe]['y'][np.all(out[pipe]['X'] < 0, axis=1)][0]:.1f}")
    return out


# ───────────────────────────────────────────────────────────── numbers.tex
def write_numbers():
    lines = ["% generated by scripts/make_outputs.py; do not edit"]
    for k, v in sorted(NUM.items()):
        lines.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}")
    open(os.path.join(GEN, "numbers.tex"), "w").write("\n".join(lines) + "\n")


def extra_numbers(fact):
    # every campaign point as \res{acc.<label>} and \res{sd.<label>}
    for lab, r in C.items():
        put("acc." + lab, f"{r['mean']:.1f}")
        put("sd." + lab, f"{r['std']:.1f}")
        put("ci." + lab, f"[{r['wilson_lo']:.1f}, {r['wilson_hi']:.1f}]")
    # hardware per ADC precision
    for b in (2, 3, 4, 5, 6, 7, 8):
        r = ns(f"adc{b}_cell2_onoff10")
        if r:
            ch = r["chip"]
            put(f"hw.adc{b}.E", f"{ch['energy_pJ'] * 1e-6:.1f}")
            put(f"hw.adc{b}.A", f"{ch['area_um2'] * 1e-6:.0f}")
            put(f"hw.adc{b}.L", f"{ch['latency_ns'] * 1e-6:.2f}")
    r1, r2 = ns("adc5_cell1_onoff10"), ns("adc5_cell2_onoff10")
    if r1 and r2:
        put("hw.cell.Asave", f"{100 * (1 - r2['chip']['area_um2'] / r1['chip']['area_um2']):.0f}")
        put("hw.cell.Esave", f"{100 * (1 - r2['chip']['energy_pJ'] / r1['chip']['energy_pJ']):.0f}")
    # ADC area exponent between 4 and 8 bits
    xs, ys = [], []
    for b in (4, 5, 6, 7, 8):
        r = ns(f"adc{b}_cell2_onoff10")
        if r:
            xs.append(b); ys.append(math.log2(r["chip"]["area_adc_um2"]))
    if len(xs) >= 3:
        put("fit.alpha", f"{np.polyfit(xs, ys, 1)[0]:.2f}")
    # redundancy cost (R = 3 row replicas)
    r3 = ns("adc5_cell2_onoff10_R3")
    if r3 and r2:
        put("r3.Apct", f"{100 * (r3['chip']['area_um2'] / r2['chip']['area_um2'] - 1):.0f}")
        put("r3.Epct", f"{100 * (r3['chip']['energy_pJ'] / r2['chip']['energy_pJ'] - 1):.0f}")
        put("r3.Lpct", f"{100 * (r3['chip']['latency_ns'] / r2['chip']['latency_ns'] - 1):.0f}")
    for R in (1, 5):
        r = c(f"tradeoff/d2d_g0.3/R{R}")
        if r:
            put(f"acc.tr.g{R}", f"{r['mean']:.1f}")
    # ReCAT schedule on token-aware primitives
    rc = os.path.join(RES, "recat_token_aware", "recat_results.csv")
    if os.path.exists(rc):
        rows = {(r["group"], r["config"]): r for r in _csv.DictReader(open(rc))}
        g = lambda grp, cfg, k: float(rows[(grp, cfg)][k])
        Lb, Lr = g("architecture", "Baseline", "latency_s"), g("architecture", "ReCAT", "latency_s")
        Eb, Er = g("architecture", "Baseline", "energy_J"), g("architecture", "ReCAT", "energy_J")
        put("recat.Lbase", f"{Lb * 1e6:.0f}"); put("recat.Lrecat", f"{Lr * 1e6:.0f}")
        put("recat.speedup", f"{Lb / Lr:.2f}"); put("recat.Esave", f"{100 * (1 - Er / Eb):.0f}")
        put("recat.rebert", f"{Lb / g('architecture', 'ReBert', 'latency_s'):.2f}")
        put("recat.retrans", f"{Lb / g('architecture', 'ReTransformer', 'latency_s'):.2f}")
        for k, cfg in (("adcshare", "ADC sharing"), ("cascade", "Cascaded arrays")):
            try:
                put(f"recat.{k}", f"{Lb / g('technique', cfg, 'latency_s'):.2f}")
            except KeyError:
                pass
    # factorial narrative helpers
    pretty = {"NB": "converter precision", "IR": "IR-drop", "D2D": "D2D variation",
              "RET": "retention", "SAF": "stuck-at faults"}
    if fact and "base" in fact:
        inter = {k: v for k, v in fact["base"]["eff"].items() if "x" in k}
        k = max(inter, key=lambda q: abs(inter[q]))
        a, b = k.split("x")
        put("fact.top.base", f"{pretty[a]} $\\times$ {pretty[b]} ({inter[k]:+.1f} points)")
    offs = {"redundancy": "redundancy", "sens_remap": "row remapping", "saf_zero_map": "SA1 mapping",
            "ret_compensate": "retention scaling", "ir_calibrate": "IR-drop calibration"}
    allon = c("loo2/none")
    if allon and all(c(f"loo2/{o}") for o in offs):
        drops = sorted(((allon["mean"] - c(f"loo2/{o}")["mean"], nm) for o, nm in offs.items()), reverse=True)
        put("loo.rank", ", ".join(f"{nm} ({d:.1f} points)" for d, nm in drops))


def main():
    training()
    nom, r8, wr = neurosim_numbers()
    tab_energy(nom, r8, wr)
    tab_tier1()
    tab_mit()
    fact = factorial()
    all_points_table()
    extra_numbers(fact)
    for k in ("ref/ideal_NB8_w8", "ref/ideal_NB0_w0"):
        if c(k):
            put("acc." + k, f"{c(k)['mean']:.1f}")
    put("repo.url", "\\url{https://github.com/RupanjanBhattacharyya/Reliableformer}")
    if "--figs" in sys.argv:
        sys.path.insert(0, HERE)
        import make_figures
        sys.path.insert(0, HERE)
        make_figures.main(C, T1, NS, NUM, IMG, SW=SW, fact=fact, ROOT=ROOT)
    write_numbers()
    print(f"{len(C)} campaign points, {len(T1)} tier-1 runs, {len(NS)} NeuroSim runs, {len(NUM)} numbers")




# ───────────────────────────────────────────────────────────── Supporting Information tables
def si_tables():
    nom = ns("adc5_cell2_onoff10")
    if nom:
        names = ["Patch embedding"]
        for b in range(6):
            names += [f"B{b + 1} $W_q$", f"B{b + 1} $W_k$", f"B{b + 1} $W_v$", f"B{b + 1} $QK^{{\\mathsf T}}$",
                      f"B{b + 1} $AV$", f"B{b + 1} $W_o$", f"B{b + 1} FFN1", f"B{b + 1} FFN2"]
        names += ["Classifier"]
        rows = []
        for i, l in enumerate(nom["layers"]):
            rows.append(f"{i + 1} & {names[i] if i < len(names) else ''} & {nom['tiles_per_layer'][i] if i < len(nom['tiles_per_layer']) else ''} & "
                        f"{l['latency_ns'] * 1e-3:.1f} & {l['energy_pJ'] * 1e-6:.3f} & {l['adc_pJ'] * 1e-6:.3f} & "
                        f"{l['accum_pJ'] * 1e-6:.3f} & {l['array_pJ'] * 1e-6:.3f} & {l['buffer_pJ'] * 1e-6:.3f} & {l['ic_pJ'] * 1e-6:.3f}\\\\")
        tex = (r"""\begin{longtable}{@{}rlrrrrrrrr@{}}
\caption{Per-layer cost at the $5$-bit nominal point (token-aware NeuroSim, inference mode, one
image). Latency in $\mu$s, energies in $\mu$J. ADC, sense amplifiers; Acc., accumulation;
Array, synaptic arrays with drivers and multiplexers; Buf., buffers; IC, interconnect. Tiles,
NeuroSim tiles of $512\times512$ cells, each holding up to $64$ sub-arrays of $64\times64$ cells;
Figure~2 of the main text counts the $64\times64$ weight blocks of each matrix instead.}\label{tab:S_layers}\\
\toprule
\# & Layer & Tiles & Latency & Energy & ADC & Acc. & Array & Buf. & IC\\
\midrule
\endfirsthead
\toprule
\# & Layer & Tiles & Latency & Energy & ADC & Acc. & Array & Buf. & IC\\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}
""")
        open(os.path.join(GEN, "tabS_layers.tex"), "w").write(tex)
    # lifetime of rewritten buffers
    rates = [1, 10, 100, 1000, 10000]
    ends = [1e6, 1e8, 1e10, 1e12]
    def fmt_t(sec):
        if sec < 3600:
            return f"{sec / 60:.0f}~min"
        if sec < 86400 * 2:
            return f"{sec / 3600:.0f}~h"
        if sec < 86400 * 365.25 * 2:
            return f"{sec / 86400:.0f}~d"
        return f"{sec / 86400 / 365.25:.0f}~y"
    body = []
    for e in ends:
        body.append(f"$10^{{{int(math.log10(e))}}}$ & " + " & ".join(fmt_t(e / r) for r in rates) + "\\\\")
    tex = (r"""\begin{table}[h]
\centering
\caption{Endurance-limited lifetime of a buffer cell rewritten once per inference (dedicated
arrays per block and head). Time-sharing one array set across the $6$ blocks and the
two MatMuls divides every entry by $12$. min, minutes; h, hours; d, days; y, years.}
\label{tab:S_life}
\begin{tabular}{lrrrrr}
\toprule
Endurance (cycles) & \multicolumn{5}{c}{Inferences per second}\\
 & 1 & 10 & 100 & 1000 & 10000\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    open(os.path.join(GEN, "tabS_life.tex"), "w").write(tex)
    # write-cost numbers per layer
    dyn = dyn_write_layers()
    if dyn:
        rows = [f"B{(i - 1) // 8 + 1} {'$K^{{\\mathsf T}}$' if (i - 1) % 8 == 3 else '$V$'} & {l['wu_ns'] * 1e-3:.2f} & {l['wu_pJ'] * 1e-3:.1f} & {6 * l['wu_pJ'] * 1e-3:.1f}\\\\"
                for i, l in dyn]
        tex = (r"""\begin{table}[h]
\centering
\caption{Rewrite cost of the attention buffers from the NeuroSim weight-update model.
The buffers are reprogrammed from the contents produced by one test image to those of the
next; NeuroSim counts the pulses of every cell from its old and new level and reports
per-epoch figures in training-estimation mode, which are divided here by its $300$
updates per epoch. Head-0 array per layer; the six heads of a block are written in
parallel arrays. Batch size $1$ stalls the NeuroSim training estimator, so its default
batch of $200$ was kept; the write figures do not depend on it.}
\label{tab:S_write}
\begin{tabular}{lrrr}
\toprule
Buffer & Latency ($\mu$s) & Energy, 1 head (nJ) & Energy, 6 heads (nJ)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
        open(os.path.join(GEN, "tabS_write.tex"), "w").write(tex)


_main_orig = main


def _no_negative_zero():
    """Print a rounded value of zero as 0.0, not -0.0, in every generated file."""
    import re
    pat = re.compile(r"(?<![\d.])-(0\.0+)(?![\d])")
    for f in glob.glob(os.path.join(GEN, "*.tex")):
        t = open(f).read()
        t2 = pat.sub(r"\1", t)
        if t2 != t:
            open(f, "w").write(t2)


def main():
    _main_orig()
    si_tables()
    write_numbers()
    _no_negative_zero()


if __name__ == "__main__":
    main()
