#!/usr/bin/env python
"""
revision_campaign.py
====================
All accuracy experiments of the AISY-26-01629 revision, run with rf_engine on
the CIFAR-10 test set.  Results are appended to
revision_AISY-26-01629/results/campaign.jsonl, one JSON object per experiment
point (label, configuration, per-seed accuracies, mean, SD, Wilson 95% CI,
t-based 95% CI over chip seeds).  The script is resumable: labels already in the
file are skipped.

  python revision_campaign.py --groups core        # Table/figure re-runs
  python revision_campaign.py --groups all         # everything
"""

import argparse
import copy
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rf_engine as E  # noqa: E402

OUT = os.path.join(ROOT, "revision_AISY-26-01629", "results", "campaign.jsonl")

N_FULL = 10000          # full CIFAR-10 test set
SEEDS = (0, 1, 2, 3, 4)  # five independent chip instances for stochastic points
SEEDS3 = (0, 1, 2)
T85, T125 = 358.15, 398.15


def clean(**kw):
    """Reference operating point of the array-physics analysis: 8-bit AD/DA,
    2^8 conductance levels, no non-ideality."""
    c = E.EngCfg(ir_drop=False, Rline=1.0, NB=8, nb_weight=8)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def mit(c, **kw):
    """Mitigated counterpart: R = 3 redundancy and every countermeasure on."""
    m = copy.copy(c)
    m.mit = True
    m.redundancy = 3
    for k, v in kw.items():
        setattr(m, k, v)
    return m


def stochastic(c):
    return (c.gamma > 0 or c.gamma_random or c.p_sa0 > 0 or c.p_sa1 > 0
            or (c.ret_t > 0 and c.ret_sigma_Ea > 0))


def points(groups):
    P = []

    # five chip seeds for the points of the baseline-versus-mitigated table,
    # three for the other stochastic points
    TABLE = {"d2d/base/g0.1", "d2d/mit/g0.1", "d2d/base/g0.2", "d2d/mit/g0.2", "d2d/base/g0.3",
             "d2d/mit/g0.3", "d2drand/base/g0.15", "d2drand/mit/g0.15", "d2drand/base/g0.3",
             "d2drand/mit/g0.3", "saf/base/sa1/0.01", "saf/mit/sa1/0.01", "saf/base/sa1/0.02",
             "saf/mit/sa1/0.02", "saf/base/sa0/0.04", "saf/mit/sa0/0.04", "saf/base/measured",
             "saf/mit/measured"}
    # the redundancy curve of Figure 10 passes through two of these points (R = 3), and the
    # stochastic-retention row of the table is also an operating point: five chips as well
    TABLE |= {f"tradeoff/{p}/R{R}" for p in ("d2d_g0.3", "sa1_0.02") for R in (1, 2, 3, 4, 5)}
    TABLE |= {"tradeoff/sa1_0.02/R1_nozeromap", "stochret/base/s0.05/t1e+05",
              "stochret/mit/s0.05/t1e+05"}

    def add(group, label, cfg, n=N_FULL, seeds=None):
        if group in groups or "all" in groups:
            if seeds is None:
                seeds = (SEEDS if label in TABLE else SEEDS3) if stochastic(cfg) else (0,)
            if group == "sens":
                n = 5000          # sensitivity sweeps: half the test set
            P.append((label, cfg, n, seeds))

    # ---------------------------------------------------------- reference
    add("core", "ref/ideal_NB8_w8", clean())
    add("core", "ref/ideal_NB0_w0", clean(NB=0, nb_weight=0))
    # ---------------------------------------------------------- IR-drop
    for rl in (0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
        b = clean(ir_drop=True, Rline=rl)
        add("core", f"ir/base/R{rl}", b)
        add("core", f"ir/mit/R{rl}", mit(b))
    # on/off ratio under IR-drop (Gmax fixed at 100 uS, Gmin = Gmax / r)
    for rl in (1.0, 3.0, 5.0):
        for r in (2, 5, 10, 100):
            b = clean(ir_drop=True, Rline=rl, Gmax=100e-6, Gmin=100e-6 / r)
            add("core", f"onoff/base/R{rl}/r{r}", b)
            add("core", f"onoff/mit/R{rl}/r{r}", mit(b))
    # ---------------------------------------------------------- D2D variation
    for g in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8):
        b = clean(gamma=g)
        add("core", f"d2d/base/g{g}", b)
        add("core", f"d2d/mit/g{g}", mit(b))
    for gbar in (0.1, 0.15, 0.2, 0.3):
        b = clean(gamma_random=True, gamma_lo=0.0, gamma_hi=2 * gbar)
        add("core", f"d2drand/base/g{gbar}", b)
        add("core", f"d2drand/mit/g{gbar}", mit(b))
    # ---------------------------------------------------------- retention
    for T, tag in ((T85, "85C"), (T125, "125C")):
        for t in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
            b = clean(ret_t=t, ret_T=T)
            add("core", f"ret/base/{tag}/t{t:.0e}", b)
            add("core", f"ret/mit/{tag}/t{t:.0e}", mit(b))
    # previous convention (drift also on the re-written buffers), for disclosure
    for t in (1e4, 1e5, 1e6):
        b = clean(ret_t=t, ret_T=T85, ret_dynamic=True)
        add("core", f"retdyn/base/85C/t{t:.0e}", b)
        add("core", f"retdyn/mit/85C/t{t:.0e}", mit(b))
    # ---------------------------------------------------------- stuck-at faults
    for p in (0.005, 0.01, 0.02, 0.04, 0.09):
        add("core", f"saf/base/sa0/{p}", clean(p_sa0=p))
        add("core", f"saf/mit/sa0/{p}", mit(clean(p_sa0=p)))
        add("core", f"saf/base/sa1/{p}", clean(p_sa1=p))
        add("core", f"saf/mit/sa1/{p}", mit(clean(p_sa1=p)))
    # measured RRAM defect rates (SA0 1.75 %, SA1 9.04 %)
    add("core", "saf/base/measured", clean(p_sa0=0.0175, p_sa1=0.0904))
    add("core", "saf/mit/measured", mit(clean(p_sa0=0.0175, p_sa1=0.0904)))
    # ---------------------------------------------------------- AD/DA x weight levels
    for wb in (2, 3, 4, 6, 8):
        for ab in (2, 3, 4, 6, 8):
            add("core", f"adda/base/w{wb}/a{ab}", clean(nb_weight=wb, NB=ab))
    # ---------------------------------------------------------- redundancy cost curve
    for R in (1, 2, 3, 4, 5):
        add("core", f"tradeoff/d2d_g0.3/R{R}", mit(clean(gamma=0.3), redundancy=R))
        add("core", f"tradeoff/sa1_0.02/R{R}", mit(clean(p_sa1=0.02), redundancy=R))
    add("core", "tradeoff/sa1_0.02/R1_nozeromap",
        mit(clean(p_sa1=0.02), redundancy=1, saf_zero_map=False))

    # ---------------------------------------------------------- stochastic retention (R2.2)
    for sEa in (0.03, 0.05, 0.10):
        for t in (1e3, 1e4, 1e5, 1e6):
            b = clean(ret_t=t, ret_T=T85, ret_sigma_Ea=sEa)
            add("stochret", f"stochret/base/s{sEa}/t{t:.0e}", b)
            add("stochret", f"stochret/mit/s{sEa}/t{t:.0e}", mit(b, redundancy=1))
    # static D2D at the same per-cell spread for contrast (no retention)
    # ---------------------------------------------------------- sensitivity (R1)
    for Ea in (1.0, 1.1, 1.2, 1.4, 1.55):
        for t in (1e5, 1e6):
            b = clean(ret_t=t, ret_T=T85, ret_Ea=Ea)
            add("sens", f"sensEa/base/Ea{Ea}/t{t:.0e}", b)
            add("sens", f"sensEa/mit/Ea{Ea}/t{t:.0e}", mit(b, redundancy=1))
    for T in (300.15, 330.15, 358.15, 398.15):
        b = clean(ret_t=3.15e7, ret_T=T)
        add("sens", f"sensT/base/T{T - 273.15:.0f}C/1yr", b)
        add("sens", f"sensT/mit/T{T - 273.15:.0f}C/1yr", mit(b, redundancy=1))
    for beta in (0.3, 0.5, 0.7):
        b = clean(ret_t=1e5, ret_T=T85, ret_beta=beta)
        add("sens", f"sensbeta/base/b{beta}", b)
        add("sens", f"sensbeta/mit/b{beta}", mit(b, redundancy=1))
    for (gmin, gmax, tag) in ((1e-6, 10e-6, "1-10uS"), (2e-6, 20e-6, "2-20uS"),
                              (20e-6, 100e-6, "20-100uS")):
        for rl in (1.0, 5.0):
            b = clean(ir_drop=True, Rline=rl, Gmin=gmin, Gmax=gmax)
            add("sens", f"sensG/base/{tag}/R{rl}", b)
            add("sens", f"sensG/mit/{tag}/R{rl}", mit(b))
    for C in (32, 64, 128):
        for rl in (1.0, 3.0, 5.0):
            b = clean(ir_drop=True, Rline=rl, Csize=C)
            add("sens", f"sensC/base/C{C}/R{rl}", b)
            add("sens", f"sensC/mit/C{C}/R{rl}", mit(b))
    return P


def factorial_points(n):
    """2^5 full factorial over NB, IR-drop, D2D, retention and SAF, each run
    with and without mitigation, three chip seeds."""
    P = []
    lv = dict(NB=(8, 5), IR=(0.0, 5.0), G=(0.0, 0.15), RET=(0.0, 1e5),
              SAF=(0.0, 0.01))
    import itertools
    for bits in itertools.product((0, 1), repeat=5):
        nb, ir, g, rt, sf = (lv[k][b] for k, b in zip(("NB", "IR", "G", "RET", "SAF"), bits))
        c = clean(NB=nb, ir_drop=ir > 0, Rline=ir if ir > 0 else 1.0, gamma=g,
                  ret_t=rt, ret_T=T85, p_sa0=sf, p_sa1=sf)
        tag = "".join(str(b) for b in bits)
        for m in (0, 1):
            cfg = mit(c) if m else c
            P.append((f"fact/{'mit' if m else 'base'}/{tag}", cfg, n,
                      (0, 1, 2) if stochastic(cfg) else (0,)))
    # leave-one-out over the mitigations at the all-high corner
    hi = clean(NB=5, ir_drop=True, Rline=5.0, gamma=0.15, ret_t=1e5, ret_T=T85,
               p_sa0=0.01, p_sa1=0.01)
    for off in ("none", "redundancy", "sens_remap", "saf_zero_map", "ret_compensate",
                "ir_calibrate"):
        m = mit(hi)
        if off == "redundancy":
            m.redundancy = 1
        elif off != "none":
            setattr(m, off, False)
        P.append((f"loo/{off}", m, n, (0, 1, 2)))
    return P


def done_labels():
    s = set()
    if os.path.exists(OUT):
        for ln in open(OUT):
            try:
                s.add(json.loads(ln)["label"])
            except Exception:
                pass
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="core")
    ap.add_argument("--fact_n", type=int, default=2000)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    groups = set(a.groups.split(","))
    pts = points(groups)
    if "fact" in groups or "all" in groups:
        pts += factorial_points(a.fact_n)
    if a.only:
        pts = [p for p in pts if p[0].startswith(a.only)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = done_labels()
    P = E.load_params()
    todo = [p for p in pts if p[0] not in done]
    print(f"{len(pts)} points, {len(todo)} to run", flush=True)
    for i, (label, cfg, n, seeds) in enumerate(todo, 1):
        t0 = time.time()
        r = E.evaluate(cfg, seeds=seeds, n=n, P=P)
        r["label"] = label
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[{i}/{len(todo)}] {label:40s} mean {r['mean']:6.2f}  sd {r['std']:5.2f}  "
              f"CI [{r['wilson_lo']:.1f},{r['wilson_hi']:.1f}]  {time.time() - t0:6.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
