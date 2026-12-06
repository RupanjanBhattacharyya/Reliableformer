#!/usr/bin/env python
"""Full-test-set (10,000 images) re-runs of the remaining main-text accuracy panels
that the initial submission evaluated on 150 to 500 images, on the ORIGINAL sweep
grids of fast_analysis.py, mitigated_analysis.py, and _tradeoff_test.py:

  Fig 5f : retention, t in {0, 1e1 ... 1e7} s at 85 and 125 C, baseline
  Fig 5g : uniform D2D variation, gamma in {0, 0.1 ... 0.6, 0.8, 1.0}, baseline
  Fig 5h : uniform gamma and random gamma ~ U[0, 2 gbar], gbar in {0 ... 0.5}, and
           the fixed random range gamma in [0.05, 0.25], baseline
  Fig 5i : SA0 and SA1 proportions {0, 1, 2, 4, 6, 9, 12} %, baseline
  Fig 6a : weight x AD/DA precision {2,3,4,6,8}^2, baseline
  Fig 10 : redundancy R = 1..5 at gamma = 0.3, SA1 2 % decomposition
  Fig 11b-e: the grids of panels (b)-(e), baseline and mitigated
  Fig 12 : weight x AD/DA precision {2,3,4,6}^2, baseline and mitigated

Same conventions as revision_campaign.py (8-bit AD/DA and 2^8 levels unless swept,
R = 3 and every countermeasure in the mitigated pipeline, three chip instances for
stochastic points).  Points that already exist in results/campaign.jsonl with the
identical configuration are reused; only missing points are run.  Resumable;
output results/fullset_remaining.jsonl."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.abspath(os.path.join(HERE, "..", ".."))  # repository root
sys.path.insert(0, TP)
import rf_engine as E
import revision_campaign as RC

OUT = os.path.abspath(os.path.join(HERE, "..", "results", "fullset_remaining.jsonl"))
CAMP = os.path.abspath(os.path.join(HERE, "..", "results", "campaign.jsonl"))
clean, mit = RC.clean, RC.mit
T = {"85C": RC.T85, "125C": RC.T125}

pts, alias = [], {}


def add(label, cfg, same_as=None):
    pts.append((label, cfg))
    if same_as:
        alias[label] = same_as


REF, MREF = "ref/ideal_NB8_w8", "mitref/clean"
add(MREF, mit(clean()))
# Fig 5f, 11d: retention
for tag in ("85C", "125C"):
    for t in (0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        lb = f"ret/base/{tag}/t{t:.0e}"
        add(lb, clean(ret_t=t, ret_T=T[tag]), REF if t == 0 else None)
        if tag == "85C" and t <= 1e6:
            add(f"ret/mit/{tag}/t{t:.0e}", mit(clean(ret_t=t, ret_T=T[tag])),
                MREF if t == 0 else None)
# Fig 5g, 5h, 11b: uniform variation
for g in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
    add(f"d2d/base/g{g}", clean(gamma=g), REF if g == 0 else None)
    if g in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        add(f"d2d/mit/g{g}", mit(clean(gamma=g)), MREF if g == 0 else None)
# Fig 5h, 11c: random per-cell variation gamma ~ U[0, 2 gbar]
for gb in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
    c = clean(gamma_random=True, gamma_lo=0.0, gamma_hi=2 * gb) if gb > 0 else clean()
    add(f"d2drand/base/g{gb}", c, REF if gb == 0 else None)
    if gb <= 0.4:
        add(f"d2drand/mit/g{gb}", mit(c), MREF if gb == 0 else None)
add("d2drand/base/fixed0.05-0.25", clean(gamma_random=True, gamma_lo=0.05, gamma_hi=0.25))
# Fig 5i, 11e: stuck-at faults
for p in (0.0, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12):
    for kind in ("sa0", "sa1"):
        c = clean(**{f"p_{kind}": p})
        add(f"saf/base/{kind}/{p}", c, REF if p == 0 else None)
        add(f"saf/mit/{kind}/{p}", mit(c), MREF if p == 0 else None)
# Fig 6a, 12: weight x AD/DA precision
for wb in (2, 3, 4, 6, 8):
    for ab in (2, 3, 4, 6, 8):
        add(f"adda/base/w{wb}/a{ab}", clean(nb_weight=wb, NB=ab))
        if wb <= 6 and ab <= 6:
            add(f"adda/mit/w{wb}/a{ab}", mit(clean(nb_weight=wb, NB=ab)))
# Fig 10: redundancy trade-off (all in the campaign)
for R in (1, 2, 3, 4, 5):
    add(f"tradeoff/d2d_g0.3/R{R}", mit(clean(gamma=0.3), redundancy=R))
for R in (1, 3, 5):
    add(f"tradeoff/sa1_0.02/R{R}", mit(clean(p_sa1=0.02), redundancy=R))

camp = {}
if os.path.exists(CAMP):
    for l in open(CAMP):
        r = json.loads(l); camp[r["label"]] = r
done = set()
if os.path.exists(OUT):
    # entries copied from the campaign are refreshed, so that points extended there (for
    # example to five chips) are picked up
    old = [json.loads(l) for l in open(OUT) if l.strip()]
    for r in old:
        src = r.get("source", "")
        if src.startswith("campaign:") and src[9:] in camp:
            lab = r["label"]; r.update(camp[src[9:]]); r["label"] = lab; r["source"] = src
    with open(OUT, "w") as f:
        for r in old:
            f.write(json.dumps(r) + "\n")
    done = {r["label"] for r in old}
todo = []
for label, cfg in pts:
    if label in done:
        continue
    src = alias.get(label, label)
    if src in camp:
        r = dict(camp[src]); r["label"] = label; r["source"] = "campaign:" + src
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        done.add(label)
        continue
    if src != label:
        continue                     # resolved after its source has been run
    todo.append((label, cfg))

P = E.load_params()
print(f"{len(pts)} points, {len(todo)} to run", flush=True)
for label, cfg in todo:
    t0 = time.time()
    seeds = RC.SEEDS3 if RC.stochastic(cfg) else (0,)
    r = E.evaluate(cfg, seeds=seeds, n=RC.N_FULL, P=P)
    r["label"] = label; r["source"] = "run"
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{label:30s} {r['mean']:6.2f}  seeds={len(seeds)}  {time.time() - t0:6.1f}s", flush=True)
# aliases whose source was run in this script
runs = {json.loads(l)["label"]: json.loads(l) for l in open(OUT)}
for label, src in alias.items():
    if label not in runs and src in runs:
        r = dict(runs[src]); r["label"] = label; r["source"] = "alias:" + src
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
print("REMAINING_DONE", flush=True)
