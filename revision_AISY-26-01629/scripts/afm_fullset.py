#!/usr/bin/env python
"""Full-test-set (10,000 images) re-runs of the main-text panels that the initial
submission evaluated on 36 images, on the ORIGINAL sweep grids of fast_analysis.py /
mitigated_analysis.py (pre-'Config B' version):

  Fig 5d : accuracy vs on/off ratio r in {2,5,10,20,50,100,200} at Rline 1, 3, 5 Ohm
           (Gmax = 100 uS, Gmin = Gmax/r), baseline
  Fig 6b : 'crossbar rows' r in {64,96,128,160,208,256} emulated as Rline = r/64 Ohm,
           w/o gain (B = 1) and w/ AFM gain B = 1 + 0.10*Rline, baseline
  Fig 6c : Rline in {0.1,1,2,3,5,8} Ohm, w/o gain and w/ CAFM gain B = 1 + 0.10*Rline
  Fig 11a: Rline in {0.1,1,2,3,5,8} Ohm, baseline and mitigated
  Fig 11f: on/off ratio in {2,5,10,20,50,100} at Rline 3 Ohm, baseline and mitigated

IR-drop on the static weight arrays, 8-bit AD/DA, 2^8 levels; deterministic, one run
per point.  Points already in results/campaign.jsonl are reused by the plotting
script; only missing points are run here.  Resumable; output results/fullset_36img_panels.jsonl."""
import copy, json, os, sys, time
TP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
sys.path.insert(0, TP)
import rf_engine as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "results", "fullset_36img_panels.jsonl"))
CAMP = os.path.abspath(os.path.join(HERE, "..", "results", "campaign.jsonl"))


def clean(**kw):
    c = E.EngCfg(ir_drop=False, Rline=1.0, NB=8, nb_weight=8)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def mit(c):
    m = copy.copy(c); m.mit = True; m.redundancy = 3
    return m


def lab_ir(rl, B=1.0):
    return f"gain/base/R{rl}/B{round(B, 4)}"


pts = []
# reproducibility check against two campaign points
pts.append(("check/ref/ideal_NB8_w8", clean()))
pts.append(("check/ir/base/R8.0", clean(ir_drop=True, Rline=8.0)))
# Fig 5d and 11f: on/off ratio
for rl in (1.0, 3.0, 5.0):
    for r in (2, 5, 10, 20, 50, 100, 200):
        b = clean(ir_drop=True, Rline=rl, Gmax=100e-6, Gmin=100e-6 / r)
        pts.append((f"onoff/base/R{rl}/r{r}", b))
        if rl == 3.0 and r <= 100:
            pts.append((f"onoff/mit/R{rl}/r{r}", mit(b)))
# Fig 6b, 6c, 11a: line resistance, with and without current gain
rl_rows = [r / 64.0 for r in (64, 96, 128, 160, 208, 256)]
rl_cafm = [0.1, 1.0, 2.0, 3.0, 5.0, 8.0]
for rl in sorted(set(rl_rows + rl_cafm)):
    pts.append((lab_ir(rl, 1.0), clean(ir_drop=True, Rline=rl)))
    B = 1.0 + 0.10 * rl
    pts.append((lab_ir(rl, B), clean(ir_drop=True, Rline=rl, afm_B=B)))
for rl in rl_cafm:
    pts.append((f"ir/mit/R{rl}", mit(clean(ir_drop=True, Rline=rl))))

# reuse campaign results where the identical configuration exists
camp = {}
if os.path.exists(CAMP):
    for l in open(CAMP):
        r = json.loads(l); camp[r["label"]] = r
alias = {}
for label, _ in pts:
    if label.startswith("gain/base/") and label.endswith("/B1.0"):
        rl = label.split("/")[2][1:]
        alias[label] = f"ir/base/R{float(rl)}"
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["label"] for l in open(OUT)}
todo = []
for label, cfg in pts:
    if label in done:
        continue
    src = alias.get(label, label)
    if not label.startswith("check/") and src in camp:
        r = dict(camp[src]); r["label"] = label; r["source"] = "campaign:" + src
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        continue
    todo.append((label, cfg))

P = E.load_params()
print(f"{len(pts)} points, {len(todo)} to run", flush=True)
for label, cfg in todo:
    t0 = time.time()
    r = E.evaluate(cfg, seeds=(0,), n=10000, P=P)
    r["label"] = label; r["source"] = "run"
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{label:28s} {r['mean']:6.2f}  [{r['wilson_lo']:.1f},{r['wilson_hi']:.1f}]  "
          f"{time.time() - t0:5.1f}s", flush=True)
print("FULLSET_DONE")
