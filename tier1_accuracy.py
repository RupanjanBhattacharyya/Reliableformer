#!/usr/bin/env python
"""
tier1_accuracy.py
=================
Accuracy-only re-run of the Tier-1 device sweep on the NeuroSim inference path
(QLinear with RRAM bit-slicing, on/off ratio, ADC quantization and conductance
variation, exactly as inference_transformer.py builds it), on all 10,000 CIFAR-10
test images, with several random seeds for the stochastic variation points.  It
does not call the NeuroSim C++ core (hardware metrics come from
neurosim_token_aware.py) and writes one JSON line per run to
revision_AISY-26-01629/results/tier1_accuracy.jsonl.
"""
import json, os, sys, tempfile, time
import numpy as np, torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "revision_AISY-26-01629", "results", "tier1_accuracy.jsonl")


def build(onoff, adc, cell, vari):
    import types
    from utee import wage_initializer as wi, wage_quantizer as wq
    wi.INIT_BITS_OVERRIDE = 16
    wq.SCALE_AWARE_W = True
    from models.ViT_CIFAR import cifar_vit
    from modules.quantization_cpu_np_infer import QLinear, QConv2d
    a = types.SimpleNamespace(wl_weight=8, wl_activate=8, wl_error=8, wl_grad=8, cellBit=cell,
                              subArray=64, ADCprecision=adc, onoffratio=onoff, inference=1,
                              vari=vari, t=0.0, v=0.0, detect=0, target=0.0, arch="recat",
                              mapping="recat", cuda=True)
    m = cifar_vit(args=a)
    import inference_fast as IF
    m.load_state_dict(torch.load(IF.find_checkpoint(), map_location="cuda"), strict=False)
    m.cuda().eval()
    for mod in m.modules():
        if isinstance(mod, (QLinear, QConv2d)):
            mod.inference, mod.onoffratio, mod.cellBit = 1, onoff, cell
            mod.ADCprecision, mod.vari, mod.t, mod.v, mod.detect, mod.target = adc, vari, 0.0, 0.0, 0, 0.0
    return m


@torch.no_grad()
def run(onoff, adc, cell, vari, seed):
    from cifar.dataset import get_cifar10
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    m = build(onoff, adc, cell, vari)
    _, test = get_cifar10(batch_size=200, num_workers=1,
                          data_root=os.path.join(tempfile.gettempdir(), "public_dataset", "pytorch"))
    c = n = 0
    for x, y in test:
        p = m(x.cuda()).argmax(1).cpu()
        c += int((p == y).sum()); n += len(y)
    return c, n


def main():
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["label"] for l in open(OUT)}
    # Deterministic points (ADC, cell, on/off) are identical to the earlier
    # full-test-set sweep (sweep_results_CIFAR/results.csv, reproduced exactly at
    # the nominal point), so only the stochastic variation points are repeated.
    pts = [(f"vari{v}_s{s}", 10.0, 5, 2, v, s) for s in range(3) for v in (0.05, 0.1, 0.15, 0.2, 0.3)]
    for lab, onoff, adc, cell, vari, seed in pts:
        if lab in done:
            continue
        t0 = time.time()
        c, n = run(onoff, adc, cell, vari, seed)
        r = dict(label=lab, onoff=onoff, adc=adc, cell=cell, vari=vari, seed=seed, correct=c, n=n,
                 acc=100.0 * c / n, time_s=time.time() - t0)
        open(OUT, "a").write(json.dumps(r) + "\n")
        print(f"{lab:14s} {r['acc']:.2f}%  {r['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
