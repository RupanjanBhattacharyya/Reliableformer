#!/usr/bin/env python
"""
neurosim_token_aware.py
=======================
Token-aware DNN+NeuroSim V2.1 estimation of the ViT-CIFAR-10 accelerator
(revision AISY-26-01629).

The original per-epoch hook (`utee/hook_transformer.py`) describes every layer
to NeuroSim as a 1x1 input feature map, so NeuroSim's
    numInVector = (IFM_row - K_row + 1)/stride * (IFM_col - K_col + 1)/stride
(Chip.cpp:699) equals 1 and the input trace holds a single token.  A transformer
linear layer, however, processes all n = 64 tokens of an image, and each
attention MatMul processes 64 query (or attention) vectors in each of h = 6
heads.  This driver writes a layer description in which
  * every token-wise layer is a 1x1 convolution over an 8x8 token grid
    (numInVector = 64, numComputation counts all 64 tokens),
  * Q.K^T and A.V are one layer per block with numInVector = 6 x 64 = 384
    (16 x 24 grid) on the representative head-0 buffer array,
  * the classifier sees the single pooled vector,
and runs NeuroSim in inference mode (trainingEstimation = false), so latency and
energy are per image.  The input traces are the 8-bit bit planes of the actual
activations of one test image (column = vector * 8 + bit, as in NeuroSim's
`write_matrix_activation_conv`).

Usage:
  python neurosim_token_aware.py --out runs/nominal --adc 5 --cell 2 --onoff 10
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import rf_engine as E  # noqa: E402

NS_SRC = os.path.join(ROOT, "NeuroSIM")


# ───────────────────────────────────────────────────────────────── traces
def dec2bin(x, n):
    """utee/hook_transformer.dec2bin (two's-complement bit planes)."""
    y = x.copy()
    out = []
    delta = 1.0 / (2 ** (n - 1))
    x_int = x / delta
    base = 2 ** (n - 1)
    y[x_int >= 0] = 0
    y[x_int < 0] = 1
    rest = x_int + base * y
    out.append(y.copy())
    for _ in range(n - 1):
        base /= 2
        y[rest >= base] = 1
        y[rest < base] = 0
        rest = rest - base * y
        out.append(y.copy())
    return out


def q8(a):
    """Normalise to [-1,1) and round to the 8-bit grid (DAC codes)."""
    a = np.asarray(a, dtype=np.float64)
    m = max(np.abs(a).max(), 1e-12)
    return np.clip(np.round(a / m * 128.0), -128, 127) / 128.0


def write_weight(W_in_out, path):
    """NeuroSim weight file: rows = inputs, columns = outputs, values in [-1,1]."""
    np.savetxt(path, q8(W_in_out), delimiter=",", fmt="%10.5f")


def write_input(X_vec_in, path, bits=8):
    """NeuroSim conv-style input trace: (rows = inputs, cols = vectors*bits)."""
    X = q8(X_vec_in)                      # (vectors, inputs)
    nv, ni = X.shape
    filled = np.zeros((ni, nv * bits), dtype=np.float32)
    planes = dec2bin(X, bits)             # list of (vectors, inputs)
    for b, pl in enumerate(planes):
        filled[:, b::bits] = pl.T
    np.savetxt(path, filled, delimiter=",", fmt="%d")
    return float(filled.mean())


@torch.no_grad()
def capture(image_index=0):
    """Ideal-arithmetic forward of one test image; returns the operands of every
    crossbar layer in network order: (name, W_in_out, X_vectors, grid)."""
    P = E.load_params()
    xs, _ = E.test_set(image_index + 1)
    img = xs[image_index:image_index + 1].to(E.DEV)
    N, D, p = P["seq_len"], P["d_model"], P["patch_size"]
    x = img.reshape(1, 3, 32 // p, p, 32 // p, p).permute(0, 2, 4, 1, 3, 5)
    x = x.reshape(N, 3 * p * p)
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=E.DT, device=E.DEV)
    npy = lambda t: t.detach().cpu().numpy()
    layers = []

    def lin(name, W, X):
        layers.append((name, np.asarray(W), npy(X), (8, 8)))
        return X @ T(W)

    emb = E.wage_act(lin("PatchEmbed", P["patch_W"], x))
    tok = E.layernorm(emb.reshape(1, N, D), P["patch_ln"]) + P["pos_embed"]
    tok = tok[0]
    for i, blk in enumerate(P["blocks"]):
        H, hd = blk["num_heads"], blk["head_dim"]
        h = E.layernorm(tok, blk["ln1"])
        q = E.wage_act(lin(f"Wq_L{i}", blk["Wq"], h)).reshape(N, H, hd).permute(1, 0, 2)
        k = E.wage_act(lin(f"Wk_L{i}", blk["Wk"], h)).reshape(N, H, hd).permute(1, 0, 2)
        v = E.wage_act(lin(f"Wv_L{i}", blk["Wv"], h)).reshape(N, H, hd).permute(1, 0, 2)
        logits = (q @ k.transpose(-2, -1)) / blk["scale"]
        aw = E.softmax(logits)
        # representative head-0 buffer arrays, all heads' vectors
        layers.append((f"MatMul1_L{i}", npy(k[0].T), npy(q.reshape(H * N, hd)), (16, 24)))
        layers.append((f"MatMul2_L{i}", npy(v[0]), npy(aw.reshape(H * N, N)), (16, 24)))
        ctx = (aw @ v).permute(1, 0, 2).reshape(N, D)
        tok = tok + E.wage_act(lin(f"Wo_L{i}", blk["Wo"], ctx))
        h = E.layernorm(tok, blk["ln2"])
        hid = E.gelu_as(E.wage_act(lin(f"FFN1_L{i}", blk["fc1"], h)))
        tok = tok + E.wage_act(lin(f"FFN2_L{i}", blk["fc2"], hid))
    tok = E.layernorm(tok, P["ln_out"])
    pooled = tok.mean(0, keepdim=True)
    layers.append(("Classifier", np.asarray(P["head_W"]), npy(pooled), (1, 1)))
    return layers


def write_traces(layer_dir, image_index=0, rep=1):
    """rep > 1 replicates every weight row rep times and repeats the input, i.e.
    R-replica redundancy with the replicas on the same bit line, whose currents
    add before the shared ADC (no extra converters)."""
    os.makedirs(layer_dir, exist_ok=True)
    rows, args = [], []
    for name, W, X, grid in capture(image_index):
        if rep > 1 and name != "Classifier":
            W = np.vstack([W] * rep)
            X = np.hstack([X] * rep)
        din, dout = W.shape
        assert X.shape[1] == din, (name, X.shape, W.shape)
        assert grid[0] * grid[1] == X.shape[0], (name, grid, X.shape)
        wf = os.path.join(layer_dir, f"weight_{name}.csv")
        xf = os.path.join(layer_dir, f"input_{name}.csv")
        write_weight(W, wf)
        act = write_input(X, xf)
        rows.append([grid[0], grid[1], din, 1, 1, dout, 0, 1])
        args += [wf, wf, xf, f"{act:.7f}"]
    net = os.path.join(layer_dir, "NetWork_TokenAware.csv")
    np.savetxt(net, np.array(rows, dtype=int), delimiter=",", fmt="%d")
    return net, args, [r for r in rows]


# ───────────────────────────────────────────────────────────────── build/run
def set_cpp(txt, field, literal):
    pat = re.compile(r"(\b%s\s*=\s*)[^;]+;" % re.escape(field))
    new, n = pat.subn(r"\g<1>%s;" % literal, txt, count=1)
    if n != 1:
        raise RuntimeError(field)
    return new


def build(build_dir, adc, cell, onoff, training=False, extra=None):
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)
    shutil.copytree(NS_SRC, build_dir,
                    ignore=shutil.ignore_patterns("*.o", "main", "*.bak", "*Zone.Identifier",
                                                  "NeuroSim_Results_Each_Epoch"))
    p = os.path.join(build_dir, "Param.cpp")
    t = open(p).read()
    t = set_cpp(t, "trainingEstimation", "true" if training else "false")
    t = set_cpp(t, "levelOutput", str(2 ** adc))
    t = set_cpp(t, "cellBit", str(cell))
    t = set_cpp(t, "maxNumLevelLTP", str(2 ** cell))
    t = set_cpp(t, "maxNumLevelLTD", str(2 ** cell))
    t = set_cpp(t, "resistanceOff", repr(onoff * 100e3))
    for k, v in (extra or {}).items():
        t = set_cpp(t, k, v)
    open(p, "w").write(t)
    r = subprocess.run(["make", "-j4", "-C", build_dir], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])


NUM = r"([-\d.eE+]+|-?nan|-?inf)"


def parse(stdout):
    res = {"layers": []}
    blocks = re.split(r"-+ Estimation of Layer (\d+) -+", stdout)
    for i in range(1, len(blocks) - 1, 2):
        n, b = int(blocks[i]), blocks[i + 1]
        g = lambda pat: float(m.group(1)) if (m := re.search(pat + r"\s*" + NUM, b)) else float("nan")
        res["layers"].append(dict(
            layer=n,
            latency_ns=g(r"readLatency of Forward is:"),
            energy_pJ=g(r"readDynamicEnergy of Forward is:"),
            leak_pJ=g(r"leakageEnergy is:"),
            adc_pJ=g(r"ADC \(or S/As and precharger for SRAM\) readDynamicEnergy is :"),
            accum_pJ=g(r"Accumulation Circuits \(subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units\) readDynamicEnergy is :"),
            array_pJ=g(r"Synaptic Array w/o ADC \(Forward \+ Activate Gradient\) readDynamicEnergy is :"),
            buffer_pJ=g(r"Buffer readDynamicEnergy is:"),
            ic_pJ=g(r"Interconnect readDynamicEnergy is:"),
            dram_pJ=g(r"DRAM data transfer Energy is :"),
            adc_ns=g(r"ADC \(or S/As and precharger for SRAM\) readLatency is :"),
            accum_ns=g(r"Accumulation Circuits \(subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units\) readLatency is :"),
            array_ns=g(r"Synaptic Array w/o ADC \(Forward \+ Activate Gradient\) readLatency is :"),
            buffer_ns=g(r"Buffer buffer latency is:"),
            ic_ns=g(r"Interconnect latency is:"),
            dram_ns=g(r"DRAM data transfer Latency is :"),
            wu_ns=g(r"writeLatency of Weight Update is:"),
            wu_pJ=g(r"writeDynamicEnergy of Weight Update is:"),
        ))
    s = stdout.split("Summary")[-1]
    gs = lambda pat: float(m.group(1)) if (m := re.search(pat + r"\s*" + NUM, s)) else float("nan")
    res["chip"] = dict(
        area_um2=gs(r"ChipArea :"),
        area_array_um2=gs(r"Chip total CIM \(Forward\+Activation Gradient\) array :"),
        area_ic_um2=gs(r"Total IC Area on chip \(Global and Tile/PE local\):"),
        area_adc_um2=gs(r"Total ADC \(or S/As and precharger for SRAM\) Area on chip :"),
        area_accum_um2=gs(r"Total Accumulation Circuits \(subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units\) on chip :"),
        area_other_um2=gs(r"Other Peripheries \(e.g. decoders, mux, switchmatrix, buffers, pooling and activation units\) :"),
        latency_ns=gs(r"Chip readLatency of Forward \(per epoch\) is:"),
        energy_pJ=gs(r"Chip readDynamicEnergy of Forward \(per epoch\) is:"),
        leak_pJ=gs(r"Chip leakage Energy is:"),
        leak_uW=gs(r"Chip leakage Power is:"),
        adc_ns=gs(r"ADC \(or S/As and precharger for SRAM\) readLatency is :"),
        adc_pJ=gs(r"ADC \(or S/As and precharger for SRAM\) readDynamicEnergy is :"),
        accum_pJ=gs(r"Accumulation Circuits \(subarray level: adders, shiftAdds; PE/Tile/Global level: accumulation units\) readDynamicEnergy is :"),
        array_pJ=gs(r"Synaptic Array w/o ADC \(Forward \+ Activate Gradient\) readDynamicEnergy is :"),
        buffer_pJ=gs(r"Buffer readDynamicEnergy is:"),
        ic_pJ=gs(r"Interconnect readDynamicEnergy is:"),
        dram_pJ=gs(r"DRAM data transfer DynamicEnergy is :"),
        tops_w=gs(r"Energy Efficiency TOPS/W:"),
        tops=gs(r"Throughput TOPS:"),
        fps=gs(r"Throughput FPS:"),
        peak_tops_w=gs(r"Peak Energy Efficiency TOPS/W:"),
        peak_tops=gs(r"Peak Throughput TOPS:"),
        runtime_s=gs(r"Total Run-time of NeuroSim:"),
    )
    tiles = re.findall(r"layer(\d+): (\d+)\n", stdout.split("# of tile used for each layer")[-1].split("Speed-up")[0])
    res["tiles_per_layer"] = [int(t) for _, t in tiles]
    return res


def run(out, adc, cell, onoff, layer_dir, training=False, extra=None, tag="999",
        args_override=None):
    out = os.path.abspath(out)
    layer_dir = os.path.abspath(layer_dir)
    os.makedirs(out, exist_ok=True)
    bdir = os.path.join(out, "build")
    build(bdir, adc, cell, onoff, training, extra)
    net, args, rows = write_traces(layer_dir) if not os.path.exists(
        os.path.join(layer_dir, "args.txt")) else _load_args(layer_dir)
    if args_override is not None:
        net, args = args_override
    absp = lambda a: os.path.join(ROOT, a) if (a.endswith(".csv") and not os.path.isabs(a)) else a
    net, args = absp(net), [absp(a) for a in args]
    os.makedirs(os.path.join(out, "NeuroSim_Results_Each_Epoch"), exist_ok=True)
    cmd = [os.path.join(bdir, "main"), tag, net, "8", "8"] + args
    r = subprocess.run(cmd, cwd=out, capture_output=True, text=True)
    open(os.path.join(out, "stdout.txt"), "w").write(r.stdout + "\n" + r.stderr)
    res = parse(r.stdout)
    res.update(adc=adc, cell=cell, onoff=onoff, training=training, network=rows)
    import json
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    return res


def _load_args(layer_dir):
    import json
    d = json.load(open(os.path.join(layer_dir, "args.txt")))
    return d["net"], d["args"], d["rows"]


def prepare(layer_dir, image_index=0, rep=1):
    import json
    net, args, rows = write_traces(layer_dir, image_index, rep)
    json.dump(dict(net=net, args=args, rows=rows), open(os.path.join(layer_dir, "args.txt"), "w"))
    return net, args, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default=os.path.join(ROOT, "revision_AISY-26-01629", "results",
                                                     "neurosim_token_aware", "layers"))
    ap.add_argument("--adc", type=int, default=5)
    ap.add_argument("--cell", type=int, default=2)
    ap.add_argument("--onoff", type=float, default=10.0)
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    if a.prepare or not os.path.exists(os.path.join(a.layers, "args.txt")):
        prepare(a.layers)
    r = run(a.out, a.adc, a.cell, a.onoff, a.layers)
    c = r["chip"]
    print(f"adc={a.adc} cell={a.cell} onoff={a.onoff}: area {c['area_um2']:.4g} um2, "
          f"latency {c['latency_ns']:.4g} ns, energy {c['energy_pJ']:.4g} pJ/image, "
          f"TOPS/W {c['tops_w']:.4g}, runtime {c['runtime_s']} s")


def prepare_write(layer_dir, write_dir):
    """Weight-update traces for the dynamic-array write cost: the K^T/V buffers
    hold image 1 (weightOld) and are rewritten with image 0 (weight); every
    static layer has weightOld = weight, so NeuroSim charges no write for it."""
    import json
    os.makedirs(write_dir, exist_ok=True)
    d = json.load(open(os.path.join(layer_dir, "args.txt")))
    args = list(d["args"])
    l1 = capture(1)
    for i, (name, W, X, grid) in enumerate(l1):
        if name.startswith("MatMul"):
            old = os.path.join(write_dir, f"weightOld_{name}.csv")
            write_weight(W, old)
            args[4 * i + 1] = old
    json.dump(dict(net=d["net"], args=args), open(os.path.join(write_dir, "args_write.txt"), "w"))
    return d["net"], args


def run_write(out, layer_dir, adc=5, cell=2, onoff=10.0):
    import json
    wdir = os.path.join(os.path.abspath(out), "traces")
    net, args = prepare_write(os.path.abspath(layer_dir), wdir)
    return run(out, adc, cell, onoff, layer_dir, training=True,
               extra={"batchSize": "1", "numIteration": "1"}, args_override=(net, args))


def reparse(out):
    import json
    out = os.path.abspath(out)
    r = json.load(open(os.path.join(out, "result.json")))
    p = parse(open(os.path.join(out, "stdout.txt")).read())
    r.update(p)
    json.dump(r, open(os.path.join(out, "result.json"), "w"), indent=1)
    return r


def run_write_dynamic_only(out, layer_dir, write_traces_dir, adc=5, cell=2, onoff=10.0):
    """Write cost of the 12 attention-buffer layers alone (training-estimation mode,
    one image per iteration). The static layers carry no write (weightOld = weight)
    but dominate the run time of the full-network run, so they are left out."""
    import json
    layer_dir = os.path.abspath(layer_dir)
    d = json.load(open(os.path.join(layer_dir, "args.txt")))
    rows = np.loadtxt(d["net"], delimiter=",", dtype=int)
    keep = [i for i in range(len(rows)) if i >= 1 and (i - 1) % 8 in (3, 4) and i < 49]
    os.makedirs(os.path.abspath(out), exist_ok=True)
    net = os.path.join(os.path.abspath(out), "NetWork_dynamic.csv")
    np.savetxt(net, rows[keep], delimiter=",", fmt="%d")
    args = []
    for i in keep:
        w, _, x, a = d["args"][4 * i:4 * i + 4]
        name = os.path.basename(w).replace("weight_", "").replace(".csv", "")
        old = os.path.join(os.path.abspath(write_traces_dir), f"weightOld_{name}.csv")
        args += [w, old, x, a]
    return run(out, adc, cell, onoff, layer_dir, training=True,
               extra={"batchSize": "1", "numIteration": "1"}, args_override=(net, args))


def run_write_dynamic_1vec(out, layer_dir, write_traces_dir, adc=5, cell=2, onoff=10.0,
                           batch=200, iters=300):
    """As run_write_dynamic_only, with one input vector per layer. The weight-update
    (rewrite) energy and latency depend only on the old and new array contents, so
    they are unchanged, while the training-mode gradient estimation becomes fast."""
    import json
    layer_dir = os.path.abspath(layer_dir)
    out = os.path.abspath(out)
    d = json.load(open(os.path.join(layer_dir, "args.txt")))
    rows = np.loadtxt(d["net"], delimiter=",", dtype=int)
    keep = [i for i in range(len(rows)) if i >= 1 and (i - 1) % 8 in (3, 4) and i < 49]
    os.makedirs(out, exist_ok=True)
    r1 = rows[keep].copy(); r1[:, 0] = 1; r1[:, 1] = 1
    net = os.path.join(out, "NetWork_dynamic_1vec.csv")
    np.savetxt(net, r1, delimiter=",", fmt="%d")
    args = []
    for i in keep:
        w, _, x, a = d["args"][4 * i:4 * i + 4]
        name = os.path.basename(w).replace("weight_", "").replace(".csv", "")
        old = os.path.join(os.path.abspath(write_traces_dir), f"weightOld_{name}.csv")
        X = np.loadtxt(x, delimiter=",")[:, :8]
        x1 = os.path.join(out, f"input1_{name}.csv")
        np.savetxt(x1, X, delimiter=",", fmt="%d")
        args += [w, old, x1, f"{X.mean():.7f}"]
    # NeuroSim's training estimator stalls with batchSize = 1 (log2 of the batch
    # size sizes the gradient accumulator), so the default batch is kept and the
    # weight-update figures, which NeuroSim multiplies by numIteration (one
    # update per batch), are divided by numIteration by the caller.
    return run(out, adc, cell, onoff, layer_dir, training=True,
               extra={"batchSize": str(batch), "numIteration": str(iters)}, args_override=(net, args))
