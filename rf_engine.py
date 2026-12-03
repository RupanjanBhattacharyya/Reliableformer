#!/usr/bin/env python
"""
rf_engine.py
============
GPU evaluation engine for the Reliableformer analyses (revision AISY-26-01629).

It reproduces the arithmetic of the FAST baseline pipeline (`inference_fast.py`,
`fast_simulator.py`) and of the mitigated pipeline (`inference_mitigated.py`,
`mitigated_simulator.py`) operation for operation (DAC/ADC range-adaptive
quantisation per crossbar call, differential G+/G- mapping, WAGE 8-bit activation
quantisation, digital LayerNorm/softmax/GELU), with four changes that make the
statistics physically meaningful and the full test set tractable:

1. Exact IR-drop by transfer matrices.  The FAST crossbar network is linear
   (cell conductances, line resistances, ideal drivers at the row ends and a
   grounded column end), so the column currents are I = T(G)^T V.  T is obtained
   from the same MNA solver (`fast_simulator._solve_crossbar`) with M unit-voltage
   right-hand sides, once per crossbar and chip instance, after which every token
   of every image costs one matrix product.  The result equals the per-token MNA
   solve to solver precision (checked by `selftest()`).
2. Chip instances.  Device-to-device (D2D) variation, per-cell variation severity
   and stuck-at-fault (SAF) maps of the STATIC weight arrays are drawn once per
   chip seed and frozen across all test images.  The baseline pipeline re-drew
   them for every crossbar call (every batch), which averages over chips.
3. Dynamic buffer arrays.  K^T and V are re-written for every input, so their
   programming noise is drawn fresh at every write (cycle-to-cycle), while their
   SAF map and per-cell variation severity are properties of the physical array
   and stay frozen per chip.  Retention drift is NOT applied to them by default
   (they hold data for microseconds); `ret_dynamic=True` restores the old
   behaviour for comparison.
4. Stochastic retention.  Besides the deterministic ensemble-mean relaxation,
   each static cell can draw its own activation energy Ea_ij ~ N(Ea, sigma_Ea),
   frozen per chip, which yields cell-to-cell retention dispersion that grows
   with time.  This is a separate physical channel from static D2D variation.

All tensors are float64 on the GPU so that the quantisers see the same values as
the NumPy reference.
"""

import copy
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import fast_simulator as FS  # noqa: E402  (MNA solver, retention constants)

_KB_EV = 8.617333262145e-5
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float32 if os.environ.get("RF_DTYPE", "fp64") == "fp32" else torch.float64


# ───────────────────────────────────────────────────────────────────────────
# Configuration
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class EngCfg:
    # circuit / device (FAST paper Table 3 defaults, as in FastConfig)
    Vref: float = 0.3
    Gmin: float = 20e-6
    Gmax: float = 100e-6
    Csize: int = 64
    Rline: float = 1.0
    NB: int = 8                 # DAC and ADC bits (0 = ideal)
    nb_weight: int = 8          # signed conductance levels 2^nb (0 = faithful map)
    ir_drop: bool = False       # exact IR-drop on the static weight arrays
    afm_B: float = 1.0          # baseline current gain
    # D2D variation (sigma = Gmin * gamma)
    gamma: float = 0.0
    gamma_random: bool = False
    gamma_lo: float = 0.0
    gamma_hi: float = 0.3
    # stuck-at faults
    p_sa0: float = 0.0
    p_sa1: float = 0.0
    # retention (physics model of fast_simulator)
    ret_t: float = 0.0
    ret_T: float = 300.0
    ret_Ea: float = 1.2
    ret_tau0: float = 1.0e-12
    ret_beta: float = 0.5
    ret_sigma_Ea: float = 0.0   # >0: per-cell Ea ~ N(Ea, sigma), frozen per chip
    ret_dynamic: bool = False   # apply drift to the re-written K^T/V buffers too
    var_before_ret: bool = False  # programming variation at write time, then drift
                                  # (False: drift, then variation, as in the
                                  # reference simulator)
    # dynamic (attention) arrays
    dyn_var: bool = True        # write noise on every K^T/V write
    dyn_saf: bool = True        # frozen SAF map on the buffer arrays
    # mitigations (mitigated_simulator semantics)
    mit: bool = False
    redundancy: int = 1
    sens_remap: bool = True
    saf_zero_map: bool = True
    ret_compensate: bool = True
    ir_calibrate: bool = True
    afm_auto: bool = True
    afm_slope: float = 0.10

    def tag(self):
        return ",".join(f"{k}={v}" for k, v in asdict(self).items())


# ───────────────────────────────────────────────────────────────────────────
# Quantisers and digital operations (identical to the NumPy reference)
# ───────────────────────────────────────────────────────────────────────────

def uq(x, bits, ref):
    """fast_simulator._uniform_quantize with a broadcastable reference."""
    if bits is None or bits <= 0:
        return x
    half = (2 ** bits - 1) / 2.0
    xc = torch.maximum(torch.minimum(x, ref), -ref)
    return torch.round((xc / ref) * half) / half * ref


def adc_q(out, bits, dims):
    """Range-adaptive ADC: reference = max|out| over the crossbar call."""
    if bits is None or bits <= 0:
        return out
    ref = out.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
    return uq(out, bits, ref)


def wage_act(x):
    """WAGEQuantizer_f(x, 8, 8) forward: clamp to [-1+2^-7, 1-2^-7], 2^-7 grid,
    evaluated in float32 like the reference implementation."""
    y = x.to(torch.float32)
    d = 1.0 / 128.0
    y = torch.clamp(y, -1 + d, 1 - d)
    y = torch.round(y * 128.0) / 128.0
    return y.to(DT)


def layernorm(x, p):
    w, b, eps = p
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def softmax(x):
    z = x - x.amax(-1, keepdim=True)
    e = torch.exp(z)
    return e / (e.sum(-1, keepdim=True) + 1e-9)


def gelu_as(x):
    """GELU with the Abramowitz-Stegun erf of fast_simulator._erf_np."""
    z = x / math.sqrt(2.0)
    s = torch.sign(z)
    a = z.abs()
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * torch.exp(-a * a)
    return 0.5 * x * (1.0 + s * y)


# ───────────────────────────────────────────────────────────────────────────
# Device models on conductance tensors
# ───────────────────────────────────────────────────────────────────────────

def w_to_g(Wn, cfg):
    span = cfg.Gmax - cfg.Gmin
    Wc = Wn.clamp(-1.0, 1.0)
    if cfg.nb_weight and cfg.nb_weight > 0:     # finite levels, zero-aligned
        half = max(1, (2 ** int(cfg.nb_weight)) // 2)
        Wc = torch.round(Wc * half) / half
    mag = Wc.abs()
    Gp = torch.where(Wc > 0, mag * span + cfg.Gmin, torch.full_like(Wc, cfg.Gmin))
    Gn = torch.where(Wc < 0, mag * span + cfg.Gmin, torch.full_like(Wc, cfg.Gmin))
    return Gp, Gn


def tau_T(cfg, Ea=None):
    Ea = cfg.ret_Ea if Ea is None else Ea
    return cfg.ret_tau0 * math.exp(Ea / (_KB_EV * cfg.ret_T))


def mean_decay(cfg):
    if cfg.ret_t <= 0:
        return 1.0
    return math.exp(-((cfg.ret_t / tau_T(cfg)) ** cfg.ret_beta))


def retention(G, cfg, Ea_map=None):
    """Stretched-exponential relaxation toward Gmin.  Ea_map (same shape as G)
    gives per-cell activation energies for the stochastic channel."""
    if cfg.ret_t <= 0:
        return G
    if Ea_map is None:
        d = mean_decay(cfg)
        return cfg.Gmin + (G - cfg.Gmin) * d
    tau = cfg.ret_tau0 * torch.exp(Ea_map / (_KB_EV * cfg.ret_T))
    d = torch.exp(-((cfg.ret_t / tau) ** cfg.ret_beta))
    return cfg.Gmin + (G - cfg.Gmin) * d


def _tm_worker(args):
    """Process-pool worker: exact transfer matrix of one conductance array."""
    Gn, Rline, Csize = args
    import fast_simulator as _FS
    fc = _FS.FastConfig(Rline=Rline, Csize=Csize)
    fc.minres_threshold = 10 ** 9           # always sparse LU (exact)
    I_out, _, _ = _FS._solve_crossbar(Gn, np.eye(Gn.shape[0]), fc)   # (N, M)
    return I_out.T


_POOL = None


def _worker_init():
    """One BLAS thread per worker; otherwise every worker spawns a full thread
    pool for the dense triangular solves and the pool runs slower than serial."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def init_pool():
    """Fork the MNA worker pool.  Called at import time, before CUDA is
    initialised, so the children are plain CPU processes that share the parent's
    pages copy-on-write (SuperLU is single-threaded)."""
    global _POOL
    if _POOL is None and int(os.environ.get("RF_WORKERS", "10")) > 1:
        import multiprocessing as mp
        _POOL = mp.get_context("fork").Pool(int(os.environ.get("RF_WORKERS", "10")),
                                            initializer=_worker_init)
    return _POOL


def transfer_matrices(G_list, cfg):
    """Exact linear maps I = T^T V of the FAST resistive network for a list of
    conductance arrays, solved in parallel (sparse LU, M unit right-hand sides)."""
    if not G_list:
        return []
    args = [(G.detach().cpu().numpy().astype(np.float64), float(cfg.Rline), int(cfg.Csize))
            for G in G_list]
    pool = init_pool()
    Ts = pool.map(_tm_worker, args, chunksize=8) if pool else [_tm_worker(a) for a in args]
    return [torch.tensor(T, dtype=DT, device=DEV) for T in Ts]


def transfer_matrix(G, cfg):
    return transfer_matrices([G], cfg)[0]


# ───────────────────────────────────────────────────────────────────────────
# Chip construction
# ───────────────────────────────────────────────────────────────────────────

class StaticLayer:
    """One weight matrix (Din x Dout) tiled into Csize x Csize crossbar pairs.

    Construction draws every tile's conductances (variation, faults, retention)
    in a fixed order; `finalize()` then turns them into one stacked tensor of
    effective differential transfer matrices so that the forward pass is a
    single batched contraction per layer.  Row remapping is folded into the
    stacked matrix (a permutation of the contraction axis), which is exact
    because the DAC scale is the maximum over the whole input slice."""

    def __init__(self, W, cfg, gen, name):
        self.name = name
        self.tiles = []
        W = torch.as_tensor(W, dtype=DT, device=DEV)
        self.Din, self.Dout = W.shape
        C = cfg.Csize
        self.C = C
        self.nr = (self.Din + C - 1) // C
        self.nc = (self.Dout + C - 1) // C
        for r0 in range(0, self.Din, C):
            r1 = min(r0 + C, self.Din)
            for c0 in range(0, self.Dout, C):
                c1 = min(c0 + C, self.Dout)
                self.tiles.append(self._draw(W[r0:r1, c0:c1], r0, r1, c0, c1, cfg, gen))

    @staticmethod
    def _draw(Wt, r0, r1, c0, c1, cfg, gen):
        M = Wt.shape[0]
        perm = None
        if cfg.mit and cfg.sens_remap and cfg.ir_drop and M > 1:
            perm = torch.argsort(-torch.linalg.norm(Wt, dim=1))
            Wt = Wt[perm]
        wscale = max(float(Wt.abs().max()), 1e-12)
        Wn = Wt / wscale
        Gp0, Gn0 = w_to_g(Wn, cfg)
        R = max(1, int(cfg.redundancy)) if cfg.mit else 1
        Ea = None
        if cfg.ret_t > 0 and cfg.ret_sigma_Ea > 0:
            Ea = (cfg.ret_Ea + cfg.ret_sigma_Ea
                  * torch.randn(2, *Wn.shape, generator=gen, device=DEV, dtype=DT))
        out = []
        for pol, G0 in enumerate((Gp0, Gn0)):
            Ea_p = None if Ea is None else Ea[pol]
            if not cfg.var_before_ret:
                G0 = retention(G0, cfg, Ea_p)
            acc = torch.zeros_like(G0)
            for _ in range(R):
                G = _variation(G0, cfg, gen, None)
                if cfg.var_before_ret:
                    G = retention(G, cfg, Ea_p)
                G = _saf(G, Wn, cfg, gen, pol, None)
                acc = acc + G
            out.append(acc / R)
        return dict(r0=r0, r1=r1, c0=c0, c1=c1, perm=perm, wscale=wscale,
                    Gp=out[0], Gn=out[1], M=M)

    def arrays(self):
        return [a for t in self.tiles for a in (t["Gp"], t["Gn"])]

    def finalize(self, cfg, Ts=None):
        C, nr, nc = self.C, self.nr, self.nc
        Teff = torch.zeros(nr, nc, C, C, dtype=DT, device=DEV)
        coef = torch.zeros(nr, nc, dtype=DT, device=DEV)
        for i, t in enumerate(self.tiles):
            Gp, Gn, M = t["Gp"], t["Gn"], t["M"]
            if Ts is not None:
                Tp, Tn = Ts[2 * i], Ts[2 * i + 1]
            else:
                Tp, Tn = Gp, Gn
            Te = Tp - Tn
            gain = 1.0
            if cfg.mit:
                if cfg.ir_calibrate and cfg.ir_drop and cfg.Rline > 0:
                    probe = torch.full((M,), cfg.Vref, dtype=DT, device=DEV)
                    mna = float((probe @ Te).abs().sum())
                    ideal = float((probe @ (Gp - Gn)).abs().sum())
                    if mna > 1e-18:
                        gain *= float(np.clip(ideal / mna, 1.0, 4.0))
                else:
                    B = cfg.afm_B
                    if cfg.afm_auto and cfg.ir_drop and cfg.Rline > 0:
                        B = 1.0 + cfg.afm_slope * cfg.Rline
                    gain *= B
                if cfg.ret_compensate:
                    s = mean_decay(cfg)
                    if s > 1e-6:
                        gain /= s
            else:
                gain *= cfg.afm_B
            if t["perm"] is not None:          # fold the row remap into T
                Tu = torch.zeros_like(Te)
                Tu[t["perm"]] = Te
                Te = Tu
            r, c = t["r0"] // C, t["c0"] // C
            Teff[r, c, :Te.shape[0], :Te.shape[1]] = Te
            coef[r, c] = t["wscale"] * gain
        self.Teff, self.coef = Teff, coef
        self.tiles = None                      # free the conductance copies

    def __call__(self, x, cfg):
        """x: (rows, Din) -> (rows, Dout); one crossbar call per tile."""
        C, nr, nc = self.C, self.nr, self.nc
        Bt = x.shape[0]
        span = cfg.Gmax - cfg.Gmin
        if nr * C != self.Din:
            x = torch.nn.functional.pad(x, (0, nr * C - self.Din))
        xs = x.reshape(Bt, nr, C)
        vscale = xs.abs().amax(dim=(0, 2)).clamp(min=1e-12)          # (nr,)
        V = uq(xs / vscale[None, :, None] * cfg.Vref, cfg.NB,
               torch.tensor(cfg.Vref, dtype=DT, device=DEV))
        o = torch.einsum("brk,rckn->rcbn", V, self.Teff)              # (nr,nc,Bt,C)
        o = o * (vscale[:, None] * self.coef / (span * cfg.Vref))[:, :, None, None]
        o = adc_q(o, cfg.NB, dims=(2, 3))
        out = o.sum(0).permute(1, 0, 2).reshape(Bt, nc * C)
        return out[:, :self.Dout]


def _variation(G, cfg, gen, gmap):
    """D2D (static) or write (dynamic) noise.  gmap: frozen per-cell severity."""
    if cfg.gamma_random:
        if cfg.gamma_hi <= 0:
            return G
        if gmap is None:
            gmap = cfg.gamma_lo + (cfg.gamma_hi - cfg.gamma_lo) * torch.rand(
                G.shape, generator=gen, device=DEV, dtype=DT)
        noise = torch.randn(G.shape, generator=gen, device=DEV, dtype=DT)
        return (G + noise * (cfg.Gmin * gmap)).clamp(min=0.0)
    if cfg.gamma <= 0:
        return G
    noise = torch.randn(G.shape, generator=gen, device=DEV, dtype=DT)
    return (G + noise * (cfg.Gmin * cfg.gamma)).clamp(min=0.0)


def _saf(G, Wn, cfg, gen, pol, r):
    """Stuck-at faults; r (uniform draws, same shape as G) may be supplied to
    freeze the fault map.  Mitigated zero-weight mapping commits SA1 only on
    cells that are unused (wrong polarity) or hold a near-zero weight."""
    if cfg.p_sa0 <= 0 and cfg.p_sa1 <= 0:
        return G
    if r is None:
        r = torch.rand(G.shape, generator=gen, device=DEV, dtype=DT)
    sa0 = r < cfg.p_sa0
    sa1 = (r >= cfg.p_sa0) & (r < cfg.p_sa0 + cfg.p_sa1)
    G = torch.where(sa0, torch.full_like(G, cfg.Gmin), G)
    if cfg.mit and cfg.saf_zero_map:
        thr = 0.02 * Wn.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        zero = Wn.abs() <= thr
        unused = ((Wn <= 0) if pol == 0 else (Wn >= 0)) | zero
        sa1 = sa1 & unused
    return torch.where(sa1, torch.full_like(G, cfg.Gmax), G)


class DynamicArrays:
    """Frozen physical properties of the K^T (dk x N) and V (N x dk) buffers of
    every (block, head): SAF maps (one per redundancy replica) and per-cell
    variation severity."""

    def __init__(self, depth, heads, dk, N, cfg, gen):
        R = max(1, int(cfg.redundancy)) if cfg.mit else 1
        self.R = R
        self.saf = {}
        self.gmap = {}
        for b in range(depth):
            for which, shape in (("k", (dk, N)), ("v", (N, dk))):
                if cfg.dyn_saf and (cfg.p_sa0 > 0 or cfg.p_sa1 > 0):
                    self.saf[(b, which)] = torch.rand(
                        (R, 2, heads) + shape, generator=gen, device=DEV, dtype=DT)
                if cfg.gamma_random:
                    self.gmap[(b, which)] = cfg.gamma_lo + (
                        cfg.gamma_hi - cfg.gamma_lo) * torch.rand(
                        (R, 2, heads) + shape, generator=gen, device=DEV, dtype=DT)


def dyn_vmm(x, W, cfg, gen, dyn, key):
    """Batched dynamic crossbar VMM.  x: (S,H,Bx,M), W: (S,H,M,N).
    One crossbar call per (sample, head), exactly as in the reference loop."""
    span = cfg.Gmax - cfg.Gmin
    wscale = W.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    vscale = x.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    Wn = W / wscale
    V = uq((x / vscale) * cfg.Vref, cfg.NB,
           torch.tensor(cfg.Vref, dtype=DT, device=DEV))
    Gp0, Gn0 = w_to_g(Wn, cfg)
    acc_p = torch.zeros_like(Gp0)
    acc_n = torch.zeros_like(Gn0)
    for rr in range(dyn.R):
        for pol, (G0, acc) in enumerate(((Gp0, acc_p), (Gn0, acc_n))):
            G = retention(G0, cfg) if cfg.ret_dynamic else G0
            if cfg.dyn_var:
                gm = dyn.gmap.get(key)
                gm = None if gm is None else gm[rr, pol].unsqueeze(0)
                if cfg.gamma_random:
                    if cfg.gamma_hi > 0:
                        noise = torch.randn(G.shape, generator=gen, device=DEV, dtype=DT)
                        G = (G + noise * (cfg.Gmin * gm)).clamp(min=0.0)
                elif cfg.gamma > 0:
                    noise = torch.randn(G.shape, generator=gen, device=DEV, dtype=DT)
                    G = (G + noise * (cfg.Gmin * cfg.gamma)).clamp(min=0.0)
            m = dyn.saf.get(key)
            if m is not None:
                G = _saf(G, Wn, cfg, gen, pol, m[rr, pol].unsqueeze(0))
            acc += G
    Gp, Gn = acc_p / dyn.R, acc_n / dyn.R
    o = (V @ (Gp - Gn)) / (span * cfg.Vref) * vscale * wscale
    gain = cfg.afm_B
    if cfg.mit and cfg.ret_compensate and cfg.ret_dynamic:
        s = mean_decay(cfg)
        if s > 1e-6:
            gain = gain / s
    o = o * gain
    return adc_q(o, cfg.NB, dims=(-2, -1))


# ───────────────────────────────────────────────────────────────────────────
# Model
# ───────────────────────────────────────────────────────────────────────────

_P_CACHE = {}


def load_params(model_path=None):
    """Deployed (quantised) parameters, extracted exactly as inference_fast does."""
    import inference_fast as IF
    mp = model_path or IF.find_checkpoint()
    if mp in _P_CACHE:
        return _P_CACHE[mp]
    _, P = IF.load_vit(mp)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=DT, device=DEV)
    ln = lambda p: (t(p[0]), t(p[1]), float(p[2]))
    Q = dict(path=mp, patch_W=P["patch_W"], head_W=P["head_W"],
             patch_ln=ln(P["patch_ln"]), ln_out=ln(P["ln_out"]),
             pos_embed=t(P["pos_embed"]), patch_size=P["patch_size"],
             d_model=P["d_model"], seq_len=P["seq_len"], depth=P["depth"],
             num_heads=P["num_heads"], blocks=[])
    for b in P["blocks"]:
        Q["blocks"].append(dict(
            ln1=ln(b["ln1"]), ln2=ln(b["ln2"]), Wq=b["Wq"], Wk=b["Wk"], Wv=b["Wv"],
            Wo=b["Wo"], fc1=b["fc1"], fc2=b["fc2"], scale=b["scale"],
            num_heads=b["num_heads"], head_dim=b["head_dim"]))
    _P_CACHE[mp] = Q
    return Q


class Chip:
    """One fabricated-chip instance: frozen static arrays + buffer properties."""

    def __init__(self, P, cfg, seed):
        self.cfg = cfg
        self.seed = seed
        self.gen = torch.Generator(device=DEV)
        self.gen.manual_seed(int(seed))
        g = self.gen
        self.patch = StaticLayer(P["patch_W"], cfg, g, "patch")
        self.blocks = []
        for i, b in enumerate(P["blocks"]):
            self.blocks.append({k: StaticLayer(b[k], cfg, g, f"{k}{i}")
                                for k in ("Wq", "Wk", "Wv", "Wo", "fc1", "fc2")})
        self.head = StaticLayer(P["head_W"], cfg, g, "head")
        layers = [self.patch] + [L for b in self.blocks for L in b.values()] + [self.head]
        if cfg.ir_drop:
            Ts = transfer_matrices([a for L in layers for a in L.arrays()], cfg)
            k = 0
            for L in layers:
                n = 2 * len(L.tiles)
                L.finalize(cfg, Ts[k:k + n])
                k += n
        else:
            for L in layers:
                L.finalize(cfg)
        b0 = P["blocks"][0]
        self.dyn = DynamicArrays(P["depth"], b0["num_heads"], b0["head_dim"],
                                 P["seq_len"], cfg, g)
        # separate stream for per-write noise so that the static draws do not
        # depend on the number of images evaluated
        self.wgen = torch.Generator(device=DEV)
        self.wgen.manual_seed(int(seed) * 1000003 + 17)

    def forward(self, imgs, P):
        cfg = self.cfg
        B = imgs.shape[0]
        N, D = P["seq_len"], P["d_model"]
        p = P["patch_size"]
        C = imgs.shape[1]
        x = imgs.reshape(B, C, 32 // p, p, 32 // p, p).permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(B * N, C * p * p)
        emb = wage_act(self.patch(x, cfg)).reshape(B, N, D)
        tok = layernorm(emb, P["patch_ln"]) + P["pos_embed"]
        for i, blk in enumerate(P["blocks"]):
            L = self.blocks[i]
            H, hd = blk["num_heads"], blk["head_dim"]
            h = layernorm(tok, blk["ln1"]).reshape(B * N, D)
            q = wage_act(L["Wq"](h, cfg)).reshape(B, N, H, hd).permute(0, 2, 1, 3)
            k = wage_act(L["Wk"](h, cfg)).reshape(B, N, H, hd).permute(0, 2, 1, 3)
            v = wage_act(L["Wv"](h, cfg)).reshape(B, N, H, hd).permute(0, 2, 1, 3)
            logits = dyn_vmm(q, k.transpose(-2, -1), cfg, self.wgen, self.dyn,
                             (i, "k")) / blk["scale"]
            logits = adc_q(logits, cfg.NB, dims=(-2, -1))
            aw = softmax(logits)
            ctx = dyn_vmm(aw, v, cfg, self.wgen, self.dyn, (i, "v"))
            ctx = ctx.permute(0, 2, 1, 3).reshape(B * N, D)
            tok = tok + wage_act(L["Wo"](ctx, cfg)).reshape(B, N, D)
            h = layernorm(tok, blk["ln2"]).reshape(B * N, D)
            hid = gelu_as(wage_act(L["fc1"](h, cfg)))
            tok = tok + wage_act(L["fc2"](hid, cfg)).reshape(B, N, D)
        tok = layernorm(tok, P["ln_out"])
        return self.head(tok.mean(dim=1), cfg)


# ───────────────────────────────────────────────────────────────────────────
# Data and evaluation
# ───────────────────────────────────────────────────────────────────────────

_DATA = {}


def test_set(n=10000):
    """CIFAR-10 test images with the training normalisation, in loader order."""
    if "all" not in _DATA:
        from torchvision import datasets, transforms
        tf = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
        ds = datasets.CIFAR10(root="/tmp/public_dataset/pytorch", train=False,
                              download=False, transform=tf)
        xs = torch.stack([ds[i][0] for i in range(len(ds))]).to(DT)
        ys = torch.tensor([ds[i][1] for i in range(len(ds))])
        _DATA["all"] = (xs, ys)
    xs, ys = _DATA["all"]
    return xs[:n], ys[:n]


@torch.no_grad()
def evaluate(cfg, seeds=(0,), n=10000, batch=100, P=None, return_preds=False):
    """Accuracy of each chip seed on the first n test images.  Returns a dict
    with per-seed accuracies, the pooled correct count and timing."""
    P = P or load_params()
    xs, ys = test_set(n)
    res = dict(cfg=asdict(cfg), n=n, seeds=list(seeds), acc=[], correct=[])
    preds_all = []
    t0 = time.time()
    for s in seeds:
        chip = Chip(P, cfg, s)
        correct = 0
        preds = []
        for i in range(0, n, batch):
            xb = xs[i:i + batch].to(DEV)
            logits = chip.forward(xb, P)
            pr = logits.argmax(1).cpu()
            preds.append(pr)
            correct += int((pr == ys[i:i + batch]).sum())
        res["acc"].append(100.0 * correct / n)
        res["correct"].append(correct)
        if return_preds:
            preds_all.append(torch.cat(preds).numpy())
        del chip
    res["time_s"] = time.time() - t0
    res["mean"] = float(np.mean(res["acc"]))
    res["std"] = float(np.std(res["acc"], ddof=1)) if len(seeds) > 1 else 0.0
    lo, hi = wilson(sum(res["correct"]), n * len(seeds))
    res["wilson_lo"], res["wilson_hi"] = 100 * lo, 100 * hi
    if len(seeds) > 1:
        tcrit = t_crit(len(seeds) - 1)
        half = tcrit * res["std"] / math.sqrt(len(seeds))
        res["ci_seed_lo"], res["ci_seed_hi"] = res["mean"] - half, res["mean"] + half
    if return_preds:
        res["preds"] = preds_all
    return res


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def t_crit(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, df))


# ───────────────────────────────────────────────────────────────────────────
# Self-test against the NumPy reference
# ───────────────────────────────────────────────────────────────────────────

def selftest(n_img=200):
    import inference_fast as IF
    torch.manual_seed(0)
    # (1) transfer matrix == per-token MNA on a random tile
    rng = np.random.default_rng(3)
    W = rng.standard_normal((64, 64))
    x = rng.standard_normal((50, 64))
    fc = FS.FastConfig(Rline=5.0, NB=0)
    ref = FS.crossbar_vmm(x, W, fc, np.random.default_rng(0))
    cfg = EngCfg(Rline=5.0, NB=0, ir_drop=True, nb_weight=0)
    lay = StaticLayer(W, cfg, torch.Generator(device=DEV), "t")
    lay.finalize(cfg, transfer_matrices(lay.arrays(), cfg))
    got = lay(torch.tensor(x, dtype=DT, device=DEV), cfg).cpu().numpy()
    rel = np.abs(got - ref).max() / np.abs(ref).max()
    print(f"[1] transfer-matrix vs per-token MNA (Rline=5): rel err {rel:.2e}")
    # (2) full network, ideal arrays, 8-bit AD/DA: prediction agreement
    P = load_params()
    xs, ys = test_set(n_img)
    fcfg = FS.FastConfig(ir_drop=False, NB=8, nb_weight=8)
    _, Pn = IF.load_vit(P["path"])
    ref_pred = []
    for i in range(0, n_img, 100):
        lg = IF.fast_forward(xs[i:i + 100].numpy(), Pn, fcfg,
                             np.random.default_rng(0))
        ref_pred.append(lg.argmax(1))
    ref_pred = np.concatenate(ref_pred)
    r = evaluate(EngCfg(ir_drop=False, NB=8, nb_weight=8), seeds=(0,), n=n_img, P=P,
                 return_preds=True)
    agree = (r["preds"][0] == ref_pred).mean() * 100
    print(f"[2] ideal network: engine {r['acc'][0]:.2f}% | reference "
          f"{(ref_pred == ys.numpy()).mean() * 100:.2f}% | prediction agreement "
          f"{agree:.2f}%")
    return rel, agree


if __name__ == "__main__":
    selftest()


# fork the MNA workers now, before any CUDA context exists in this process
if os.environ.get("RF_NO_POOL") is None:
    try:
        import torch as _t
        if not _t.cuda.is_initialized():
            init_pool()
    except Exception:
        pass
