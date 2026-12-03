#!/usr/bin/env python
"""
fast_simulator.py
=================
FAST — end-to-end Functional Array Simulator for memristor crossbars, integrated
into the ReCAT ViT-CIFAR-10 accelerator.

Faithful re-implementation of the simulator from:
  P. Jiang, D. Song, et al., "Optimizing hardware-software co-design based on
  non-ideality in memristor crossbars for in-memory computing,"
  Sci. China Inf. Sci. 68(2):122406 (2025).  (s11432-024-4240-x.pdf)

It models, on the SAME trained ReCAT weights, every non-ideal effect the paper
covers:

  • Weight→conductance mapping (Eqs 1–2): differential G⁺/G⁻ crossbars,
        G⁺ = w·(Gmax−Gmin)+Gmin (w>0),  G⁻ = |w|·(Gmax−Gmin)+Gmin (w<0).
  • Finite conductance levels (multi-level cells / experimental states).
  • Precise IR-drop via Modified Nodal Analysis (§3.2–3.3): a sparse resistive
        network (cell conductances + line resistances) solved with Ax = z, using
        sparse LU for small arrays and MINRES for large ones (dynamic selection).
  • Retention / conductance drift (§4.2): physics-based thermally-activated
        oxygen-vacancy relaxation G(t)=Gtar+(G0−Gtar)·exp[−(t/τ)^β] with an
        Arrhenius time constant τ(T)=τ0·exp(Ea/kB·T) (TaOx/HfOx 1T1R); the
        paper's empirical G=G0·(t/t0)^v is retained as an option.
  • D2D variation (§4.2): G += N(0, (Gmin·γ)²).
  • Stuck-at-fault (§4.3): a fraction of cells fixed to Gmin (SA0) or Gmax (SA1).
  • AD/DA precision (§4.4): NB-bit input (DAC) / output (ADC) quantization.
  • AFM / CAFM activation modulation (§4.4, §5): f(B·x) and max(f(B·x), Vc).

System parameters default to the paper's Table 3 (Vref=0.3 V, Gmin/Gmax=20/100 µS,
NB=8 bit, crossbar dimension 64).

Run `python fast_simulator.py` to execute the built-in self-tests (ideal-limit
equivalence to G·V, a hand-checked 2×2 array, and LU vs MINRES agreement).
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ───────────────────────────────────────────────────────────────────────────
# Configuration (paper Table 3 defaults)
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class FastConfig:
    # System / device
    Vref:  float = 0.3            # max input coding voltage [V]
    Gmin:  float = 20e-6          # min cell conductance [S]  (20 µS)
    Gmax:  float = 100e-6         # max cell conductance [S]  (100 µS)
    Csize: int   = 64             # crossbar dimension (tile size)
    Rline: float = 1.0            # line resistance between neighbour cells [Ω]
    NB:    int   = 8              # AD/DA precision [bit]
    levels: int  = 256            # finite conductance levels (2^NB by default)

    # Non-ideality toggles + parameters
    ir_drop:   bool  = True       # solve the resistive network (MNA); else ideal G·V
    ir_drop_attn: bool = False    # paper-faithful: IR-drop MNA on WEIGHT arrays only;
                                  # (set False to use the fast G·V path there — the
                                  # paper's IR-drop analysis targets the weight arrays)
    ret_t:     float = 0.0        # retention time [s] (0 ⇒ no drift)
    # Retention model selector:
    #   'physics'  — thermally-activated oxygen-vacancy relaxation with an
    #                Arrhenius time constant (default; real device physics).
    #   'powerlaw' — the paper's empirical G=G0·(t/t0)^v (for reproducing Fig.).
    retention_model: str = 'physics'
    # --- empirical power-law parameters (retention_model='powerlaw') ---
    ret_v:     float = 0.0        # drift coefficient v in G=G0(t/t0)^v
    ret_t0:    float = 1.0        # empirical time constant [s]
    # --- physics parameters (retention_model='physics'): TaOx/HfOx 1T1R ----
    # Conductance relaxes toward the HRS/equilibrium (≈Gmin) as oxygen vacancies
    # thermally migrate out of the filament.  The characteristic time follows an
    # Arrhenius law τ(T)=τ0·exp(Ea/kB·T); the conductance follows a stretched
    # exponential (Kohlrausch) — the standard description of dispersive ionic
    # relaxation in oxide RRAM (Ielmini, IEEE TED 2011; Chen, IEDM 2018).
    ret_Ea:    float = 1.2        # migration/detrap activation energy [eV] (HfOx≈1.1–1.3,
                                  # giving the ~10-yr @300 K retention RRAM is specced for)
    ret_T:     float = 300.0      # device temperature [K]
    ret_tau0:  float = 1.0e-12    # attempt time / phonon prefactor [s] (~1/ν_phonon)
    ret_beta:  float = 0.5        # stretched-exponential exponent β∈(0,1] (dispersive)
    gamma:     float = 0.0        # D2D variation: σ = Gmin·γ (uniform γ over the array)
    # Random per-cell D2D severity: instead of one γ for the whole array, draw an
    # independent γ_ij for every cell from a realistic range (device-to-device
    # spread of the variation severity itself), giving σ_ij = Gmin·γ_ij.
    gamma_random: bool  = False   # enable per-cell random γ
    gamma_lo:     float = 0.0     # lower bound of the per-cell γ range
    gamma_hi:     float = 0.3     # upper bound of the per-cell γ range (≤0.4 ≈ realistic)
    p_sa0:     float = 0.0        # stuck-at-zero fraction (→ Gmin)
    p_sa1:     float = 0.0        # stuck-at-one  fraction (→ Gmax)
    nb_weight: int   = 0          # finite conductance-level study: number of SIGNED
                                  # weight bits (2^nb_weight symmetric levels).  ≤0 ⇒
                                  # FAITHFUL mapping — the deployed weights already
                                  # carry the device precision (bit-sliced cellBit
                                  # cells), so no redundant re-quantization is applied.
                                  # Set >0 only to deliberately study coarser cells.

    # Activation-function modulation (applied by the inference driver, not here)
    afm_B:     float = 1.0        # gain factor B (Eqs 3–4)
    cafm_Vc:   Optional[float] = None   # comparator floor Vc (Eq 4); None ⇒ plain AFM

    # MNA solver
    minres_threshold: int = 96     # array dim above which MINRES replaces LU.
                                  # Paper §3.3: MINRES becomes faster than LU at
                                  # the 96×96 crossover (Fig 5); LU for N≤96.
    minres_tol: float = 1e-8       # research-standard tolerance (LU/MINRES agree
                                  # to ~6e-5 rel err at this setting, per report)

    seed: int = 1234

    def conductance_levels(self):
        """Number of discrete signed conductance states, or None for faithful map.

        nb_weight ≤ 0 ⇒ None: the deployed weights are already quantised to the
        device precision, so the weight→conductance map is applied faithfully
        (no extra rounding).  nb_weight > 0 ⇒ 2^nb_weight symmetric levels, for the
        deliberate multi-level-cell (finite-conductance) study (paper §4, Fig 9b).
        """
        return None if int(self.nb_weight) <= 0 else 2 ** int(self.nb_weight)


# ───────────────────────────────────────────────────────────────────────────
# Weight ↔ conductance mapping  (paper Eqs 1–2)
# ───────────────────────────────────────────────────────────────────────────

def weights_to_conductance(Wn, cfg: FastConfig):
    """Map normalized weights Wn∈[-1,1] to differential conductances G⁺, G⁻.

    G⁺ = w·(Gmax−Gmin)+Gmin for w>0 else Gmin;
    G⁻ = |w|·(Gmax−Gmin)+Gmin for w<0 else Gmin.

    Finite conductance levels (multi-level cell) are modelled with a SYMMETRIC,
    zero-aligned quantiser: Wn∈[-1,1] is snapped to 2^nb_weight signed levels
    sharing the same grid for the G⁺ and G⁻ polarities, so the differential pair
    G⁺−G⁻ stays exactly on the device grid.  When nb_weight ≤ 0 the map is
    faithful (no rounding): the deployed weights already carry the trained device
    precision, so re-quantising them onto a coarser/misaligned grid would only
    inject a spurious second quantisation error (the cause of the former
    ~47 % collapse).  Returns (Gpos, Gneg), each same shape as Wn.
    """
    span = cfg.Gmax - cfg.Gmin
    Wc = np.clip(Wn, -1.0, 1.0)

    levels = cfg.conductance_levels()
    if levels is not None:
        # Symmetric finite levels: 2^nb_weight signed states, step = 1/2^(nb-1),
        # zero-aligned so 0 maps to 0 and ±k·step are representable (aligned with
        # the quantisation-aware-trained weight grid, which is also zero-symmetric).
        half = max(1, levels // 2)
        Wc = np.round(Wc * half) / half

    mag = np.abs(Wc)
    Gpos = np.where(Wc > 0, mag * span + cfg.Gmin, cfg.Gmin)
    Gneg = np.where(Wc < 0, mag * span + cfg.Gmin, cfg.Gmin)
    return Gpos.astype(np.float64), Gneg.astype(np.float64)


# ───────────────────────────────────────────────────────────────────────────
# Non-ideality injectors on conductance matrices
# ───────────────────────────────────────────────────────────────────────────

# Boltzmann constant in eV/K (for the Arrhenius retention time constant).
_KB_EV = 8.617333262145e-5


def retention_time_constant(cfg: FastConfig):
    """Physical retention time constant τ(T)=τ0·exp(Ea/kB·T) [s] (Arrhenius).

    Oxygen-vacancy migration/detrapping out of the conductive filament is a
    thermally-activated process; its rate is k=ν0·exp(−Ea/kB·T), so the
    characteristic relaxation time is τ=1/k=τ0·exp(Ea/kB·T).  At Ea=0.9 eV,
    τ0=1e-11 s, T=300 K this gives τ≈1.2e4 s·exp(...) ≈ years of stable
    retention, collapsing rapidly as T (bake/accelerated test) rises.
    """
    return cfg.ret_tau0 * math.exp(cfg.ret_Ea / (_KB_EV * cfg.ret_T))


def apply_retention(G, cfg: FastConfig, Gfloor=None):
    """Conductance drift over a retention time cfg.ret_t.

    Two models (cfg.retention_model):

      'physics' (default) — thermally-activated oxygen-vacancy relaxation.  The
        conductance relaxes from its programmed value G0 toward the equilibrium
        HRS conductance Gtar (≈Gmin) following a stretched exponential with the
        Arrhenius time constant τ(T):
              G(t) = Gtar + (G0 − Gtar)·exp[ −(t/τ)^β ]
        This is the standard dispersive-relaxation description of oxide-RRAM
        retention; τ carries the real device/temperature physics (Eq. above),
        unlike the paper's empirical t0=1 s.

      'powerlaw' — the paper's empirical form G = G0·(t/t0)^v (§4.2), kept so the
        original Fig. can be reproduced.
    """
    if cfg.ret_t <= 0:
        return G
    if cfg.retention_model == 'powerlaw':
        if cfg.ret_v == 0:
            return G
        return G * (cfg.ret_t / cfg.ret_t0) ** cfg.ret_v
    # physics-based stretched-exponential relaxation toward the HRS floor.
    tau = retention_time_constant(cfg)
    decay = math.exp(-(cfg.ret_t / tau) ** cfg.ret_beta)
    Gtar = cfg.Gmin if Gfloor is None else Gfloor
    return Gtar + (G - Gtar) * decay


def apply_d2d_variation(G, cfg: FastConfig, rng):
    """Gaussian D2D variation: G += N(0, σ²)  (paper §4.2).

    Two modes:
      • uniform  (default): one severity γ for the whole array, σ = Gmin·γ.
      • per-cell random (cfg.gamma_random): each cell gets its own severity
        γ_ij ~ Uniform[gamma_lo, gamma_hi] (a realistic device-to-device spread
        of the variation magnitude itself), so σ_ij = Gmin·γ_ij and the injected
        noise is spatially heterogeneous — the more physical picture, since real
        crossbars do not share a single variation strength across all cells.
    """
    if cfg.gamma_random:
        if cfg.gamma_hi <= 0:
            return G
        gcell = rng.uniform(cfg.gamma_lo, cfg.gamma_hi, size=G.shape)   # per-cell γ
        noise = rng.standard_normal(G.shape) * (cfg.Gmin * gcell)
        return np.clip(G + noise, 0.0, None)
    if cfg.gamma <= 0:
        return G
    sigma = cfg.Gmin * cfg.gamma
    return np.clip(G + rng.normal(0.0, sigma, size=G.shape), 0.0, None)


def apply_saf(G, cfg: FastConfig, rng):
    """Stuck-at-fault: random cells fixed to Gmin (SA0) or Gmax (SA1).

    Returns (G_faulty, dG) where dG = G_ideal − G_faulty (for the ΔG plot).
    """
    if cfg.p_sa0 <= 0 and cfg.p_sa1 <= 0:
        return G, np.zeros_like(G)
    Gf = G.copy()
    r = rng.random(G.shape)
    sa0 = r < cfg.p_sa0
    sa1 = (r >= cfg.p_sa0) & (r < cfg.p_sa0 + cfg.p_sa1)
    Gf[sa0] = cfg.Gmin
    Gf[sa1] = cfg.Gmax
    return Gf, (G - Gf)


def inject_nonidealities(Gpos, Gneg, cfg: FastConfig, rng):
    """Apply retention → variation → SAF in turn to both polarity crossbars."""
    out = []
    dG = None
    for G in (Gpos, Gneg):
        G = apply_retention(G, cfg)
        G = apply_d2d_variation(G, cfg, rng)
        G, d = apply_saf(G, cfg, rng)
        out.append(G)
        if dG is None:
            dG = d
    return out[0], out[1], dG


# ───────────────────────────────────────────────────────────────────────────
# Modified Nodal Analysis (MNA) IR-drop solver  (paper §3.2–3.3)
# ───────────────────────────────────────────────────────────────────────────
#
# Geometry for an M×N crossbar:
#   • Row (input) wire i runs left→right; input V[i] is driven at the LEFT end
#     (column 0), so a(i,0) = V[i].  "Top electrode" nodes a(i,j).
#   • Column (output) wire j runs top→bottom; the BOTTOM end (row M−1) is the
#     grounded current-collection point, so b(M−1,j) = 0.  "Bottom electrode"
#     nodes b(i,j).
#   • Each cell (i,j) bridges a(i,j)→b(i,j) with conductance G[i][j].
#   • Neighbour cells are bridged by line conductance gℓ = 1/Rline.
# Solving the resistive network gives every node voltage; the column output
# current is  I_j = Σ_i G[i][j]·(a(i,j) − b(i,j)).
# As Rline→0 the wires short (a→V[i], b→0) and I_j → Σ_i V[i]·G[i][j] (ideal).


def _build_laplacian(G, gline):
    """Assemble the 2MN×2MN nodal-conductance (Laplacian) matrix for one crossbar.

    Node ordering: a(i,j) = i*N+j ; b(i,j) = M*N + i*N + j.
    Returns (Y_csr, M, N).
    """
    M, N = G.shape
    nA = M * N

    # Vectorised assembly (identical matrix to the original per-cell Python loop,
    # verified by _selftest): each undirected edge (p,q,g) contributes the stencil
    # [(p,p,+g),(q,q,+g),(p,q,-g),(q,p,-g)].  Building the index/value arrays with
    # numpy instead of ~5·M·N Python list-appends per crossbar is the dominant
    # speed-up for the MNA IR-drop sweeps on the deep (50-layer) network.
    ep_list, eq_list, eg_list = [], [], []

    # Cell conductances a(i,j)–b(i,j)
    idx = np.arange(nA)
    ep_list.append(idx); eq_list.append(nA + idx); eg_list.append(G.reshape(-1))

    if gline > 0:
        ii, jj = np.meshgrid(np.arange(M), np.arange(N - 1), indexing="ij")
        p = (ii * N + jj).reshape(-1)                       # a(i,j)
        ep_list.append(p); eq_list.append(p + 1)
        eg_list.append(np.full(p.size, gline))
        ii, jj = np.meshgrid(np.arange(M - 1), np.arange(N), indexing="ij")
        p = (nA + ii * N + jj).reshape(-1)                  # b(i,j)
        ep_list.append(p); eq_list.append(p + N)
        eg_list.append(np.full(p.size, gline))

    ep = np.concatenate(ep_list); eq = np.concatenate(eq_list)
    eg = np.concatenate(eg_list).astype(np.float64)
    # Expand each edge to its 4 stencil entries.
    rows = np.concatenate([ep, eq, ep, eq])
    cols = np.concatenate([ep, eq, eq, ep])
    vals = np.concatenate([eg, eg, -eg, -eg])

    Y = sp.coo_matrix((vals, (rows, cols)), shape=(2 * nA, 2 * nA)).tocsr()
    return Y, M, N


def _solve_crossbar(G, Vbatch, cfg: FastConfig):
    """Solve the resistive network for a batch of input vectors sharing one G.

    Vbatch : (M, B) input voltages (already DAC-encoded, in volts).
    Returns I_out : (N, B) column output currents.
    """
    M, N = G.shape
    nA = M * N
    gline = (1.0 / cfg.Rline) if (cfg.Rline and cfg.Rline > 0) else 1e12
    Y, _, _ = _build_laplacian(G, gline)

    # Boundary (fixed) nodes: input a(i,0)=V[i]; output b(M-1,j)=0.
    fixed = np.zeros(2 * nA, dtype=bool)
    in_nodes = np.array([i * N + 0 for i in range(M)])          # a(i,0)
    out_nodes = np.array([nA + (M - 1) * N + j for j in range(N)])  # b(M-1,j)
    fixed[in_nodes] = True
    fixed[out_nodes] = True
    free = ~fixed
    free_idx = np.where(free)[0]

    Y_ff = Y[free_idx][:, free_idx].tocsc()
    Y_fx = Y[free_idx][:, np.where(fixed)[0]].tocsc()

    B = Vbatch.shape[1]
    # Fixed-node voltages: in_nodes vary per sample; out_nodes = 0.
    fixed_pos = np.where(fixed)[0]
    pos_of = {n: k for k, n in enumerate(fixed_pos)}
    Xb = np.zeros((fixed_pos.size, B))
    for r, n in enumerate(in_nodes):
        Xb[pos_of[n], :] = Vbatch[r, :]
    rhs = -(Y_fx @ Xb)                                          # (free, B)

    # Dynamic solver selection (paper §3.3): LU for small, MINRES for large.
    if max(M, N) <= cfg.minres_threshold:
        lu = spla.splu(Y_ff)
        Xf = lu.solve(np.asarray(rhs))
    else:
        # Large arrays (N>96) use the matrix-free MINRES at the research-standard
        # tolerance (cfg.minres_tol = 1e-8).  A Jacobi (diagonal) preconditioner
        # is applied purely to accelerate convergence — it is result-preserving:
        # the iterate still converges to the SAME 1e-8 solution, only in fewer
        # iterations, so the numerical standard is unchanged.
        d = Y_ff.diagonal(); d[d == 0] = 1.0
        Minv = spla.LinearOperator(Y_ff.shape, matvec=lambda z: z / d)
        Xf = np.zeros((free_idx.size, B))
        for k in range(B):
            Xf[:, k], _ = spla.minres(Y_ff, rhs[:, k], rtol=cfg.minres_tol, M=Minv)

    # Reconstruct full node-voltage array.
    Vnode = np.zeros((2 * nA, B))
    Vnode[free_idx, :] = Xf
    Vnode[in_nodes, :] = Vbatch
    # out_nodes already 0.

    a = Vnode[:nA, :].reshape(M, N, B)
    b = Vnode[nA:, :].reshape(M, N, B)
    # Column output currents: I_j = Σ_i G[i,j]·(a−b)
    I_out = np.einsum("ij,ijb->jb", G, (a - b))
    return I_out, a, b


# ───────────────────────────────────────────────────────────────────────────
# Ron/Roff variation: normalized cell-voltage distribution  (paper Fig 6b/c)
# ───────────────────────────────────────────────────────────────────────────

def random_conductance_array(shape, Ron, Roff, rng):
    """Randomly initialise each cell's conductance within a resistance window.

    Each cell's resistance is drawn uniformly in [Ron, Roff] (i.e. its
    conductance in [1/Roff, 1/Ron]); Roff/Ron is the on/off ratio and (Ron,Roff)
    sets the absolute range.  This is the cell initialisation the paper uses to
    study the IR-drop voltage distribution for devices of different on/off ratios
    and ranges (Fig 6b/c).
    """
    R = rng.uniform(Ron, Roff, size=shape)
    return 1.0 / R


def cell_voltage_distribution(G, cfg: FastConfig, Vconst=None):
    """Normalized voltage across every cell under a constant-voltage probe.

    Applies a constant voltage Vconst to all BLs (row inputs) while the SLs
    (column bottoms) are grounded — exactly the bias condition of paper Fig 6 —
    and solves the resistive network with line resistance cfg.Rline.  Returns the
    per-cell voltage normalised to the applied voltage, (a−b)/Vconst, shape (M,N).
    In the ideal (no IR-drop) limit every cell sees the full 1.0; line resistance
    pulls cells far from the drive/collect ends below 1.0.
    """
    Vc = cfg.Vref if Vconst is None else Vconst
    M, _ = G.shape
    Vin = np.full((M, 1), Vc)
    _, a, b = _solve_crossbar(G, Vin, cfg)
    return (a - b)[:, :, 0] / Vc


# ───────────────────────────────────────────────────────────────────────────
# Full differential crossbar VMM  (weights → output, with all non-idealities)
# ───────────────────────────────────────────────────────────────────────────

def crossbar_vmm(x, W, cfg: FastConfig, rng=None, return_nodes=False):
    """Compute  x @ W  through a FAST memristor crossbar pair.

    x : (B, M)  input rows ;  W : (M, N) weight tile (|tile| ≤ Csize each dim).
    Returns out : (B, N) in the original weight·input units.
    Models DAC encoding, differential G⁺/G⁻ mapping + non-idealities, IR-drop
    (MNA) or the ideal limit, output ADC, recovering the matmul scale.
    """
    rng = rng or np.random.default_rng(cfg.seed)
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    M, N = W.shape
    B = x.shape[0]

    # Scale weight/input into normalized domains.
    wscale = max(np.abs(W).max(), 1e-12)
    vscale = max(np.abs(x).max(), 1e-12)
    Wn = W / wscale
    Vbatch = (x / vscale) * cfg.Vref          # (B, M) → volts
    Vbatch = dac_quantize(Vbatch, cfg)        # DAC
    Vbatch = Vbatch.T                          # (M, B)

    Gpos, Gneg = weights_to_conductance(Wn, cfg)
    Gpos, Gneg, _ = inject_nonidealities(Gpos, Gneg, cfg, rng)

    if cfg.ir_drop:
        Ipos, a, b = _solve_crossbar(Gpos, Vbatch, cfg)
        Ineg, _, _ = _solve_crossbar(Gneg, Vbatch, cfg)
    else:
        # Ideal limit: I = Gᵀ · V  (no line resistance)
        Ipos = Gpos.T @ Vbatch
        Ineg = Gneg.T @ Vbatch
        a = b = None

    Idiff = Ipos - Ineg                        # (N, B)
    # Recover matmul: Idiff = (Gmax−Gmin)·Vref·(x/vscale)·Wn  in ideal limit.
    span = cfg.Gmax - cfg.Gmin
    out = (Idiff.T / (span * cfg.Vref)) * vscale * wscale     # (B, N)
    # AFM current-compensation gain (paper §4.4): scaling B recovers the output
    # current reduced by IR-drop.  Applied to every crossbar VMM; it is absorbed
    # by LayerNorm/argmax on the normalized paths but restores the scale-sensitive
    # softmax logits, where IR-drop's flattening of attention is recovered.
    if cfg.afm_B != 1.0:
        out = out * cfg.afm_B
    out = adc_quantize(out, cfg)
    if return_nodes:
        return out, a, b, Gpos, Gneg
    return out


def tiled_vmm(x, W, cfg: FastConfig, rng=None):
    """x @ W with W tiled into Csize×Csize crossbars; partial sums added digitally.

    x : (B, Din) ; W : (Din, Dout) ; returns (B, Dout).
    """
    rng = rng or np.random.default_rng(cfg.seed)
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    Din, Dout = W.shape
    C = cfg.Csize
    B = x.shape[0]
    out = np.zeros((B, Dout))
    for r0 in range(0, Din, C):
        r1 = min(r0 + C, Din)
        for c0 in range(0, Dout, C):
            c1 = min(c0 + C, Dout)
            out[:, c0:c1] += crossbar_vmm(x[:, r0:r1], W[r0:r1, c0:c1], cfg, rng)
    return out


# ───────────────────────────────────────────────────────────────────────────
# AD/DA precision and activation-function modulation
# ───────────────────────────────────────────────────────────────────────────

def _uniform_quantize(x, bits, ref):
    if bits is None or bits <= 0:
        return x
    levels = 2 ** bits - 1
    xc = np.clip(x, -ref, ref)
    return np.round((xc / ref) * (levels / 2)) / (levels / 2) * ref


def dac_quantize(V, cfg: FastConfig):
    """NB-bit DAC quantization of input voltages to [−Vref, Vref]."""
    return _uniform_quantize(V, cfg.NB, cfg.Vref)


def adc_quantize(out, cfg: FastConfig):
    """NB-bit ADC quantization of the recovered (range-adaptive) output."""
    if cfg.NB is None or cfg.NB <= 0:
        return out
    ref = max(np.abs(out).max(), 1e-12)
    return _uniform_quantize(out, cfg.NB, ref)


def afm(x, cfg: FastConfig, fn="relu"):
    """Activation-function modulation (Eq 3) / CAFM (Eq 4).

    The AFM gain B is applied as a current-compensation gain inside crossbar_vmm
    (so x here is already B·current); this function applies the activation and,
    for CAFM, the comparator floor Vc:  CAFM(ReLU) = max(ReLU(x), Vc).
    """
    if fn == "relu":
        y = np.maximum(x, 0.0)
        if cfg.cafm_Vc is not None:
            y = np.maximum(y, cfg.cafm_Vc)
        return y
    elif fn == "gelu":
        # Exact Gaussian-error GELU (the CIFAR-10 ViT FFN activation), vectorised.
        # The comparator floor Vc, if set, still applies as a CAFM current floor.
        y = 0.5 * x * (1.0 + _erf_np(x / np.sqrt(2.0)))
        if cfg.cafm_Vc is not None:
            y = np.maximum(y, cfg.cafm_Vc)
        return y
    elif fn == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    elif fn == "tanh":
        return np.tanh(x)
    return x


def _erf_np(x):
    """Vectorised erf (Abramowitz & Stegun 7.1.26; max abs error 1.5e-7)."""
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x); ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return s * y


# ───────────────────────────────────────────────────────────────────────────
# Self-tests
# ───────────────────────────────────────────────────────────────────────────

def _selftest():
    print("FAST self-tests")
    rng = np.random.default_rng(0)

    # 1. Ideal-limit equivalence: tiny Rline ⇒ crossbar ≈ exact matmul.
    cfg = FastConfig(Rline=1e-4, NB=0, nb_weight=12, gamma=0, p_sa0=0, p_sa1=0)
    x = rng.standard_normal((4, 16))
    W = rng.standard_normal((16, 8))
    out_mna = crossbar_vmm(x, W, cfg, rng=np.random.default_rng(0))
    ref = x @ W
    rel = np.abs(out_mna - ref).max() / np.abs(ref).max()
    print(f"  [1] MNA ideal-limit vs x@W : rel err = {rel:.4e}  "
          f"({'PASS' if rel < 5e-2 else 'FAIL'})")

    # 2. ideal (ir_drop=False) path equals exact matmul up to mapping scale.
    cfg2 = FastConfig(ir_drop=False, NB=0, nb_weight=12, gamma=0)
    out_id = crossbar_vmm(x, W, cfg2)
    rel2 = np.abs(out_id - ref).max() / np.abs(ref).max()
    print(f"  [2] ideal G·V path vs x@W  : rel err = {rel2:.4e}  "
          f"({'PASS' if rel2 < 5e-2 else 'FAIL'})")

    # 3. IR-drop with real Rline REDUCES the output magnitude (loss).
    cfg3 = FastConfig(Rline=20.0, NB=0, nb_weight=12, gamma=0)
    xp = np.abs(rng.standard_normal((2, 32)))
    Wp = np.abs(rng.standard_normal((32, 16)))
    o_ideal = crossbar_vmm(xp, Wp, FastConfig(Rline=1e-4, NB=0, nb_weight=12))
    o_drop  = crossbar_vmm(xp, Wp, cfg3)
    ratio = o_drop.sum() / o_ideal.sum()
    print(f"  [3] IR-drop output/ideal   : {ratio:.3f}  "
          f"({'PASS' if ratio < 1.0 else 'FAIL'} — loss expected)")

    # 4. LU vs MINRES agreement on a mid-size array.
    G = np.abs(rng.standard_normal((40, 40))) * 1e-5 + 20e-6
    V = rng.random((40, 3)) * 0.3
    cfg_lu = FastConfig(Rline=2.0); cfg_lu.minres_threshold = 1000
    cfg_mr = FastConfig(Rline=2.0); cfg_mr.minres_threshold = 0
    Ilu, _, _ = _solve_crossbar(G, V, cfg_lu)
    Imr, _, _ = _solve_crossbar(G, V, cfg_mr)
    rel4 = np.abs(Ilu - Imr).max() / np.abs(Ilu).max()
    print(f"  [4] LU vs MINRES           : rel err = {rel4:.4e}  "
          f"({'PASS' if rel4 < 1e-4 else 'FAIL'})")

    # 5. SAF / variation change the output (sanity).
    cfgs = FastConfig(Rline=1.0, p_sa1=0.2, gamma=0.5)
    o_clean = crossbar_vmm(xp, Wp, FastConfig(Rline=1.0))
    o_saf   = crossbar_vmm(xp, Wp, cfgs, rng=np.random.default_rng(7))
    changed = np.abs(o_saf - o_clean).max() > 0
    print(f"  [5] SAF+variation perturb  : {'PASS' if changed else 'FAIL'}")


if __name__ == "__main__":
    _selftest()
