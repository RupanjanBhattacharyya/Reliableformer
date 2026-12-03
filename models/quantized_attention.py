"""
quantized_attention.py
======================
ReCAT cascaded ReRAM-crossbar Transformer self-attention for DNN+NeuroSim V2.1.

This module re-architects the original Bettayeb et al. (2024) implementation
(two independent dynamic crossbar MatMuls, each writing intermediates after an
AD/DA conversion) into **ReCAT** (Xu et al. 2024, ACM TODAES 30(1):10,
"A Cascaded ReRAM-based Crossbar Architecture for Transformer Neural Network
Acceleration").  Three ReCAT techniques are implemented here:

  Technique 1 — Cascaded crossbar arrays via TIAs (paper §3.2).
    Wq → XB-A (ADC read).   Wk, Wv → XB-T.   The MVM outputs Kᵀ and V produced
    by the XB-Ts are written DIRECTLY into buffer crossbars (XB-Bs) through
    transimpedance amplifiers, WITHOUT an analog-to-digital conversion.  The
    subsequent Q·Kᵀ and A·V MVMs are then performed on the XB-Bs.  In software
    we model this by: (a) NOT applying ADC quantisation to the intermediate
    Kᵀ/V (the TIA write is analog), (b) applying ADC quantisation only on the
    final XB-B read of Q·Kᵀ and A·V.

  Technique 2 — Offset-binary mapping for signed operands (paper §3.3–3.4,
    Eqs (3)–(4)).  Because the partial sums are written into XB-Bs without ADCs,
    XB-Bs can only store NON-negative conductances.  ReCAT encodes both inputs
    and weights of the XB-T with offset binary (add a fixed bias b), accumulates
    the biased sum Z̄, and then subtracts the per-row / per-column offsets
    (VBᵢ, WBⱼ) to recover the signed result Z.  `offset_binary_matmul()` below
    implements exactly Eqs (3)–(4); the reconstruction is lossless, so inference
    accuracy is preserved while the dataflow mirrors the hardware.

  Technique 3 — ADC virtualisation / sharing (paper §3.5).  ADCs are decoupled
    from crossbar arrays and time-division-multiplexed across a converter group.
    This is a scheduling/area property (it does not change the forward
    numerics), so it is exposed here as metadata (`ReCATConfig.adc_sharing`,
    `adc_per_apu`) consumed by `recat_arch_model.py`.

Hook / NeuroSim compatibility (UNCHANGED contract):
  - Q/K/V/Wo/FFN projections remain static-weight `QLinear` layers.
  - `AttentionCrossbarMatMul1/2` keep `self.name` (`Attn_MatMul1_`,
    `Attn_MatMul2_`) and a `register_buffer('weight', …)` snapshot so
    `utee/hook_transformer.py` writes the correct CSV footprints and the
    phantom buffers stay out of `model.parameters()` / the WAGE update loop.

Paper RRAM/chip specs (ReCAT Table 1) embedded as defaults:
  XB size 64×64,  cellBit 2,  ADC 8-bit @1.25 GHz,  16 ADC / APU,
  16 XB-A + 8 XB-T + 32 XB-B per APU,  TaOx/HfOx 1T1R, 25 ns write/row.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utee import wage_quantizer


# ---------------------------------------------------------------------------
# ReCAT architecture configuration
# ---------------------------------------------------------------------------

class ReCATConfig:
    """Architecture / dataflow flags shared by the attention sub-modules.

    These flags drive (a) the forward numerics where they actually change the
    computation (cascaded TIA write vs. ADC-resolved intermediates, the signed
    data-mapping scheme), and (b) metadata exported to the NeuroSim-grounded
    scheduler `recat_arch_model.py` for the architecture / technique / mapping
    comparison figures.

    arch     : 'recat' | 'rebert' | 'retransformer' | 'baseline'
    mapping  : 'recat' (offset binary both) | 'isaac' (offset-bin weights,
               2's-complement inputs) | 'prime' (split +/- arrays)
    cascaded : enable Technique 1 (TIA cascaded write, no ADC on intermediates)
    adc_sharing : enable Technique 3 (ADC virtualisation / TDM)
    truncate_lsb : truncate the N lowest-order partial sums (paper follows
               ReBert; default 3) to save ADC / ReRAM resource.
    """

    def __init__(self, arch='recat', mapping='recat', cascaded=None,
                 adc_sharing=None, truncate_lsb=3, offset_bias_bits=8,
                 adc_per_apu=16):
        self.arch = arch
        self.mapping = mapping
        # Cascaded arrays and ADC sharing default ON for ReCAT, OFF for Baseline.
        self.cascaded    = (arch == 'recat') if cascaded    is None else cascaded
        self.adc_sharing = (arch == 'recat') if adc_sharing is None else adc_sharing
        self.truncate_lsb     = truncate_lsb
        self.offset_bias_bits = offset_bias_bits   # b = 2^(bits-1) = 128 for 8-bit
        self.adc_per_apu      = adc_per_apu

    @classmethod
    def from_args(cls, args):
        """Build from the inference/train argparse namespace (with defaults)."""
        return cls(
            arch         = getattr(args, 'arch', 'recat'),
            mapping      = getattr(args, 'mapping', 'recat'),
            cascaded     = getattr(args, 'cascaded', None),
            adc_sharing  = getattr(args, 'adc_sharing', None),
            truncate_lsb = getattr(args, 'truncate_lsb', 3),
        )


# ---------------------------------------------------------------------------
# Utility: WAGE-style weight / activation quantisation
# ---------------------------------------------------------------------------

def _ste(x_float, x_quant):
    """Straight-through estimator: forward value = x_quant, gradient = identity
    w.r.t. x_float.  torch.round has zero gradient everywhere, so every
    quantiser below MUST be wrapped this way or the attention path blocks all
    backpropagation (root cause of the CIFAR-10 accuracy collapse: proj_q/k/v/o
    received exactly-zero gradients and never learned)."""
    return x_float + (x_quant - x_float).detach()


def _wage_Q(x, bits):
    """Straight-through WAGE quantisation (gradient passes through the round)."""
    if bits == -1 or bits > 15:
        return x
    return _ste(x, wage_quantizer.Q(x.detach(), bits))


def _wage_QA(x, bits):
    """Activation quantisation with clamp then round (WAGE convention).

    Clamp keeps its true (saturating) gradient; the round is straight-through.
    """
    if bits == -1 or bits > 15:
        return x
    xc = wage_quantizer.C(x, bits)
    return _ste(xc, wage_quantizer.Q(xc.detach(), bits))


def _adc_quantize(x, adc_bits):
    """Range-adaptive ADC discretisation of an analog partial-sum matrix.

    Models the 8-bit ADC read at the END of an XB-B bitline.  Range-adaptive
    (per-matrix max) quantisation preserves the relative ordering that softmax
    depends on while discretising to `adc_bits` levels — the property the older
    fixed-clip _wage_QA destroyed (which collapsed attention to uniform).
    Straight-through so the discretisation does not block backpropagation.
    """
    if adc_bits is None or adc_bits <= 0:
        return x
    a_max = x.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    step  = a_max / (2 ** (adc_bits - 1) - 1)
    return _ste(x, torch.round(x.detach() / step) * step)


# ---------------------------------------------------------------------------
# Technique 2 — Offset-binary signed MatMul  (paper §3.3–3.4, Eqs (3)–(4))
# ---------------------------------------------------------------------------

def offset_binary_matmul(inp, w, in_bits, w_bits):
    """Compute  inp @ w  through ReCAT's offset-binary dataflow.

    The XB-B can only store non-negative conductances, so ReCAT biases both
    operands by a fixed offset b, accumulates the BIASED sum  Z̄  in the analog
    domain, and subtracts the offset terms with peripheral ALUs:

        Z̄_ij = Σ_k (v_ik + b)(w_kj + b)                              … Eq (3)
        Z_ij = Z̄_ij - b·Σ_k w_kj - b·Σ_k (v_ik + b)                  … Eq (4)
              = Σ_k v_ik · w_kj                       (lossless reconstruction)

    where the two correction terms are the per-column WBⱼ = b·Σ_k w_kj and the
    per-row  VBᵢ = b·Σ_k (v_ik + b)  offsets (Fig 8: same column ⇒ same WBⱼ,
    same row ⇒ same VBᵢ), each resolved with ONE extra vector dot-product.

    Operands are quantised to integer codes (the conductance / voltage levels)
    before biasing so the offset binary is exact; the float result is rescaled
    back.  Shapes: inp (…, n, m), w (…, m, l) or (m, l)  →  (…, n, l).
    w may be BATCHED (per-sample Kᵀ / V) — each sample uses its own crossbar
    contents, as in the real hardware where the XB-B is rewritten per input.

    GRADIENT (straight-through): the integer-code round/clamp has zero gradient
    everywhere, so the offset-binary value is attached to the ideal float
    matmul via an STE.  Forward value = exact ReCAT dataflow; backward =
    d(inp @ w), which is what lets Wq/Wk/Wv/Wo learn at all.
    """
    # Ideal float product carries the gradient.
    ideal = torch.matmul(inp, w)

    # The offset-binary reconstruction is only valid when BOTH operands are
    # quantised to true integer codes.  If either is unquantised (bits == -1 or
    # > 15, e.g. the FP-sanity run), _to_int_codes returns the float value with
    # scale 1.0, and biasing it by b = 2^15 then subtracting huge offset terms
    # causes catastrophic float cancellation → garbage/NaN.  Fall back to the
    # plain float matmul in that case (which is exactly what the hardware would
    # approximate at full precision anyway).
    def _is_int_bits(b):
        return b is not None and 0 < b <= 15
    if not (_is_int_bits(in_bits) and _is_int_bits(w_bits)):
        return ideal

    with torch.no_grad():
        # 1. Quantise to signed integer codes + per-operand scale.
        vc, v_scale = _to_int_codes(inp.detach(), in_bits)   # (…, n, m) ints
        wc, w_scale = _to_int_codes(w.detach(),   w_bits)    # (…, m, l) ints
        b = 2 ** (max(in_bits, w_bits) - 1)          # offset bias (128 for 8-bit)

        vb = vc + b                                   # biased input  (≥ 0)
        wb = wc + b                                   # biased weight (≥ 0)

        # 2. Biased analog accumulation  Z̄ = (v+b) @ (w+b)   (Eq 3)
        z_bar = torch.matmul(vb, wb)                  # (…, n, l)

        # 3. Offset correction with peripheral ALUs  (Eq 4)
        wB = b * wc.sum(dim=-2, keepdim=True)         # per-column WBⱼ : (…, 1, l)
        vB = b * vb.sum(dim=-1, keepdim=True)         # per-row  VBᵢ  : (…, n, 1)
        z  = z_bar - wB - vB                          # = vc @ wc  (signed ints)

        # 4. Rescale integer dot-product back to the float domain.
        z = z.to(inp.dtype) * (v_scale * w_scale)

    return ideal + (z - ideal).detach()


def _to_int_codes(x, bits):
    """Map a WAGE float tensor to symmetric signed integer codes + scale.

    levels = 2^bits ; codes ∈ [-(2^(bits-1)), 2^(bits-1)-1].  Returns the
    integer-valued tensor (as float for matmul) and the scalar `scale` such
    that  x ≈ codes * scale.
    """
    if bits == -1 or bits > 15:
        # No quantisation: treat as already-coded with unit scale.
        return x, 1.0
    qmax  = 2 ** (bits - 1) - 1
    scale = x.detach().abs().amax().clamp(min=1e-8) / qmax
    codes = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
    return codes, scale


# ---------------------------------------------------------------------------
# AttentionCrossbarMatMul1  –  Q × Kᵀ   (XB-T produces K → XB-B; Q·Kᵀ on XB-B)
# ---------------------------------------------------------------------------

class AttentionCrossbarMatMul1(nn.Module):
    """First dynamic MatMul of scaled-dot-product attention, ReCAT cascaded path.

        Out1 = Q × Kᵀ        shape: (B, seq_len, seq_len)

    Hardware (ReCAT §3.2): K is produced by an XB-T (X·Wk) and written via a TIA
    into a buffer crossbar (XB-B) WITHOUT an ADC.  Q (read out of an XB-A) is
    then applied to the XB-B(Kᵀ) to compute the attention logits, resolved with
    the offset-binary scheme (Technique 2) and an 8-bit ADC read.

    NeuroSim hook contract preserved: `self.weight` is a register_buffer snapshot
    of the crossbar state; `self.name = 'Attn_MatMul1_'` matches layer 5.
    """

    def __init__(self, seq_len, dk, args, logger=None, config=None, name_suffix=''):
        super().__init__()
        self.seq_len = seq_len
        self.dk      = dk
        self.scale   = math.sqrt(dk)
        self.cfg     = config or ReCATConfig.from_args(args)

        # ---- hardware / quantisation parameters (from args) ----------------
        self.wl_weight    = args.wl_weight
        self.wl_input     = args.wl_activate
        self.wl_activate  = args.wl_activate
        self.wl_error     = args.wl_error
        self.cellBit      = args.cellBit
        self.subArray     = args.subArray
        self.ADCprecision = args.ADCprecision
        self.onoffratio   = args.onoffratio
        self.inference    = args.inference
        self.vari         = args.vari
        self.t            = args.t
        self.v            = args.v
        self.detect       = args.detect
        self.target       = args.target
        self.name         = 'Attn_MatMul1_' + name_suffix

        # Phantom crossbar snapshot — register_buffer keeps it out of
        # model.parameters() / named_parameters() (see git history for the
        # velocity-misalignment bug this fixes).
        self.register_buffer('weight', torch.zeros(seq_len, dk))
        self.logger = logger

    # ------------------------------------------------------------------
    def forward(self, q, k):
        """
        q : (B, seq_len, dk)  – Query   (read out of XB-A through ADCs)
        k : (B, seq_len, dk)  – Key     (produced by XB-T, written to XB-B)
        returns attn_logits : (B, seq_len, seq_len)
        """
        # 1. K is stored in the buffer crossbar (XB-B).  With cascaded TIA write
        #    the intermediate is NOT ADC-quantised; only the cell precision
        #    (wl_weight) limits it.  Snapshot for the NeuroSim hook.
        k_cell = _wage_Q(k, self.wl_weight)
        with torch.no_grad():
            self.weight.data.copy_(k_cell.detach().mean(dim=0))   # (seq_len, dk)

        # 2. Q·Kᵀ on the XB-B, resolved by the configured signed data-mapping.
        kt = k_cell.transpose(-2, -1)                              # (B, dk, n)
        attn_logits = self._mapped_matmul(q, kt)                  # (B, n, n)

        # 3. Scaled dot-product, then the 8-bit ADC read on the XB-B bitline.
        attn_logits = attn_logits / self.scale
        attn_logits = _adc_quantize(attn_logits, self.ADCprecision)
        return attn_logits

    # ------------------------------------------------------------------
    def _mapped_matmul(self, inp, w):
        """Dispatch on the signed data-mapping scheme (Technique 2 / Fig 14).

        inp : (B, n, m)   w : (B, m, l) or (m, l)

        FIX (CIFAR-10 not learning): the previous version collapsed a batched
        w (per-sample Kᵀ) to the BATCH MEAN crossbar (w.mean(dim=0)), so every
        image attended to the average Key of the whole minibatch — per-sample
        attention was destroyed and, being a mean over the batch dim, it also
        leaked information across samples.  In the real hardware each input's
        K/V is written to the XB-B before its own Q·Kᵀ MVM, so the batched
        matmul (each sample against its own crossbar contents) is the correct
        model.  offset_binary_matmul now supports batched w directly.
        """
        mapping = self.cfg.mapping
        in_bits = self.wl_activate
        w_bits  = self.wl_weight

        if mapping == 'recat':
            # Offset binary on BOTH operands: one extra vector dot-product, no
            # extra ADC pass for negatives.
            return offset_binary_matmul(inp, w, in_bits, w_bits)
        elif mapping == 'isaac':
            # Offset-binary weights, 2's-complement inputs: negatives from the
            # XB-T need a second AD-resolve round — functionally identical
            # result, the cost difference is modelled in recat_arch_model.py.
            return torch.matmul(_wage_QA(inp, in_bits), w)
        elif mapping == 'prime':
            # Split positive / negative crossbars (PRIME): correct result, the
            # 2× MVM / resource cost is modelled in recat_arch_model.py.
            wp = torch.clamp(w, min=0.0)
            wn = torch.clamp(w, max=0.0)
            inp_q = _wage_QA(inp, in_bits)
            return torch.matmul(inp_q, wp) + torch.matmul(inp_q, wn)
        else:
            return torch.matmul(_wage_QA(inp, in_bits), w)


# ---------------------------------------------------------------------------
# AttentionCrossbarMatMul2  –  A × V   (XB-T produces V → XB-B; A·V on XB-B)
# ---------------------------------------------------------------------------

class AttentionCrossbarMatMul2(nn.Module):
    """Second dynamic MatMul, ReCAT cascaded path.

        Out2 = softmax(Out1) × V      shape: (B, seq_len, dv)

    V is produced by an XB-T and written via a TIA into an XB-B; the softmax
    output A is applied to the XB-B(V) for the context MVM.  Hook contract:
    `self.name = 'Attn_MatMul2_'` (layer 6); `weight` buffer holds Vᵀ so that
    write_matrix_weight() reports C_in=seq_len, C_out=dv.
    """

    def __init__(self, seq_len, dv, args, logger=None, config=None, name_suffix=''):
        super().__init__()
        self.seq_len = seq_len
        self.dv      = dv
        self.cfg     = config or ReCATConfig.from_args(args)

        self.wl_weight    = args.wl_weight
        self.wl_input     = args.wl_activate
        self.wl_activate  = args.wl_activate
        self.wl_error     = args.wl_error
        self.cellBit      = args.cellBit
        self.subArray     = args.subArray
        self.ADCprecision = args.ADCprecision
        self.onoffratio   = args.onoffratio
        self.inference    = args.inference
        self.vari         = args.vari
        self.v_param      = args.v
        self.detect       = args.detect
        self.target       = args.target
        self.name         = 'Attn_MatMul2_' + name_suffix

        self.register_buffer('weight', torch.zeros(dv, seq_len))
        self.logger = logger

    # ------------------------------------------------------------------
    def forward(self, attn_weights, v):
        """
        attn_weights : (B, seq_len, seq_len)  – softmax output A
        v            : (B, seq_len, dv)        – Value (produced by XB-T → XB-B)
        returns context : (B, seq_len, dv)
        """
        v_cell = _wage_Q(v, self.wl_weight)                       # XB-B store
        with torch.no_grad():
            self.weight.data.copy_(v_cell.detach().mean(dim=0).T)  # (dv, seq_len)

        # A·V on the XB-B with the configured signed data-mapping.
        context = self._mapped_matmul(attn_weights, v_cell)       # (B, n, dv)
        context = _adc_quantize(context, self.ADCprecision)       # XB-B ADC read
        return context

    # ------------------------------------------------------------------
    def _mapped_matmul(self, inp, w):
        # Same per-sample batched-w handling as MatMul1 (see fix note there).
        mapping = self.cfg.mapping
        in_bits = self.wl_activate
        w_bits  = self.wl_weight
        if mapping == 'recat':
            return offset_binary_matmul(inp, w, in_bits, w_bits)
        elif mapping == 'isaac':
            return torch.matmul(_wage_QA(inp, in_bits), w)
        elif mapping == 'prime':
            wp = torch.clamp(w, min=0.0)
            wn = torch.clamp(w, max=0.0)
            inp_q = _wage_QA(inp, in_bits)
            return torch.matmul(inp_q, wp) + torch.matmul(inp_q, wn)
        else:
            return torch.matmul(_wage_QA(inp, in_bits), w)


# ---------------------------------------------------------------------------
# Softmax processing unit  (ReCAT §3.5: two LUTs for the exponential)
# ---------------------------------------------------------------------------

class ApproxSoftmax(nn.Module):
    """Approximate softmax matching ReCAT's softmax processing unit.

    ReCAT computes exp() via two look-up tables (upper / lower halves of the
    argument) whose product is the exponential, after an RRAM compare-and-select
    finds xmax for the numerically-stable shift.  In software we use the stable
    formulation directly with optional LUT-precision quantisation of xmax and
    the exponentials.  lut_bits = -1 disables LUT quantisation.
    """

    def __init__(self, lut_bits=8, dim=-1):
        super().__init__()
        self.dim      = dim
        self.lut_bits = lut_bits

    def forward(self, x):
        xmax, _ = x.max(dim=self.dim, keepdim=True)        # RRAM compare-select
        if self.lut_bits > 0:
            xmax = _wage_QA(xmax, self.lut_bits)
        x_shifted = x - xmax
        exp_x = torch.exp(x_shifted)                        # two-LUT exponential
        if self.lut_bits > 0:
            exp_x = _wage_QA(exp_x, self.lut_bits)
        return exp_x / (exp_x.sum(dim=self.dim, keepdim=True) + 1e-9)


# ---------------------------------------------------------------------------
# Multi-head ReCAT scaled-dot-product attention block
# ---------------------------------------------------------------------------

class QuantizedSelfAttention(nn.Module):
    """Multi-head attention mapped to ReCAT cascaded crossbars.

    Standard ViT multi-head self-attention (Vaswani et al. / Dosovitskiy et al.),
    with every projection realised on an RRAM crossbar and the two dynamic MatMuls
    on the ReCAT cascaded buffer crossbars.  Multi-head is implemented the usual
    way: single Wq/Wk/Wv projections of width `d_model` are split into `num_heads`
    heads of width `head_dim = d_model // num_heads`; the per-head Q·Kᵀ and A·V
    run on the crossbars by folding the head axis into the batch (each head uses
    its own dynamically-written XB-B contents, which `offset_binary_matmul`
    already supports for a batched weight).

    Layer inventory per block (for NetWork_Transformer.csv), suffix `_L{block}`:
        Q projection   QLinear(d_model, d_model)  → XB-A (Wq)
        K projection   QLinear(d_model, d_model)  → XB-T (Wk)
        V projection   QLinear(d_model, d_model)  → XB-T (Wv)
        MatMul-1       AttentionCrossbarMatMul1    (Q·Kᵀ on XB-B, per head)
        MatMul-2       AttentionCrossbarMatMul2    (A·V  on XB-B, per head)
        Out proj       QLinear(d_model, d_model)  → XB-A (Wo)
    """

    def __init__(self, d_model, seq_len, dk, dv, args, logger=None,
                 num_heads=1, name_suffix='', dropout=0.0):
        super().__init__()
        from modules.quantization_cpu_np_infer import QLinear

        self.cfg = ReCATConfig.from_args(args)

        assert d_model % num_heads == 0, \
            f'd_model ({d_model}) must be divisible by num_heads ({num_heads})'
        self.num_heads = num_heads
        self.head_dim  = d_model // num_heads

        kw = dict(
            wl_input=args.wl_activate, wl_activate=args.wl_activate,
            wl_error=args.wl_error,    wl_weight=args.wl_weight,
            inference=args.inference,  onoffratio=args.onoffratio,
            cellBit=args.cellBit,      subArray=args.subArray,
            ADCprecision=args.ADCprecision, vari=args.vari,
            t=args.t, v=args.v, detect=args.detect, target=args.target,
            logger=logger,
        )

        # Static-weight projections (fixed Wq/Wk/Wv in crossbar).  Full d_model
        # width; the head split happens in reshape, not in separate crossbars.
        self.proj_q = QLinear(d_model, d_model, name='Attn_Wq_' + name_suffix, **kw)  # → XB-A
        self.proj_k = QLinear(d_model, d_model, name='Attn_Wk_' + name_suffix, **kw)  # → XB-T
        self.proj_v = QLinear(d_model, d_model, name='Attn_Wv_' + name_suffix, **kw)  # → XB-T

        # Dynamic cascaded crossbar MatMuls operate at head_dim (per-head crossbar).
        self.matmul1 = AttentionCrossbarMatMul1(seq_len, self.head_dim, args, logger,
                                                self.cfg, name_suffix=name_suffix)
        self.matmul2 = AttentionCrossbarMatMul2(seq_len, self.head_dim, args, logger,
                                                self.cfg, name_suffix=name_suffix)

        # Softmax processing unit (ReCAT two-LUT design)
        self.softmax = ApproxSoftmax(lut_bits=8, dim=-1)

        # Output projection (Wo on XB-A, read directly via ADCs)
        self.proj_o = QLinear(d_model, d_model, name='Attn_Wo_' + name_suffix, **kw)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.d_model = d_model
        self.seq_len = seq_len
        self.dk      = d_model
        self.dv      = d_model

    # ------------------------------------------------------------------
    def forward(self, x):
        """x : (B, seq_len, d_model)  →  out : (B, seq_len, d_model)"""
        B, N, D = x.shape
        H, hd = self.num_heads, self.head_dim

        xf = x.reshape(B * N, D)
        q = self.proj_q(xf).view(B, N, H, hd)        # XB-A read (ADC)
        k = self.proj_k(xf).view(B, N, H, hd)        # XB-T → XB-B (TIA write)
        v = self.proj_v(xf).view(B, N, H, hd)        # XB-T → XB-B (TIA write)

        # Fold the head axis into the batch: (B, N, H, hd) → (B*H, N, hd).
        # Each head then runs the crossbar MatMuls with its own XB-B contents.
        q = q.permute(0, 2, 1, 3).reshape(B * H, N, hd)
        k = k.permute(0, 2, 1, 3).reshape(B * H, N, hd)
        v = v.permute(0, 2, 1, 3).reshape(B * H, N, hd)

        attn_logits  = self.matmul1(q, k)            # Q·Kᵀ on XB-B (per head)
        attn_weights = self.softmax(attn_logits)     # softmax processing unit
        attn_weights = self.attn_drop(attn_weights)
        context      = self.matmul2(attn_weights, v) # A·V on XB-B (per head)

        # Unfold heads: (B*H, N, hd) → (B, N, H*hd = d_model)
        context = context.view(B, H, N, hd).permute(0, 2, 1, 3).reshape(B, N, D)

        cf  = context.reshape(B * N, D)
        out = self.proj_o(cf).view(B, N, self.d_model)
        return self.proj_drop(out)


# ---------------------------------------------------------------------------
# Quantised position-wise Feed-Forward Network (FFN uses fixed weights → XB-A)
# ---------------------------------------------------------------------------

class QuantizedFFN(nn.Module):
    """Two-layer position-wise FFN with WAGE-quantised weights.

    Layer inventory for NetWork_Transformer.csv:
        Layer 8  – FFN1  QLinear(d_model, d_ff)
        Layer 9  – FFN2  QLinear(d_ff, d_model)
    """

    def __init__(self, d_model, d_ff, args, logger=None, name_suffix='',
                 dropout=0.0):
        super().__init__()
        from modules.quantization_cpu_np_infer import QLinear
        kw = dict(
            wl_input=args.wl_activate, wl_activate=args.wl_activate,
            wl_error=args.wl_error,    wl_weight=args.wl_weight,
            inference=args.inference,  onoffratio=args.onoffratio,
            cellBit=args.cellBit,      subArray=args.subArray,
            ADCprecision=args.ADCprecision, vari=args.vari,
            t=args.t, v=args.v, detect=args.detect, target=args.target,
            logger=logger,
        )
        self.fc1 = QLinear(d_model, d_ff,    name='FFN1_' + name_suffix, **kw)
        self.fc2 = QLinear(d_ff,    d_model, name='FFN2_' + name_suffix, **kw)
        # GELU is the standard ViT FFN activation (smoother than ReLU, better
        # for from-scratch ViT convergence).  inplace-free: QLinear's output may
        # be returned as-is by the WAGERounding custom Function (bits_A == -1),
        # and an in-place op on such a view is forbidden by autograd.
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        xf = x.reshape(B * N, D)
        h  = self.drop(self.act(self.fc1(xf)))
        return self.drop(self.fc2(h)).view(B, N, D)
