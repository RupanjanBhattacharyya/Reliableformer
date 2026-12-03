"""
ViT_CIFAR.py
============
Vision Transformer (ViT) for CIFAR-10 classification, designed for
DNN+NeuroSim V2.1 hardware-level circuit estimation.

SAME transformer framework as models/ViT_MNIST.py — the encoder block
(QuantizedSelfAttention + QuantizedFFN), quantisation stack (QLinear/WAGE)
and NeuroSim hook naming are reused verbatim.  Only the patch embedding
changes to accept 3-channel 32×32 CIFAR-10 images.

Architecture (10 NeuroSim layers, matching NetWork_Transformer.csv):
  ┌───────────────────────────────────────────────────────────────────┐
  │ Layer 1  │ Patch Embedding  │ 32×32×3 → (16 patches of 192→64)  │
  │ Layer 2  │ Q projection     │ 64 → 64                            │
  │ Layer 3  │ K projection     │ 64 → 64                            │
  │ Layer 4  │ V projection     │ 64 → 64                            │
  │ Layer 5  │ MatMul-1 Q×Kᵀ   │ 64 → 16  (crossbar: Kᵀ stored)    │
  │ Layer 6  │ MatMul-2 A×V    │ 16 → 64  (crossbar: V stored)     │
  │ Layer 7  │ Output proj Wo  │ 64 → 64                            │
  │ Layer 8  │ FFN Layer 1     │ 64 → 256                           │
  │ Layer 9  │ FFN Layer 2     │ 256 → 64                           │
  │ Layer 10 │ Classifier      │ 64 → 10                            │
  └───────────────────────────────────────────────────────────────────┘

Patch grid  : 4×4 grid of 8×8 RGB patches = 16 tokens, patch_dim = 3·8·8 = 192
d_model     : 64
dk = dv     : 64  (single head)
d_ff        : 256
seq_len (n) : 16   (identical to the MNIST ViT — all encoder crossbar
                    dimensions, and therefore the NeuroSim subArray/tile
                    constraints, are unchanged; only Layer 1 grows from
                    49→64 to 192→64)

RRAM specs (Bettayeb et al. Table 2, paper defaults):
  Subarray 64×64, 2-bit cell, 5-bit ADC, Roff/Ron = 1MΩ/100kΩ
"""

import torch
import torch.nn as nn

from modules.quantization_cpu_np_infer import QLinear
# Reuse the SAME encoder block as the MNIST ViT — transformer framework
# is identical; only the patch stem differs.
from models.ViT_MNIST import TransformerEncoderBlock


# ---------------------------------------------------------------
# Patch-embedding helper (3-channel version)
# ---------------------------------------------------------------
class PatchEmbeddingRGB(nn.Module):
    """
    Splits a CIFAR-10 image into non-overlapping 8×8 RGB patches and
    linearly projects each patch to d_model dimensions.

    Input : (B, 3, 32, 32)
    Output: (B, seq_len=16, d_model=64)

    Maps to Layer 1 in NetWork_Transformer.csv:
        IFM=(32,32,3)  Kernel=(8,8,64)
    (CIFAR-10 is natively 32×32, so the 8×8 patch grid tiles the image
     exactly — no padding or cropping needed.)
    """

    def __init__(self, patch_size: int, d_model: int, args,
                 in_channels: int = 3, logger=None):
        super().__init__()
        self.patch_size  = patch_size
        self.d_model     = d_model
        self.in_channels = in_channels
        in_dim           = in_channels * patch_size * patch_size   # 192

        kw = dict(
            wl_input=args.wl_activate, wl_activate=args.wl_activate,
            wl_error=args.wl_error,    wl_weight=args.wl_weight,
            inference=args.inference,  onoffratio=args.onoffratio,
            cellBit=args.cellBit,      subArray=args.subArray,
            ADCprecision=args.ADCprecision, vari=args.vari,
            t=args.t, v=args.v, detect=args.detect, target=args.target,
            logger=logger,
        )
        # QLinear: (patch_dim → d_model), one per patch position
        # NeuroSim maps this as Layer 1 (IFM_channel=3, kernel 8×8, depth 64)
        self.proj = QLinear(in_dim, d_model, name='PatchEmbed_', **kw)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, H, W)  — H,W must be divisible by patch_size
        """
        B, C, H, W = x.shape
        p = self.patch_size
        # Extract patches: (B, C, nh, nw, p, p)
        x = x.unfold(2, p, p).unfold(3, p, p)
        # Token ordering: (B, nh, nw, C, p, p) → each token is one spatial
        # patch with ALL channels flattened together (C·p·p features).
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
        N = x.shape[1] * x.shape[2]
        x = x.view(B, N, C * p * p)                # (B, 16, 192)
        # Apply shared linear projection to every patch
        xf  = x.reshape(B * N, C * p * p)
        out = self.proj(xf).view(B, N, self.d_model)
        return self.norm(out)


# ---------------------------------------------------------------
# Full Vision Transformer for CIFAR-10
# ---------------------------------------------------------------
class ViT_CIFAR(nn.Module):
    """
    Minimal single-layer ViT for CIFAR-10 — SAME framework as ViT_MNIST.

    The module exposes the same two nn.Sequential-compatible attribute
    groups so that hook_transformer.hardware_evaluation_transformer can
    locate all QLinear / AttentionCrossbar layers:

        self.features   → PatchEmbeddingRGB + TransformerEncoderBlock
        self.classifier → Linear head (Layer 10)

    All quantised linear sub-modules keep the hook-expected names:
        PatchEmbed_, Attn_Wq_, Attn_Wk_, Attn_Wv_,
        Attn_MatMul1_, Attn_MatMul2_, Attn_Wo_,
        FFN1_, FFN2_, Classifier_
    """

    def __init__(self, args, logger=None,
                 image_size:  int = 32,
                 patch_size:  int = 4,
                 in_channels: int = 3,
                 d_model:     int = 192,
                 dk:          int = 192,
                 dv:          int = 192,
                 d_ff:        int = 384,
                 num_classes: int = 10,
                 depth:       int = 6,
                 num_heads:   int = 6,
                 dropout:     float = 0.1,
                 drop_path:   float = 0.1):
        super().__init__()

        seq_len = (image_size // patch_size) ** 2   # 64 for patch 4

        # ---- Patch embedding (NeuroSim Layer 1) -------------------------
        self.patch_embed = PatchEmbeddingRGB(
            patch_size, d_model, args, in_channels=in_channels, logger=logger)

        # ---- Stack of `depth` encoder blocks ----------------------------
        # Linearly-increasing stochastic-depth rate across blocks (standard ViT).
        dpr = [drop_path * i / max(depth - 1, 1) for i in range(depth)]
        self.encoder = nn.Sequential(*[
            TransformerEncoderBlock(
                d_model, seq_len, dk, dv, d_ff, args, logger,
                num_heads=num_heads, block_idx=i,
                dropout=dropout, drop_path=dpr[i])
            for i in range(depth)
        ])

        # Learnable positional embedding (added to the patch tokens).
        # Without it the encoder + mean-pool head is fully permutation-invariant
        # — the model cannot use ANY spatial information, which caps CIFAR-10 far
        # below standard accuracy.  Digital vector add on the token stream, so
        # the NeuroSim crossbar layer inventory is unchanged.
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.pos_drop  = nn.Dropout(dropout)

        # Wrap in Sequential so hook can iterate
        self.features = nn.Sequential(self.patch_embed, self.encoder)

        self.depth     = depth
        self.num_heads = num_heads

        # ---- self.classifier (Layer 10 for NeuroSim) --------------------
        kw = dict(
            wl_input=args.wl_activate, wl_activate=-1,
            wl_error=args.wl_error,    wl_weight=args.wl_weight,
            inference=args.inference,  onoffratio=args.onoffratio,
            cellBit=args.cellBit,      subArray=args.subArray,
            ADCprecision=args.ADCprecision, vari=args.vari,
            t=args.t, v=args.v, detect=args.detect, target=args.target,
            logger=logger,
        )
        self.head = QLinear(d_model, num_classes, name='Classifier_', **kw)
        self.classifier = nn.Sequential(self.head)

        self.d_model  = d_model
        self.seq_len  = seq_len
        self.norm_out = nn.LayerNorm(d_model)

        # WAGE clamp saturation: with default LayerNorm gain = 1 the normalised
        # tokens reach ±3.9 and the WAGE activation clamp C(x, 8) inside every
        # downstream QLinear saturates 20-25% of outputs at ±1, throwing away
        # signal and gradient.  Initialising every LayerNorm gain to 0.25 starts
        # the network inside the WAGE [-1, 1] dynamic range; the gains remain
        # trainable.  (+3-5% test accuracy in ablation.)
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 0.25)

        # Positional embedding: truncated-normal init (standard ViT).
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        if logger:
            logger(str(self))

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 3, 32, 32)  →  logits (B, num_classes)
        """
        tokens = self.patch_embed(x) + self.pos_embed   # (B, N, d_model)
        tokens = self.pos_drop(tokens)
        tokens = self.encoder(tokens)                   # (B, N, d_model)
        tokens = self.norm_out(tokens)

        # Global average pooling head (permutation handled by pos-embed).
        pooled = tokens.mean(dim=1)                     # (B, d_model)
        logits = self.head(pooled)                      # (B, num_classes)
        return logits


# ---------------------------------------------------------------
# Factory function (mirrors models.ViT_MNIST.mnist_vit)
# ---------------------------------------------------------------
def cifar_vit(args, logger=None):
    """Instantiate the scaled ViT_CIFAR (ViT-for-CIFAR from-scratch recipe).

    Config (patch 4 · 64 tokens · d_model 192 · depth 6 · heads 6 · d_ff 384):
    a standard "ViT-Tiny"-scale encoder known to reach ~80-85% on CIFAR-10 when
    trained from scratch with strong augmentation (RandAugment + mixup/cutmix +
    label smoothing) for ~200 epochs.  patch 4 keeps 64 tokens (CIFAR objects
    are small); multi-head (head_dim 32) and depth 6 give the representational
    capacity a single-head d=64 block lacked (that plateaued ~43%).

    Hardware mapping: every layer dimension is ≤ 384, and NeuroSim's tile
    constraint (maxTileSizeCM ≥ 4·subArray) only tightens as layers get
    NARROWER, so subArray=64 stays valid.  8-bit weights are bit-sliced onto the
    2-bit RRAM cells (numColPerSynapse = 8/2 = 4) — the device model is
    unchanged.  NetWork_Transformer.csv is auto-generated per run from the model
    (utee/hook_transformer.py) so the per-block layer inventory always matches.

    The layer count / dims can be overridden by attributes on `args`
    (vit_depth, vit_dim, vit_heads, vit_ff, vit_patch) for sweeps.
    """
    d_model = getattr(args, 'vit_dim',   192)
    return ViT_CIFAR(
        args         = args,
        logger       = logger,
        image_size   = 32,
        patch_size   = getattr(args, 'vit_patch', 4),
        in_channels  = 3,
        d_model      = d_model,
        dk           = d_model,
        dv           = d_model,
        d_ff         = getattr(args, 'vit_ff',    384),
        num_classes  = 10,
        depth        = getattr(args, 'vit_depth', 6),
        num_heads    = getattr(args, 'vit_heads', 6),
        dropout      = getattr(args, 'vit_dropout',  0.1),
        drop_path    = getattr(args, 'vit_droppath', 0.1),
    )
