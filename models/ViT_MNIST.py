"""
ViT_MNIST.py
============
Vision Transformer (ViT) for MNIST classification, designed for
DNN+NeuroSim V2.1 hardware-level circuit estimation.

Architecture (10 NeuroSim layers, matching NetWork_Transformer.csv):
  ┌─────────────────────────────────────────────────────────────────┐
  │ Layer 1  │ Patch Embedding  │ 32×32×1 → (16 patches of 49→64) │
  │ Layer 2  │ Q projection     │ 64 → 64                          │
  │ Layer 3  │ K projection     │ 64 → 64                          │
  │ Layer 4  │ V projection     │ 64 → 64                          │
  │ Layer 5  │ MatMul-1 Q×Kᵀ   │ 64 → 16  (crossbar: Kᵀ stored)  │
  │ Layer 6  │ MatMul-2 A×V    │ 16 → 64  (crossbar: V stored)   │
  │ Layer 7  │ Output proj Wo  │ 64 → 64                          │
  │ Layer 8  │ FFN Layer 1     │ 64 → 256                         │
  │ Layer 9  │ FFN Layer 2     │ 256 → 64                         │
  │ Layer 10 │ Classifier      │ 64 → 10                          │
  └─────────────────────────────────────────────────────────────────┘

Patch grid  : 4×4 grid of 7×7 patches = 16 tokens, each patch_dim=49
d_model     : 64
dk = dv     : 64  (single head)
d_ff        : 256
seq_len (n) : 16

RRAM specs (Bettayeb et al. Table 2, paper defaults):
  Subarray 128×128, 2-bit cell, 5-bit ADC, Roff/Ron = 1MΩ/100kΩ
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from modules.quantization_cpu_np_infer import QLinear
from models.quantized_attention import QuantizedSelfAttention, QuantizedFFN

# ---------------------------------------------------------------
# Patch-embedding helper
# ---------------------------------------------------------------
class PatchEmbedding(nn.Module):
    """
    Splits an MNIST image into non-overlapping 7×7 patches and
    linearly projects each patch to d_model dimensions.

    Input : (B, 1, 28, 28)
    Output: (B, seq_len=16, d_model=64)

    Maps to Layer 1 in NetWork_Transformer.csv:
        IFM=(32,32,1)  Kernel=(7,7,64)
    (MNIST is zero-padded to 32×32 in the data loader so the
     conventional row entry 32,32,1,7,7,64 applies.)
    """

    def __init__(self, patch_size: int, d_model: int, args, logger=None):
        super().__init__()
        self.patch_size = patch_size
        self.d_model    = d_model
        in_dim          = patch_size * patch_size       # 49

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
        # NeuroSim maps this as Layer 1 (IFM_channel=49, kernel_depth=64)
        self.proj = QLinear(in_dim, d_model, name='PatchEmbed_', **kw)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 1, H, W)  — H,W must be divisible by patch_size
        """
        B, C, H, W = x.shape
        p = self.patch_size
        # Extract patches: (B, num_patches, patch_dim)
        x = x.unfold(2, p, p).unfold(3, p, p)     # (B,1,4,4,7,7)
        x = x.contiguous().view(B, -1, p * p)      # (B,16,49)
        N = x.shape[1]
        # Apply shared linear projection to every patch
        xf = x.reshape(B * N, p * p)
        out = self.proj(xf).view(B, N, self.d_model)
        return self.norm(out)


# ---------------------------------------------------------------
# Stochastic depth (drop-path) — standard from-scratch ViT regulariser
# ---------------------------------------------------------------
class DropPath(nn.Module):
    """Per-sample residual-branch dropout (stochastic depth, Huang et al. 2016).

    Digital, training-only regularisation on the residual branch — no crossbar /
    NeuroSim impact.  At eval it is a no-op, so the deployed hardware model is
    unchanged.
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask.floor_()
        return x / keep * mask


# ---------------------------------------------------------------
# Encoder block (one Transformer encoder layer)
# ---------------------------------------------------------------
class TransformerEncoderBlock(nn.Module):
    """Single encoder block: LayerNorm → MHA → Add → LayerNorm → FFN → Add.

    num_heads / block_idx / dropout / drop_path are optional so the original
    single-head MNIST ViT keeps working unchanged with the defaults.
    """

    def __init__(self, d_model: int, seq_len: int, dk: int, dv: int,
                 d_ff: int, args, logger=None,
                 num_heads: int = 1, block_idx: int = 0,
                 dropout: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        suffix = f'L{block_idx}'
        self.norm1   = nn.LayerNorm(d_model)
        self.norm2   = nn.LayerNorm(d_model)
        self.attn    = QuantizedSelfAttention(
            d_model, seq_len, dk, dv, args, logger,
            num_heads=num_heads, name_suffix=suffix, dropout=dropout)
        self.ffn     = QuantizedFFN(
            d_model, d_ff, args, logger, name_suffix=suffix, dropout=dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN attention sub-layer (residual branch under stochastic depth)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        # Pre-LN FFN sub-layer
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------
# Full Vision Transformer for MNIST
# ---------------------------------------------------------------
class ViT_MNIST(nn.Module):
    """
    Minimal single-layer ViT matching the paper's MNIST setup.

    The module exposes two nn.Sequential-compatible attribute groups
    so that hook.hardware_evaluation (which iterates model.features
    and model.classifier) can locate all QLinear / AttentionCrossbar
    layers:

        self.features   → PatchEmbedding + TransformerEncoderBlock
        self.classifier → Linear head (Layer 10)

    All quantised linear sub-modules inside TransformerEncoderBlock
    are named with the suffixes the hook expects:
        PatchEmbed_, Attn_Wq_, Attn_Wk_, Attn_Wv_,
        Attn_MatMul1_, Attn_MatMul2_, Attn_Wo_,
        FFN1_, FFN2_, Classifier_
    """

    def __init__(self, args, logger=None,
                 image_size: int = 28,
                 patch_size: int = 7,
                 d_model:    int = 64,
                 dk:         int = 64,
                 dv:         int = 64,
                 d_ff:       int = 256,
                 num_classes: int = 10):
        super().__init__()

        seq_len = (image_size // patch_size) ** 2   # 16

        # ---- self.features (Layers 1-9 for NeuroSim) --------------------
        self.patch_embed = PatchEmbedding(patch_size, d_model, args, logger)
        self.encoder     = TransformerEncoderBlock(
            d_model, seq_len, dk, dv, d_ff, args, logger)

        # Wrap in Sequential so hook can iterate
        self.features = nn.Sequential(self.patch_embed, self.encoder)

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

        if logger:
            logger(str(self))

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 1, 28, 28)
        """
        # Patch embed + encoder
        tokens = self.patch_embed(x)        # (B, 16, 64)
        tokens = self.encoder(tokens)       # (B, 16, 64)
        tokens = self.norm_out(tokens)

        # CLS token: mean-pool all patches (simpler than learned [CLS])
        pooled = tokens.mean(dim=1)         # (B, 64)
        logits = self.head(pooled)          # (B, 10)
        return logits


# ---------------------------------------------------------------
# Factory function (mirrors cifar.model.cifar10)
# ---------------------------------------------------------------
def mnist_vit(args, logger=None):
    """Instantiate a ViT_MNIST with hardware args from NeuroSim argparse."""
    return ViT_MNIST(
        args         = args,
        logger       = logger,
        image_size   = 28,
        patch_size   = 7,
        d_model      = 64,
        dk           = 64,
        dv           = 64,
        d_ff         = 256,
        num_classes  = 10,
    )
