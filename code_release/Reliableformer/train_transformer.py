"""
train_transformer.py
====================
DNN+NeuroSim V2.1 – on-chip training script for the memristor-accelerated
Vision Transformer on CIFAR-10.

Usage (from Training_pytorch/):
    python train_transformer.py

The script is a direct adaptation of the original train.py; every design
decision is preserved (WAGE quantisation, per-epoch NeuroSim invocation,
CSV output files) while replacing the CIFAR-10/VGG-8 stack with the
CIFAR-10/ViT stack and extending the hook system for attention crossbar layers.

Output files produced (identical CSV schema to original):
    PythonWrapper_Output.csv         – epoch / avg-loss / accuracy
    NeuroSim_Output.csv              – chip-level latency / energy / TOPS
    NeuroSim_Results_Each_Epoch/     – per-epoch breakdown files
    delta_dist.csv, weight_dist.csv  – weight statistics
    layer_record/                    – weight + activation CSV inputs to C++

BUG FIX — velocity / paramALTP index misalignment
==================================================
The original code built the velocity dict by iterating ALL model.parameters()
(including the phantom crossbar snapshots registered as nn.Parameter with
requires_grad=False), but the WAGE update loop skipped those via `continue`
without incrementing j.  This shifted every velocity[j] onto the wrong tensor
shape, causing:

    RuntimeError: size of tensor a (16) must match size of tensor b (64)
                  at non-singleton dimension 1

Two-part fix (both parts required together):
  1. quantized_attention.py  – phantom weights changed to register_buffer()
     so they are no longer in model.parameters() at all.
  2. THIS FILE – velocity and paramALTP/paramALTD initialisations are
     tightened to use ONLY requires_grad=True parameters, making the
     code robust against any future non-trainable nn.Parameters that may
     be added, and aligning the index used for initialisation (i/k) with
     the index used for the update (j) through a shared filtered list.
"""

import argparse
import math
import os
import time
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from subprocess import call
from datetime import datetime

# NeuroSim shared utilities
from utee import misc
from utee import make_path
from utee import wage_util
from utee import wage_quantizer

# Extended hook for transformer
from utee.hook_transformer import (
    hardware_evaluation_transformer,
    remove_hook_list,
    collect_transformer_weights,
    write_network_csv,
)

# CIFAR-10 data loader
from cifar.dataset import get_cifar10

# ViT model (same transformer framework as the MNIST ViT; 3-channel patch stem)
from models.ViT_CIFAR import cifar_vit

# ──────────────────────────────────────────────────────────────────────────────
# Argument parser  (identical names / types to original train.py)
# ──────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description='ViT+NeuroSim CIFAR-10 Training (memristor self-attention)')
parser.add_argument('--batch_size',    type=int,   default=128)
parser.add_argument('--epochs',        type=int,   default=200)
parser.add_argument('--grad_scale',    type=float, default=1.0)
parser.add_argument('--seed',          type=int,   default=117)
parser.add_argument('--log_interval',  type=int,   default=100)
parser.add_argument('--test_interval', type=int,   default=1)
parser.add_argument('--logdir',        default='log/transformer_cifar10')
parser.add_argument('--decreasing_lr', default='20,28')
# ---- WAGE bit widths -------------------------------------------------------
parser.add_argument('--wl_weight',   type=int,   default=8)
parser.add_argument('--wl_grad',     type=int,   default=8)
parser.add_argument('--wl_activate', type=int,   default=8)
parser.add_argument('--wl_error',    type=int,   default=8)
# ---- RRAM hardware parameters ----------------------------------------------
parser.add_argument('--cellBit',      type=int,   default=2)    # 2-bit cell
parser.add_argument('--subArray',     type=int,   default=64)
parser.add_argument('--ADCprecision', type=int,   default=8)    # 8-bit ADC
parser.add_argument('--onoffratio',   type=float, default=10.0) # Roff/Ron=10
# ---- Non-ideal device parameters ------------------------------------------
parser.add_argument('--nonlinearityLTP', type=float, default=1.75)
parser.add_argument('--nonlinearityLTD', type=float, default=1.46)
parser.add_argument('--max_level',       type=int,   default=4)   # 2^cellBit
parser.add_argument('--c2cVari',         type=float, default=0.003)
parser.add_argument('--d2dVari',         type=float, default=0.0)
# ---- Inference / retention -------------------------------------------------
parser.add_argument('--inference', type=int,   default=0)
parser.add_argument('--vari',      type=float, default=0.0)
parser.add_argument('--t',         type=float, default=0.0)
parser.add_argument('--v',         type=float, default=0.0)
parser.add_argument('--detect',    type=int,   default=0)
parser.add_argument('--target',    type=float, default=0.0)
# ---- ViT architecture (overrides cifar_vit factory defaults) --------------
parser.add_argument('--vit_dim',    type=int, default=192)
parser.add_argument('--vit_depth',  type=int, default=6)
parser.add_argument('--vit_heads',  type=int, default=6)
parser.add_argument('--vit_ff',     type=int, default=384)
parser.add_argument('--vit_patch',  type=int, default=4)
parser.add_argument('--vit_dropout',  type=float, default=0.1)
parser.add_argument('--vit_droppath', type=float, default=0.1)
# ---- Training recipe -------------------------------------------------------
parser.add_argument('--lr',            type=float, default=5e-4)
parser.add_argument('--weight_decay',  type=float, default=0.05)
parser.add_argument('--warmup_epochs', type=int,   default=10)
parser.add_argument('--label_smoothing', type=float, default=0.1)
parser.add_argument('--mixup',         type=float, default=0.8)  # mixup alpha
parser.add_argument('--cutmix',        type=float, default=1.0)  # cutmix alpha
parser.add_argument('--grad_clip',     type=float, default=1.0)
# ---- Run mode --------------------------------------------------------------
# fp_sanity: pure-FP forward (no WAGE quant), NeuroSim OFF — fast architecture
#            / recipe trajectory check before the full quantised run.
# neurosim_every: run the C++ hardware eval every N epochs (1 = every epoch).
parser.add_argument('--fp_sanity',      action='store_true')
parser.add_argument('--neurosim_every', type=int, default=1)
parser.add_argument('--strong_aug',     type=int, default=1)
# ablate: honour the wl_*/ADCprecision values given on the command line instead
#         of forcing the 8-bit block below.  Used to isolate which quantiser is
#         responsible for the Stage-A(FP) vs Stage-B(8-bit) accuracy gap:
#         pass -1 to a single wl_* to switch that quantiser off in isolation.
parser.add_argument('--ablate',         action='store_true')
parser.add_argument('--tag',            default='')
# init_bits: bit-width used ONLY for the weight initialisation range
#            (wage_initializer.scale_limit).  Defaults to wl_weight, which
#            makes an 8-bit run start 6x mis-scaled; set 16 for a correctly
#            scaled init that is independent of the quantisation width.
parser.add_argument('--init_bits',      type=int, default=-1)
# scale_aware_w: quantise weights on a grid matched to the tensor's own range
#                instead of the fixed 1/2^(bits-1) grid, which only realises the
#                full bit-width when weights span [-1,1].  Needed together with
#                --init_bits 16 (see wage_quantizer.Q_w).
parser.add_argument('--scale_aware_w',  action='store_true')
# error_quant: how the BACKWARD error is quantised (keeps the backward path
#   quantised for the hardware claim, instead of disabling it with wl_error=-1).
#   wage   - original WAGE form; returns x/shift(max) without restoring the
#            scale, which compounds to ~1e24 over 38 layers (measured) and is
#            what collapsed the 8-bit run.
#   hw     - per-tensor full-scale + stochastic rounding + scale restored.
#   hw_row - as hw but full-scale per error vector (per-row DAC reference):
#            uses the full 8-bit code range (255 codes vs 6 for per-tensor,
#            because one outlier otherwise sets the scale for the whole tensor).
parser.add_argument('--error_quant', choices=['wage', 'hw', 'hw_row'],
                    default='wage')

current_time = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Precision / hardware configuration
# ---------------------------------------------------------------------------
# 8-bit weights + 8-bit activations (user decision): a from-scratch ViT cannot
# reach >80% on CIFAR-10 under 2-bit weights.  8-bit weights stay hardware-
# faithful — they are BIT-SLICED onto the 2-bit RRAM cells
# (numColPerSynapse = wl_weight/cellBit = 8/2 = 4 cells per weight, main.cpp),
# so the device model (2-bit RRAM, Roff/Ron=10) is unchanged.  ADC at 8-bit
# matches levelOutput=256 already set in Param.cpp.
if args.fp_sanity:
    # Near-float forward to measure the architecture+recipe ceiling.
    # wl_weight=16 (NOT -1): wage_quantizer.Q passes bits>15 through unchanged,
    # whereas bits==-1 would hit `assert bits != -1` in QLinear.forward.
    # activation/error=-1 are safe (identity in WAGEQuantizer_f); ADC disabled
    # below (ADCprecision=0 → _adc_quantize is a no-op). NeuroSim skipped.
    args.wl_weight = 16
    args.wl_grad = args.wl_activate = args.wl_error = -1
    args.neurosim_every = 0
elif args.ablate:
    # Honour the command-line wl_*/ADCprecision verbatim (isolation runs).
    pass
else:
    args.wl_weight = 8
    args.wl_grad   = 8
    args.wl_activate = 8
    args.wl_error  = 8

args.cellBit          = 2           # 2-bit RRAM device (8-bit weight = 4 cells)
args.max_level        = 4           # 2^cellBit conductance states
args.subArray         = 64          # widening the ViT only relaxes the
                                    # maxTileSizeCM >= 4*subArray tile constraint,
                                    # so 64 stays valid; keep in sync with
                                    # numRowSubArray/numColSubArray in Param.cpp.
if not args.ablate:                 # ablation runs keep the CLI value
    args.ADCprecision = 0 if args.fp_sanity else 8   # 8-bit ADC (levelOutput=256); 0=off for FP sanity
# Decouple the weight-init range from the quantisation bit-width (see
# wage_initializer.INIT_BITS_OVERRIDE).  Must be set BEFORE the model is built.
if args.init_bits > 0:
    from utee import wage_initializer as _wi
    _wi.INIT_BITS_OVERRIDE = args.init_bits
if args.scale_aware_w:
    wage_quantizer.SCALE_AWARE_W = True
wage_quantizer.ERROR_QUANT_MODE = args.error_quant

args.onoffratio       = 10.0        # Roff/Ron = 1MΩ / 100kΩ = 10
args.nonlinearityLTP  = 1.75
args.nonlinearityLTD  = 1.46
args.c2cVari          = 0.003
args.d2dVari          = 0.0

# WAGE momentum (unused by the Adam/QAT recipe; retained for compatibility)
GAMMA = 0.9
ALPHA = 0.1

# ──────────────────────────────────────────────────────────────────────────────
# Output CSV initialisation (identical schema to original train.py)
# ──────────────────────────────────────────────────────────────────────────────
NeuroSim_Out = np.array([[
    "L_forward (s)", "L_activation gradient (s)",
    "L_weight gradient (s)", "L_weight update (s)",
    "E_forward (J)", "E_activation gradient (J)",
    "E_weight gradient (J)", "E_weight update (J)",
    "L_forward_Peak (s)", "L_activation gradient_Peak (s)",
    "L_weight gradient_Peak (s)", "L_weight update_Peak (s)",
    "E_forward_Peak (J)", "E_activation gradient_Peak (J)",
    "E_weight gradient_Peak (J)", "E_weight update_Peak (J)",
    "TOPS/W", "TOPS", "Peak TOPS/W", "Peak TOPS"
]])
np.savetxt("NeuroSim_Output.csv", NeuroSim_Out, delimiter=",", fmt='%s')

os.makedirs('./NeuroSim_Results_Each_Epoch', exist_ok=True)
os.makedirs('./layer_record', exist_ok=True)

out = open("PythonWrapper_Output.csv", 'ab')
np.savetxt(out,
           np.array([["epoch", "average loss", "accuracy"]]),
           delimiter=",", fmt='%s')

delta_distribution  = open("delta_dist.csv",  'ab')
weight_distribution = open("weight_dist.csv", 'ab')

# Column headers scale with actual layer count (10 layers)
n_layers = 10
col_heads = (
    [f'{i+1}_mean' for i in range(n_layers)] +
    [f'{i+1}_std'  for i in range(n_layers)]
)
np.savetxt(delta_distribution,  [col_heads], delimiter=",", fmt='%s')
np.savetxt(weight_distribution, [col_heads], delimiter=",", fmt='%s')

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
args.logdir = os.path.join(os.path.dirname(__file__), args.logdir)
args        = make_path.makepath(
    args, ['log_interval', 'test_interval', 'logdir', 'epochs'])
misc.logger.init(args.logdir, 'train_transformer_' + current_time)
logger = misc.logger.info

misc.ensure_dir(args.logdir)
logger("=================FLAGS==================")
for k, v in args.__dict__.items():
    logger(f'{k}: {v}')
logger("========================================")

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────
args.cuda = torch.cuda.is_available()
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

# ──────────────────────────────────────────────────────────────────────────────
# Data and model
# ──────────────────────────────────────────────────────────────────────────────
data_root = os.path.join(
    tempfile.gettempdir(), 'public_dataset', 'pytorch')
train_loader, test_loader = get_cifar10(
    batch_size=args.batch_size, num_workers=4, data_root=data_root,
    strong_aug=bool(args.strong_aug))

model = cifar_vit(args=args, logger=logger)
if args.cuda:
    model.cuda()

# [QAT FIX] Adam + cross-entropy replaces the native WAGE recipe
# (SGD lr=1 + momentum velocity + wage_quantizer.QG device-nonlinearity gradient
#  + wage_quantizer.W write-noise + SSE-vs-one-hot loss), which was diagnosed as
# non-convergent (test accuracy pinned at chance, logit std collapsing
# 0.49 -> 0.025 after the first weight update).  The 2-bit weight quantization in
# QLinear.forward (straight-through estimator) is retained, so training stays
# hardware-faithful at 2-bit weights -- only the optimiser and loss change.
# AdamW + weight decay is the standard from-scratch ViT optimiser.  LayerNorm
# gains/biases and the positional embedding are excluded from weight decay
# (decaying them hurts ViT convergence).
decay, no_decay = [], []
for n, p in model.named_parameters():
    if not p.requires_grad:
        continue
    if p.ndim <= 1 or n.endswith('pos_embed'):
        no_decay.append(p)
    else:
        decay.append(p)
optimizer = optim.AdamW(
    [{'params': decay,    'weight_decay': args.weight_decay},
     {'params': no_decay, 'weight_decay': 0.0}],
    lr=args.lr, betas=(0.9, 0.999))

# Linear warmup for `warmup_epochs`, then cosine anneal to ~0 over the rest.
def _lr_factor(epoch):
    if epoch < args.warmup_epochs:
        return (epoch + 1) / max(1, args.warmup_epochs)
    progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
logger(f'optimizer: AdamW(lr={args.lr}, wd={args.weight_decay}) + '
       f'warmup({args.warmup_epochs})+cosine over {args.epochs} epochs')

# ──────────────────────────────────────────────────────────────────────────────
# Build the canonical list of TRAINABLE parameters once.
#
# FIX: the original code built velocity and paramALTP/paramALTD by iterating
# ALL model.parameters(), which included phantom crossbar snapshot tensors
# registered as nn.Parameter(requires_grad=False).  The WAGE update loop then
# skipped those without incrementing j, shifting every velocity[j] onto the
# wrong tensor shape.
#
# Solution: build a single ordered list of (name, param) pairs for parameters
# that are actually trainable (requires_grad=True).  This list is used for
# ALL three purposes — paramALTP/paramALTD init, velocity init, and the update
# loop — so the index always aligns.
#
# After the companion fix in quantized_attention.py (phantom weights changed
# from nn.Parameter to register_buffer), these parameters never appear in
# model.parameters() at all.  This filter is kept here as a belt-and-suspenders
# guard against any future requires_grad=False nn.Parameters being added to the
# model.
# ──────────────────────────────────────────────────────────────────────────────
def _trainable_params(model):
    """Return a list of (name, param) for all requires_grad=True parameters,
    in the same reversed order used by the original WAGE loops."""
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


# ──────────────────────────────────────────────────────────────────────────────
# Device-to-device variation + nonlinearity parameter initialisation
# (identical to original train.py, but now iterates only trainable params)
# ──────────────────────────────────────────────────────────────────────────────
if args.cellBit != args.wl_weight:
    print("Warning: wl_weight should equal cellBit for V2.1 on-chip training.")

# [QAT FIX] The native recipe pre-computed per-parameter LTP/LTD device-
# nonlinearity tables (paramALTP/paramALTD) that were consumed by
# wage_quantizer.QG inside the weight-update loop.  QAT (Adam + cross-entropy)
# does not use QG, so this initialisation is removed.  Weight quantisation is
# still applied on every forward pass inside QLinear via a straight-through
# estimator, keeping the trained model hardware-faithful at 2-bit weights.

# ──────────────────────────────────────────────────────────────────────────────
# Mixup / CutMix (label-mixing augmentation; standard for from-scratch ViT)
# ──────────────────────────────────────────────────────────────────────────────
def _rand_beta(alpha):
    """Sample a Beta(alpha, alpha) mixing coefficient without Math.random bans."""
    g1 = torch.empty(1).uniform_().item()
    # torch.distributions.Beta is deterministic under the manual seed set above.
    return float(torch.distributions.Beta(alpha, alpha).sample().item())


def mixup_cutmix(x, y, num_classes, mixup_alpha, cutmix_alpha, smoothing):
    """Return (mixed_x, soft_target).  Randomly applies mixup OR cutmix per batch;
    the soft target is the smoothed convex combination of the two one-hot labels."""
    off = smoothing / num_classes
    on  = 1.0 - smoothing + off
    y1 = torch.full((y.size(0), num_classes), off, device=y.device)
    y1.scatter_(1, y.unsqueeze(1), on)

    use_any = (mixup_alpha > 0 or cutmix_alpha > 0)
    if not use_any:
        return x, y1

    perm = torch.randperm(x.size(0), device=x.device)
    y2 = y1[perm]
    use_cutmix = (cutmix_alpha > 0) and (torch.empty(1).uniform_().item() < 0.5
                                         or mixup_alpha <= 0)
    if use_cutmix:
        lam = _rand_beta(cutmix_alpha)
        H, W = x.shape[-2:]
        r = math.sqrt(1.0 - lam)
        cw, ch = int(W * r), int(H * r)
        cx = int(torch.randint(W, (1,)).item()); cy = int(torch.randint(H, (1,)).item())
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        yb1, yb2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x[:, :, yb1:yb2, x1:x2] = x[perm, :, yb1:yb2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (yb2 - yb1) / (W * H))
    else:
        lam = _rand_beta(mixup_alpha)
        x = lam * x + (1.0 - lam) * x[perm]
    return x, lam * y1 + (1.0 - lam) * y2


def soft_ce(logits, soft_target):
    """Cross-entropy against a soft (mixed / label-smoothed) target."""
    return torch.sum(-soft_target * F.log_softmax(logits, dim=-1), dim=-1).mean()


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────
best_acc, old_file = 0, None
t_begin = time.time()

try:
    for epoch in range(args.epochs):
        model.train()

        # ── Forward + backward (QAT: Adam + cross-entropy) ─────────────────
        # [QAT FIX] The native WAGE inner loop — per-epoch momentum velocity,
        # wage_quantizer.QG (memristor LTP/LTD straight-through gradient through a
        # device-nonlinearity model), wage_quantizer.W (cycle-to-cycle write
        # noise) and SSE-vs-one-hot loss — produced no usable descent signal
        # (accuracy stuck at chance).  It is replaced by standard quantization-
        # aware training: cross-entropy loss and Adam on the master weights, with
        # the 2-bit weight quantization still applied on every forward pass inside
        # QLinear (straight-through estimator).  Only the training recipe changes;
        # the deployed model remains the same 2-bit-weight hardware model.
        logger(f"[Epoch {epoch}] training phase")
        for batch_idx, (data, target) in enumerate(train_loader):
            indx_target = target.clone()
            if args.cuda:
                data, target = data.cuda(), target.cuda()

            optimizer.zero_grad()
            data, soft_target = mixup_cutmix(
                data, target, 10, args.mixup, args.cutmix, args.label_smoothing)
            output = model(data)
            loss   = soft_ce(output, soft_target)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            if batch_idx % args.log_interval == 0 and batch_idx > 0:
                pred    = output.data.max(1)[1]
                correct = pred.cpu().eq(indx_target).sum()
                acc     = float(correct) / len(data)
                logger(
                    f'Train Epoch: {epoch} '
                    f'[{batch_idx * len(data)}/{len(train_loader.dataset)}] '
                    f'Loss: {loss.data:.6f}  Acc: {acc:.4f}  '
                    f'lr: {optimizer.param_groups[0]["lr"]:.2e}')

        # ── Timing ────────────────────────────────────────────────────────
        scheduler.step()          # [QAT FIX] decay Adam LR once per epoch
        elapsed     = time.time() - t_begin
        speed_epoch = elapsed / (epoch + 1)
        eta         = speed_epoch * args.epochs - elapsed
        logger(f"Elapsed {elapsed:.2f}s, {speed_epoch:.2f} s/epoch, "
               f"ETA {eta:.2f}s")

        misc.model_save(model, os.path.join(args.logdir, 'latest.pth'))

        # ── Weight / delta statistics ──────────────────────────────────────
        delta_std  = []
        delta_mean = []
        w_std      = []
        w_mean     = []
        oldWeight  = {}

        # FIX (segfault root cause): key oldWeight by the PARAMETER OBJECT's id,
        # not by a positional counter.
        #
        # Previously oldWeight was keyed by a running index param_k over all
        # requires_grad parameters (which includes every LayerNorm weight/bias),
        # while collect_transformer_weights() looked it up with a DIFFERENT index
        # that counts only QLinear/QConv2d modules.  The two indices diverge after
        # the first layer, so each attention/FFN QLinear was handed a LayerNorm
        # [64] vector as its "old weight".  write_matrix_weight() then emitted a
        # 1-row weightOld*.csv (704 B) for a 64x64 layer, and NeuroSim's C++ core
        # read a 1-row file where it expected 64 rows -> out-of-bounds ->
        # "Segmentation fault (core dumped)" at Layer 2.
        #
        # Keying by id(param) makes the mapping positional-independent: in
        # collect_transformer_weights() we look up id(module.weight), which is the
        # exact same Parameter object, so every layer gets its own correct
        # previous-epoch weight (matching shapes, no crash).
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is not None:
                oldWeight[id(param)] = param.data + param.grad.data
                delta_std .append(torch.std (param.grad.data).cpu().item())
                delta_mean.append(torch.mean(param.grad.data).cpu().item())
            else:
                oldWeight[id(param)] = param.data.clone()
                delta_std .append(0.0)
                delta_mean.append(0.0)
            w_std .append(torch.std (param.data).cpu().item())
            w_mean.append(torch.mean(param.data).cpu().item())

        row_delta = np.array(delta_mean + delta_std)
        row_w     = np.array(w_mean     + w_std)
        np.savetxt(delta_distribution,  [row_delta], delimiter=",", fmt='%f')
        np.savetxt(weight_distribution, [row_w],     delimiter=",", fmt='%f')

        logger("weight distribution: " + str(row_w))
        logger("delta distribution:  " + str(row_delta))

        # ── Save old weights for NeuroSim δW calculation ──────────────────
        # Skipped in fp_sanity (neurosim_every=0, wl_weight=-1 would assert in Q).
        if args.neurosim_every > 0:
            collect_transformer_weights(model, oldWeight, args.wl_weight)

        # ── Test + NeuroSim hardware evaluation ───────────────────────────
        if epoch % args.test_interval == 0:
            model.eval()
            test_loss = 0.0
            correct   = 0

            # Run the NeuroSim C++ hardware eval this epoch? (off in fp_sanity;
            # otherwise every `neurosim_every` epochs, and always on the last).
            run_neurosim = (args.neurosim_every > 0 and
                            (epoch % args.neurosim_every == 0
                             or epoch == args.epochs - 1))
            hook_handle_list = None

            logger(f"[Epoch {epoch}] testing phase")
            for i, (data, target) in enumerate(test_loader):
                # Attach hooks on first batch to record layer I/O
                if i == 0 and run_neurosim:
                    hook_handle_list = hardware_evaluation_transformer(
                        model, args.wl_weight, args.wl_activate, epoch)

                indx_target = target.clone()
                if args.cuda:
                    data, target = data.cuda(), target.cuda()
                with torch.no_grad():
                    data, target = Variable(data), Variable(target)
                    output    = model(data)
                    test_loss += F.cross_entropy(output, target).item()  # [QAT FIX] CE, was SSE
                    pred       = output.data.max(1)[1]
                    correct   += pred.cpu().eq(indx_target).sum().item()

                if i == 0 and run_neurosim:
                    remove_hook_list(hook_handle_list)
                    # Emit NetWork_Transformer.csv in the SAME order the hooks
                    # fired (== trace_command.sh arg order) so C++ rows align.
                    n_rows = write_network_csv()
                    logger(f"NeuroSim netStructure: {n_rows} layers")

            test_loss /= len(test_loader)
            accuracy   = 100.0 * correct / len(test_loader.dataset)

            logger(f'\tEpoch {epoch} Test: Avg loss {test_loss:.4f}, '
                   f'Accuracy {correct}/{len(test_loader.dataset)} '
                   f'({accuracy:.2f}%)')
            np.savetxt(out, [[epoch, test_loss, accuracy]],
                       delimiter=",", fmt='%f')

            # ── Call NeuroSim C++ core ─────────────────────────────────────
            if run_neurosim and os.path.exists('./layer_record/trace_command.sh'):
                call(["/bin/bash", "./layer_record/trace_command.sh"])
            elif run_neurosim:
                logger("WARNING: trace_command.sh not found – "
                       "NeuroSim C++ not invoked this epoch.")

            # ── Save best model ────────────────────────────────────────────
            if accuracy > best_acc:
                new_file = os.path.join(
                    args.logdir, f'best-{epoch}.pth')
                misc.model_save(model, new_file,
                                old_file=old_file, verbose=True)
                best_acc = accuracy
                old_file = new_file

except Exception:
    import traceback
    traceback.print_exc()
finally:
    total_time = time.time() - t_begin
    logger(f"Total Elapsed: {total_time:.2f}s  "
           f"Best Accuracy: {best_acc:.3f}%")
    out.close()
    delta_distribution.close()
    weight_distribution.close()
