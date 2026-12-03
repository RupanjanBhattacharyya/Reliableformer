"""
inference_transformer.py
========================
DNN+NeuroSim V2.1 – inference benchmarking for the memristor ViT (CIFAR-10).

Mirrors the original inference.py:
  • Loads a pre-trained model from a .pth checkpoint.
  • Applies non-ideal RRAM effects: on/off ratio, conductance variation,
    retention drift.
  • Runs NeuroSim C++ for circuit-level area/latency/energy estimation.
  • Produces the same output CSV files as the original script.

Usage:
    python inference_transformer.py \
        --model_path log/transformer/best-30.pth \
        --inference 1 \
        --onoffratio 10 \
        --vari 0.0 \
        --ADCprecision 5 \
        --cellBit 2
"""

import argparse
import os
import tempfile

import numpy as np
import torch
from torch.autograd import Variable
from subprocess import call

from utee import misc
from utee import wage_util
from utee import wage_quantizer
from utee.hook_transformer import (
    hardware_evaluation_transformer,
    remove_hook_list,
)
from cifar.dataset import get_cifar10
from models.ViT_CIFAR import cifar_vit

# ──────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description='ViT+NeuroSim CIFAR-10 Inference (memristor hardware estimation)')
parser.add_argument('--model_path',   type=str,   default='latest.pth')
parser.add_argument('--batch_size',   type=int,   default=200)
parser.add_argument('--seed',         type=int,   default=117)
# Cap the accuracy-eval subset (the C++ hardware metrics — the primary sweep
# output — are computed from the batch-0 layer trace regardless of this).  0 =
# full 10k test set.  The device sweep uses a cap so 20 configs stay tractable.
parser.add_argument('--num_images',   type=int,   default=0)
# ---- WAGE bit widths -------------------------------------------------------
parser.add_argument('--wl_weight',    type=int,   default=2)
parser.add_argument('--wl_activate',  type=int,   default=8)
parser.add_argument('--wl_error',     type=int,   default=8)
# ---- RRAM hardware (paper Table 2) ----------------------------------------
parser.add_argument('--cellBit',      type=int,   default=2)
parser.add_argument('--subArray',     type=int,   default=128)
parser.add_argument('--ADCprecision', type=int,   default=5)
parser.add_argument('--onoffratio',   type=float, default=10.0)
# ---- Non-ideal effects -----------------------------------------------------
parser.add_argument('--inference',    type=int,   default=1)
parser.add_argument('--vari',         type=float, default=0.0)
parser.add_argument('--t',            type=float, default=0.0)
parser.add_argument('--v',            type=float, default=0.0)
parser.add_argument('--detect',       type=int,   default=0)
parser.add_argument('--target',       type=float, default=0.0)
# ---- ReCAT architecture flags (Xu et al. 2024) -----------------------------
parser.add_argument('--arch',     type=str, default='recat',
                    choices=['recat', 'rebert', 'retransformer', 'baseline'])
parser.add_argument('--mapping',  type=str, default='recat',
                    choices=['recat', 'isaac', 'prime'])

args = parser.parse_args()

# Fixed structural / checkpoint constraints (NOT swept).
#   The Stage D deployable model is 8-bit (bit-sliced onto the 2-bit cells) and
#   was trained with init_bits=16 + scale-aware weights + hw_row error quant, so
#   the inference model must be built the SAME way for the checkpoint weights to
#   be read correctly (a 2-bit build would misquantise them).
from utee import wage_initializer as _wi, wage_quantizer as _wq
_wi.INIT_BITS_OVERRIDE = 16
_wq.SCALE_AWARE_W = True
args.wl_weight    = 8
args.subArray     = 64    # match train_transformer.py (args.subArray=64) and Param.cpp numRowSubArray=64
args.inference    = 1
args.wl_grad      = 8   # unused in inference but needed by model factory
args.wl_error     = 8
# Swept device knobs (cellBit, ADCprecision, onoffratio, vari) now come from the CLI.
# Their argparse defaults equal the paper's Table-2 spec (2 / 5 / 10.0 / 0.0), so the
# default invocation is byte-for-byte identical to the original hard-coded behaviour.

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
args.cuda = torch.cuda.is_available()
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

# ──────────────────────────────────────────────────────────────────────────────
# Data + model
data_root = os.path.join(
    tempfile.gettempdir(), 'public_dataset', 'pytorch')
_, test_loader = get_cifar10(
    batch_size=args.batch_size, num_workers=1, data_root=data_root)

model = cifar_vit(args=args)
if os.path.exists(args.model_path):
    state = torch.load(args.model_path,
                       map_location='cuda' if args.cuda else 'cpu')
    model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {args.model_path}")
else:
    print(f"WARNING: checkpoint {args.model_path} not found – "
          "running with random weights.")

if args.cuda:
    model.cuda()
model.eval()

# ──────────────────────────────────────────────────────────────────────────────
# Apply non-ideal RRAM effects to static QLinear weights
from modules.quantization_cpu_np_infer import QLinear, QConv2d

for module in model.modules():
    if isinstance(module, (QLinear, QConv2d)):
        module.inference   = 1
        module.onoffratio  = args.onoffratio
        module.cellBit     = args.cellBit
        module.ADCprecision = args.ADCprecision
        module.vari        = args.vari
        module.t           = args.t
        module.v           = args.v
        module.detect      = args.detect
        module.target      = args.target

# ──────────────────────────────────────────────────────────────────────────────
# Inference + NeuroSim hardware estimation
os.makedirs('./layer_record', exist_ok=True)

total_correct = 0
total_samples = 0
test_loss     = 0.0

print("Running inference with RRAM non-ideal effects ...")
for i, (data, target) in enumerate(test_loader):
    # Attach hooks on first batch
    if i == 0:
        hook_handles = hardware_evaluation_transformer(
            model, args.wl_weight, args.wl_activate, numEpoch=999)

    indx_target = target.clone()
    if args.cuda:
        data, target = data.cuda(), target.cuda()
    with torch.no_grad():
        data, target = Variable(data), Variable(target)
        output    = model(data)
        test_loss += wage_util.SSE(output, target).item()
        pred       = output.data.max(1)[1]
        total_correct += pred.cpu().eq(indx_target).sum().item()
        total_samples += len(data)

    if i == 0:
        remove_hook_list(hook_handles)

    # Optional subset cap for the device sweep (hardware metrics already recorded
    # from batch 0 above; this only bounds the accuracy-eval sample size).
    if args.num_images and total_samples >= args.num_images:
        break

test_loss /= max(i + 1, 1)
accuracy   = 100.0 * total_correct / total_samples

print(f"\nInference Results  [ReCAT arch={args.arch} mapping={args.mapping}]:")
print(f"  Avg loss : {test_loss:.4f}")
print(f"  Accuracy : {total_correct}/{total_samples} ({accuracy:.2f}%)")
print(f"  (CIFAR-10 test-set accuracy, memristor non-ideal inference)")

# ──────────────────────────────────────────────────────────────────────────────
# Call NeuroSim C++ for circuit-level estimation
if os.path.exists('./layer_record/trace_command.sh'):
    print("\nInvoking NeuroSim C++ for circuit-level hardware estimation ...")
    call(["/bin/bash", "./layer_record/trace_command.sh"])
    print("NeuroSim estimation complete.  See NeuroSim_Output.csv.")
else:
    print("trace_command.sh not found – NeuroSim C++ was not invoked.")

# ──────────────────────────────────────────────────────────────────────────────
# Save inference accuracy to CSV
import csv
with open("inference_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["accuracy (%)", "avg_loss",
                "cellBit", "ADCprecision", "onoffratio", "vari"])
    w.writerow([f"{accuracy:.4f}", f"{test_loss:.6f}",
                args.cellBit, args.ADCprecision,
                args.onoffratio, args.vari])

print(f"\nResults saved to inference_results.csv")
