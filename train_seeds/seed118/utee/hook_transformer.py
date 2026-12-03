"""
hook_transformer.py
===================
Extended version of utee/hook.py for DNN+NeuroSim V2.1 that adds
hardware-evaluation support for the two dynamic attention crossbar layers
(AttentionCrossbarMatMul1, AttentionCrossbarMatMul2) alongside the
standard QConv2d / QLinear layers.

Drop-in replacement: replace
    from utee import hook
with
    from utee import hook_transformer as hook
in train_transformer.py and inference_transformer.py.

Key additions over the original hook.py:
  1. Neural_Sim_Attention  – forward hook for crossbar MatMul layers.
     Writes the crossbar-mapped K (or V) snapshot as the weight CSV,
     and the quantised Q (or attention-weights) as the input CSV.
  2. hardware_evaluation_transformer – replaces hardware_evaluation;
     attaches hooks to ALL quantised layer types including the two
     attention crossbar modules.
  3. collect_transformer_weights – replaces the manual weight-file
     save loop in train.py; handles both static QLinear weights and
     the dynamic MatMul phantom weights.
"""

import os
import shutil
import numpy as np
import torch
import torch.nn as nn
from modules.quantization_cpu_np_infer import QConv2d, QLinear
from models.quantized_attention import (
    AttentionCrossbarMatMul1,
    AttentionCrossbarMatMul2,
)
from utee import wage_quantizer


# ============================================================
# NeuroSim network-structure rows, captured in forward-execution order
# ============================================================
#
# The C++ core reads NetWork_Transformer.csv rows in order and pairs each with
# the 4 args (weight/weightOld/input/activity) that the forward hooks append to
# trace_command.sh.  Those args are appended in the order the hooks FIRE (i.e.
# forward-execution order), which for a multi-block ViT is:
#     PatchEmbed → [Wq,Wk,Wv,MatMul1,MatMul2,Wo, FFN1,FFN2] × depth → Classifier
# To keep the two files perfectly aligned for ANY depth, each hook appends its
# own network row to _NETWORK_ROWS as it fires; write_network_csv() then dumps
# them.  This replaces the old hard-coded 10-row NetWork_Transformer.csv, which
# only matched a single-block model and silently mismatched once depth > 1.
_NETWORK_ROWS = []


def _fc_row(in_ch, out_ch, pool=0, activation=1):
    """One NeuroSim netStructure row for a fully-connected / MVM layer.

    Format: IFM_row, IFM_col, IFM_channel, kernel_row, kernel_col, out_channel,
            followsPool, activation.  A d_in→d_out linear maps to a
            (d_in × d_out) crossbar, i.e. IFM_channel=d_in, out_channel=d_out
            with 1×1 kernel — identical crossbar rows/cols to the original
            conv-style patch-embed entry (3·4·4 = 48 rows), so the hardware
            model is unchanged.
    """
    return [1, 1, int(in_ch), 1, 1, int(out_ch), int(pool), int(activation)]


# ============================================================
# Binary encoding helpers (unchanged from original hook.py)
# ============================================================

def dec2bin(x, n):
    y = x.copy()
    out = []
    scale_list = []
    delta = 1.0 / (2 ** (n - 1))
    x_int = x / delta
    base = 2 ** (n - 1)
    y[x_int >= 0] = 0
    y[x_int < 0]  = 1
    rest = x_int + base * y
    out.append(y.copy())
    scale_list.append(-base * delta)
    for _ in range(n - 1):
        base /= 2
        y[rest >= base] = 1
        y[rest < base]  = 0
        rest = rest - base * y
        out.append(y.copy())
        scale_list.append(base * delta)
    return out, scale_list


def write_matrix_weight(input_matrix, filename):
    """Write weight tensor to CSV in NeuroSim row-major format."""
    cout = input_matrix.shape[0]
    weight_matrix = input_matrix.reshape(cout, -1).T
    np.savetxt(filename, weight_matrix, delimiter=",", fmt="%10.5f")


def write_matrix_activation_fc(input_matrix, fill_dimension, length, filename):
    """Write FC activation as binary bit-plane CSV; return switching activity.

    FIX: two issues corrected vs. the original:
      1. dtype=str created a single-character numpy array (<U1).  NaN values
         produced by a NaN-poisoned forward pass were stored as the single
         character 'n' (truncated from 'nan'), causing astype(float) to raise
         ValueError: could not convert string to float: 'n'.
         → Use dtype=np.float32 so values are always numeric.
      2. NaN activations (from upstream NaN weights) must be replaced with 0
         before binary encoding; dec2bin produces undefined bit-planes for NaN
         inputs and the all-zero replacement is the correct hardware analogue
         (no switching activity on a dead/undriven word-line).
    """
    # Sanitise: replace NaN / Inf with 0 before bit-plane encoding.
    inp = np.nan_to_num(input_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    # Use float32 so the array is always numeric — never a string dtype.
    filled = np.zeros([inp.shape[1], length], dtype=np.float32)
    filled_bin, _ = dec2bin(inp[0, :], length)
    for i, b in enumerate(filled_bin):
        filled[:, i] = b

    activity = np.sum(filled) / np.size(filled)
    np.savetxt(filename, filled, delimiter=",", fmt="%s")
    return activity


# ============================================================
# Standard hook (QConv2d / QLinear) – unchanged from original
# ============================================================

def Neural_Sim(self, input, output):
    """Forward hook for QConv2d and QLinear layers (original logic)."""
    input_file_name  = f'./layer_record/input{self.name}.csv'
    weight_file_name = f'./layer_record/weight{self.name}.csv'
    weightOld_file_name = f'./layer_record/weightOld{self.name}.csv'

    f = open('./layer_record/trace_command.sh', "a")
    input_activity = open('./input_activity.csv', "a")

    weight_q = wage_quantizer.Q(self.weight, self.wl_weight)
    write_matrix_weight(weight_q.cpu().data.numpy(), weight_file_name)

    if len(self.weight.shape) > 2:          # Conv
        from utee.hook import (stretch_input, write_matrix_activation_conv)
        k       = self.weight.shape[-1]
        padding = self.padding
        stride  = self.stride
        activity = write_matrix_activation_conv(
            stretch_input(input[0].cpu().data.numpy(), k, padding, stride),
            None, self.wl_input, input_file_name)
        input_activity.write(str(activity) + ",")
        # netStructure row from the conv weight (out, in, kh, kw)
        out_ch, in_ch, kh, kw = self.weight.shape
        _NETWORK_ROWS.append([1, 1, int(in_ch), int(kh), int(kw), int(out_ch), 0, 1])
    else:                                    # Linear
        activity = write_matrix_activation_fc(
            input[0].cpu().data.numpy(), None, self.wl_input, input_file_name)
        input_activity.write(str(activity) + ",")
        # netStructure row: (in_features → out_features) = weight (out, in)
        out_ch, in_ch = self.weight.shape
        _NETWORK_ROWS.append(_fc_row(in_ch, out_ch))

    f.write(weight_file_name + ' ' + weightOld_file_name + ' ' +
            input_file_name + ' ' + str(activity) + ' ')


# ============================================================
# NEW: Attention crossbar hook
# ============================================================

def Neural_Sim_Attention(self, input, output):
    """
    Forward hook for AttentionCrossbarMatMul1 and AttentionCrossbarMatMul2.

    After the forward pass, self.weight.data already holds the quantised
    K (or V) snapshot (set inside the layer's forward method).
    input[0] is Q (for MatMul1) or attention_weights (for MatMul2).

    The hook writes:
      weight<name>.csv     – crossbar conductance matrix (K^T or V)
      weightOld<name>.csv  – previous-epoch crossbar matrix (for NeuroSim δW)
      input<name>.csv      – voltage input vectors (Q or A)
    and appends to trace_command.sh so the C++ NeuroSim binary receives
    the correct arguments for this layer.
    """
    input_file_name     = f'./layer_record/input{self.name}.csv'
    weight_file_name    = f'./layer_record/weight{self.name}.csv'
    weightOld_file_name = f'./layer_record/weightOld{self.name}.csv'

    os.makedirs('./layer_record', exist_ok=True)
    f = open('./layer_record/trace_command.sh', "a")
    input_activity = open('./input_activity.csv', "a")

    # 1. Write crossbar weight (K^T or V) - self.weight is the snapshot
    w_np = self.weight.data.cpu().numpy()
    write_matrix_weight(w_np, weight_file_name)

    # 2. Write old weight file if it does not exist (first epoch bootstrap)
    if not os.path.exists(weightOld_file_name):
        write_matrix_weight(w_np, weightOld_file_name)

    # 3. Write input activation (Q or attention weights)
    # input[0] is the first arg to forward(): shape (B, seq_len, dk) or (B, seq_len, seq_len)
    inp = input[0]
    if inp.dim() == 3:
        inp_2d = inp[0].cpu().numpy()           # (seq_len, dim) — first sample
    else:
        inp_2d = inp[0:1].cpu().numpy()         # fallback

    # Encode as bit-plane activity matrix
    inp_flat = inp_2d.reshape(1, -1)            # (1, seq_len*dim)
    activity = write_matrix_activation_fc(
        inp_flat, None, int(self.wl_input), input_file_name)
    input_activity.write(str(activity) + ",")

    # 4. Append to trace_command.sh
    f.write(weight_file_name + ' ' + weightOld_file_name + ' ' +
            input_file_name + ' ' + str(activity) + ' ')

    # 5. netStructure row for the dynamic MatMul crossbar.
    #    MatMul1 (Q·Kᵀ): in=head_dim (self.dk), out=seq_len   → crossbar dk×N
    #    MatMul2 (A·V) : in=seq_len,           out=head_dim (self.dv) → N×dv
    if isinstance(self, AttentionCrossbarMatMul1):
        _NETWORK_ROWS.append(_fc_row(self.dk, self.seq_len))
    else:  # AttentionCrossbarMatMul2
        _NETWORK_ROWS.append(_fc_row(self.seq_len, self.dv))


# ============================================================
# hardware_evaluation_transformer (replaces hardware_evaluation)
# ============================================================

def hardware_evaluation_transformer(model, wl_weight, wl_activation, numEpoch):
    """
    Attach forward hooks to every hardware-estimated layer in the ViT
    (ViT_MNIST or ViT_CIFAR — both expose the same QLinear / attention
    crossbar module types and hook naming).

    Handles:
      • QLinear  (patch embed, projections, FFN, classifier)
      • AttentionCrossbarMatMul1 / 2  (dynamic crossbar MatMuls)

    Returns hook_handle_list for later removal.
    """
    hook_handle_list = []
    os.makedirs('./layer_record', exist_ok=True)

    if os.path.exists('./layer_record/trace_command.sh'):
        os.remove('./layer_record/trace_command.sh')

    with open('./layer_record/trace_command.sh', 'w') as f:
        f.write(
            f'./NeuroSIM/main {numEpoch} '
            f'./NeuroSIM/NetWork_Transformer.csv '
            f'{wl_weight} {wl_activation} '
        )

    # Reset the per-pass netStructure accumulator; the hooks repopulate it in
    # forward-execution order on the batch that fires them.
    _NETWORK_ROWS.clear()

    # Walk the entire model recursively
    for module in model.modules():
        if isinstance(module, (QConv2d, QLinear)):
            hook_handle_list.append(
                module.register_forward_hook(Neural_Sim))
        elif isinstance(module, (AttentionCrossbarMatMul1,
                                 AttentionCrossbarMatMul2)):
            hook_handle_list.append(
                module.register_forward_hook(Neural_Sim_Attention))

    return hook_handle_list


def write_network_csv(path='./NeuroSIM/NetWork_Transformer.csv'):
    """Write the netStructure rows captured this forward pass to `path`.

    Must be called AFTER the hooked forward pass (so _NETWORK_ROWS is populated)
    and BEFORE invoking the C++ core.  Returns the number of rows written, which
    must equal the number of 4-arg groups appended to trace_command.sh.
    """
    if not _NETWORK_ROWS:
        return 0
    np.savetxt(path, np.array(_NETWORK_ROWS, dtype=int), delimiter=',', fmt='%d')
    return len(_NETWORK_ROWS)


def remove_hook_list(hook_handle_list):
    for h in hook_handle_list:
        h.remove()


# ============================================================
# collect_transformer_weights  (replaces the manual save loop)
# ============================================================

def collect_transformer_weights(model, oldWeight_dict, wl_weight):
    """
    Save all quantised weight tensors to layer_record/weightOld*.csv.

    oldWeight_dict : {id(param): old_param_tensor}  (built each epoch in
                     train_transformer.py, keyed by the Parameter object id).

    For QLinear / QConv2d layers this writes each module's own previous-epoch
    weight.  For AttentionCrossbarMatMul1/2 layers it saves the current
    crossbar snapshot (self.weight.data) as the "old weight" for δW.

    BUG FIX (NeuroSim "Segmentation fault" at Layer 2)
    --------------------------------------------------
    The previous version looked up oldWeight_dict.get(param_idx), where
    param_idx is a running counter over QLinear/QConv2d modules only (0,1,2…).
    But train_transformer.py builds oldWeight indexed over ALL requires_grad
    parameters, which interleaves every LayerNorm weight/bias between the
    linear layers.  The two indices align only for the very first layer
    (PatchEmbed); after that each attention/FFN QLinear received a LayerNorm
    [d_model] vector instead of its [out,in] weight matrix.  write_matrix_weight
    then produced a 1-row weightOld*.csv (~704 B) for a 64x64 layer, and the
    C++ core read a 1-row file where it expected 64 rows → out-of-bounds →
    segfault on the second layer's hardware estimation.

    Fix: look up the old weight by id(module.weight) — the exact same
    Parameter object that train_transformer.py used as the dict key — so every
    layer is matched to its own previous-epoch weight, with correct shape.
    """
    os.makedirs('./layer_record', exist_ok=True)

    for module in model.modules():
        if isinstance(module, (QConv2d, QLinear)):
            fname = f'./layer_record/weightOld{module.name}.csv'
            w     = oldWeight_dict.get(id(module.weight))
            if w is None:
                # No previous-epoch entry (e.g. param had no grad yet): fall
                # back to the current quantised weight so δW = 0 and the file
                # always has the correct [out,in] shape (never a crash).
                w = module.weight.data
            write_matrix_weight(
                wage_quantizer.Q_w(w, wl_weight).cpu().numpy(), fname)

        elif isinstance(module, (AttentionCrossbarMatMul1,
                                 AttentionCrossbarMatMul2)):
            fname = f'./layer_record/weightOld{module.name}.csv'
            # Crossbar snapshot (K or V mean) saved by the forward pass.
            # These phantom weights are buffers, not optimizer parameters,
            # so they are handled directly here (not via oldWeight_dict).
            write_matrix_weight(module.weight.data.cpu().numpy(), fname)
