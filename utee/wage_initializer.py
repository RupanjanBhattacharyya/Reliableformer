import torch
import math
import numpy as np

def truncated_normal_(tensor, mean=0, std=1):
    size = tensor.shape
    tmp = tensor.new_empty(size + (4,)).normal_()
    valid = (tmp < 2) & (tmp > -2)
    ind = valid.max(-1, keepdim=True)[1]
    tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
    tensor.data.mul_(std).add_(mean)

def scale_limit(limit, bits_W):
    # [QAT FIX] beta must match the weight bit-width so the initial weight range
    # is consistent with the [-1+delta, 1-delta] clamp applied by C()/W() during
    # training.  The original constant (1.5*16, a 5-bit setting) initialised
    # 2-bit weights to ~[-12, 12] while the update clamps to ~[-0.5, 0.5], so the
    # first optimiser step collapsed every weight ~24x and the network died.
    # beta scaled per bit-width keeps init and clamp consistent:
    #   2-bit -> beta=1.5,  5-bit -> 1.5*16,  8-bit -> 1.5*64.
    if bits_W <= 2:
        beta = 1.5            # 2-bit weight (matches paper Table 2 cell precision)
    elif bits_W <= 5:
        beta = 1.5 * 16       # 5-bit weight (original constant)
    else:
        beta = 1.5 * 64       # 8-bit weight
    Wm = beta / (2**(bits_W-1))
    scale = 2 ** round(np.log2(Wm/limit))
    scale = max(scale, 1.0)
    limit = max(Wm, limit)
    #scale_dict[name] = scale
    #print(scale)
    return limit,scale

# [INIT FIX] scale_limit() ties the INITIAL weight range to the weight
# bit-width, so changing wl_weight silently changes the initialisation:
#   wl_weight=16 -> limit 0.125, forward gain 1.0   (correctly scaled)
#   wl_weight=8  -> limit 0.750, forward gain 6.0   (6x too large)
# That makes an "8-bit QAT" run start from a badly-scaled network, which costs
# far more accuracy than the quantisation itself.  Setting this override
# decouples the init bit-width from the quantisation bit-width, so an 8-bit run
# can start from the same well-scaled weights as the FP reference.
INIT_BITS_OVERRIDE = None


def wage_init_(tensor, bits_W, factor=2.0, mode="fan_in"):
    if INIT_BITS_OVERRIDE is not None:
        bits_W = INIT_BITS_OVERRIDE
    if mode != "fan_in":
        raise NotImplementedError("support only wage normal")

    dimensions = tensor.ndimension()
    if dimensions < 2: raise ValueError("tensor at least is 2d")
    elif dimensions == 2: fan_in = tensor.size(1)
    elif dimensions > 2:
        num_input_fmaps = tensor.size(1)
        receptive_field_size = 1
        if tensor.dim() > 2:
            receptive_field_size = tensor[0][0].numel()
        fan_in = num_input_fmaps * receptive_field_size
    # This is a magic number, copied
    float_limit = math.sqrt(3 * factor / fan_in)
    quant_limit,scale = scale_limit(float_limit, bits_W)
    tensor.data.uniform_(-quant_limit, quant_limit)
    print("fan_in {:6d}, float_limit {:.6f}, quant limit {}, scale {}".format(fan_in, float_limit, quant_limit, scale))
    return scale
    #import pdb; pdb.set_trace()
