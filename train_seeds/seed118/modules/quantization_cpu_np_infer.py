import torch
import torch.nn as nn
import torch.nn.functional as F
from utee import wage_initializer,wage_quantizer
import numpy as np

class QConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False,logger = None,clip_weight = False,wage_init=False,quantize_weight= False,clip_output =False,quantize_output = False,
                 wl_input =8,wl_activate=8,wl_error=8,wl_weight= 8,inference=0,onoffratio=10,cellBit=1,subArray=128,ADCprecision=5,vari=0,t=0,v=0,detect=0,target=0,debug = 0, name = 'Qconv' ):
        super(QConv2d, self).__init__(in_channels, out_channels, kernel_size,
                                      stride, padding, dilation, groups, bias)
        self.logger = logger
        self.clip_weight = clip_weight
        self.wage_init = wage_init
        self.quantize_weight = quantize_weight
        self.clip_output = clip_output
        self.debug = debug
        self.wl_weight = wl_weight
        self.quantize_output = quantize_output
        self.wl_activate = wl_activate
        self.wl_error = wl_error
        self.wl_input = wl_input
        self.inference = inference
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.vari = vari
        self.t = t
        self.v = v
        self.detect = detect
        self.target = target
        self.name = name
        self.scale  = wage_initializer.wage_init_(self.weight, self.wl_weight, factor=1.0)

    def forward(self, input):
        
        weight1 = self.weight * self.scale + (self.weight - self.weight * self.scale).detach()
        weight = weight1 + (wage_quantizer.Q_w(weight1,self.wl_weight) -weight1).detach()
        outputOrignal= F.conv2d(input, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

        bitWeight = int(self.wl_weight)
        bitActivation = int(self.wl_input)

        if self.inference == 1:
            # retention
            weight = wage_quantizer.Retention(weight,self.t,self.v,self.detect,self.target)
            # set parameters for Hardware Inference
            onoffratio = self.onoffratio
            upper = 1
            lower = 1/onoffratio
        
            output = torch.zeros_like(outputOrignal)
            del outputOrignal
            cellRange = 2**self.cellBit   # cell precision is 4
        
            # Now consider on/off ratio
            dummyP = torch.zeros_like(weight)
            dummyP[:,:,:,:] = (cellRange-1)*(upper+lower)/2

            for i in range (3):
                for j in range (3):
                    # need to divide to different subArray
                    numSubArray = int(weight.shape[1]/self.subArray)
                    # cut into different subArrays
                    if numSubArray == 0:
                        mask = torch.zeros_like(weight)
                        mask[:,:,i,j] = 1
                        if weight.shape[1] == 3:
                            # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                            X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                            outputP = torch.zeros_like(output)
                            outputD = torch.zeros_like(output)
                            for k in range (int(bitWeight/self.cellBit)):
                                remainder = torch.fmod(X_decimal, cellRange)*mask
                                X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                                # Now also consider weight has on/off ratio effects
                                # Here remainder is the weight mapped to Hardware, so we introduce on/off ratio in this value
                                # the range of remainder is [0, cellRange-1], we truncate it to [lower, upper]
                                remainderQ = (upper-lower)*(remainder-0)+(cellRange-1)*lower   # weight cannot map to 0, but to Gmin
                                remainderQ = remainderQ + torch.normal(0., torch.full(remainderQ.size(),self.vari, device='cuda'))
                                outputPartial= F.conv2d(input, remainderQ*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                outputDummyPartial= F.conv2d(input, dummyP*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                scaler = cellRange**k
                                outputP = outputP + outputPartial*scaler*2/(1-1/onoffratio)
                                outputD = outputD + outputDummyPartial*scaler*2/(1-1/onoffratio)
                            outputP = outputP - outputD
                            output = output + outputP
                        else:
                            # quantize input into binary sequence
                            inputQ = torch.round((2**bitActivation - 1)/1 * (input-0) + 0)
                            outputIN = torch.zeros_like(output)
                            for z in range(bitActivation):
                                inputB = torch.fmod(inputQ, 2)
                                inputQ = torch.round((inputQ-inputB)/2)
                                outputP = torch.zeros_like(output)
                                # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                                X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                                outputD = torch.zeros_like(output)
                                for k in range (int(bitWeight/self.cellBit)):
                                    remainder = torch.fmod(X_decimal, cellRange)*mask
                                    X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                                    # Now also consider weight has on/off ratio effects
                                    # Here remainder is the weight mapped to Hardware, so we introduce on/off ratio in this value
                                    # the range of remainder is [0, cellRange-1], we truncate it to [lower, upper]
                                    remainderQ = (upper-lower)*(remainder-0)+(cellRange-1)*lower   # weight cannot map to 0, but to Gmin
                                    remainderQ = remainderQ + remainderQ*torch.normal(0., torch.full(remainderQ.size(),self.vari, device='cuda'))
                                    outputPartial= F.conv2d(inputB, remainderQ*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                    outputDummyPartial= F.conv2d(inputB, dummyP*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                    # Add ADC quanization effects here !!!
                                    outputPartialQ = wage_quantizer.LinearQuantizeOut(outputPartial, self.ADCprecision)
                                    outputDummyPartialQ = wage_quantizer.LinearQuantizeOut(outputDummyPartial, self.ADCprecision)
                                    scaler = cellRange**k
                                    outputP = outputP + outputPartialQ*scaler*2/(1-1/onoffratio)
                                    outputD = outputD + outputDummyPartialQ*scaler*2/(1-1/onoffratio)
                                scalerIN = 2**z
                                outputIN = outputIN + (outputP - outputD)*scalerIN
                            output = output + outputIN/(2**bitActivation)
                    else:
                        # quantize input into binary sequence
                        inputQ = torch.round((2**bitActivation - 1)/1 * (input-0) + 0)
                        outputIN = torch.zeros_like(output)
                        for z in range(bitActivation):
                            inputB = torch.fmod(inputQ, 2)
                            inputQ = torch.round((inputQ-inputB)/2)
                            outputP = torch.zeros_like(output)
                            for s in range(numSubArray):
                                mask = torch.zeros_like(weight)
                                mask[:,(s*self.subArray):(s+1)*self.subArray, i, j] = 1
                                # after get the spacial kernel, need to transfer floating weight [-1, 1] to binarized ones
                                X_decimal = torch.round((2**bitWeight - 1)/2 * (weight+1) + 0)*mask
                                outputSP = torch.zeros_like(output)
                                outputD = torch.zeros_like(output)
                                for k in range (int(bitWeight/self.cellBit)):
                                    remainder = torch.fmod(X_decimal, cellRange)*mask
                                    X_decimal = torch.round((X_decimal-remainder)/cellRange)*mask
                                    # Now also consider weight has on/off ratio effects
                                    # Here remainder is the weight mapped to Hardware, so we introduce on/off ratio in this value
                                    # the range of remainder is [0, cellRange-1], we truncate it to [lower, upper]*(cellRange-1)
                                    remainderQ = (upper-lower)*(remainder-0)+(cellRange-1)*lower   # weight cannot map to 0, but to Gmin
                                    remainderQ = remainderQ + remainderQ*torch.normal(0., torch.full(remainderQ.size(),self.vari, device='cuda'))
                                    outputPartial= F.conv2d(inputB, remainderQ*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                    outputDummyPartial= F.conv2d(inputB, dummyP*mask, self.bias, self.stride, self.padding, self.dilation, self.groups)
                                    # Add ADC quanization effects here !!!
                                    outputPartialQ = wage_quantizer.LinearQuantizeOut(outputPartial, self.ADCprecision)
                                    outputDummyPartialQ = wage_quantizer.LinearQuantizeOut(outputDummyPartial, self.ADCprecision)
                                    scaler = cellRange**k
                                    outputSP = outputSP + outputPartialQ*scaler*2/(1-1/onoffratio)
                                    outputD = outputD + outputDummyPartialQ*scaler*2/(1-1/onoffratio)
                                    if (weight.shape[0]==256) & (weight.shape[1]==128):
                                        weightMatrix = (remainderQ*mask).cpu().data.numpy()
                                        weight_file_name = './layer_record/weightForLayer3_subarray'+str(s)+'_weightBitNo_'+str(k)+".csv"
                                        cout = weightMatrix.shape[0]
                                        weight_matrix = weightMatrix.reshape(cout,-1).transpose()
                                        np.savetxt(weight_file_name, weight_matrix, delimiter=",", fmt='%10.5f')
                                # !!! Important !!! the dummy need to be multiplied by a ratio
                                outputSP = outputSP - outputD  # minus dummy column
                                outputP = outputP + outputSP
                            scalerIN = 2**z
                            outputIN = outputIN + outputP*scalerIN
                        output = output + outputIN/(2**bitActivation)
            output = output/(2**bitWeight)   # since weight range was convert from [-1, 1] to [-256, 256]
        else:
            # original WAGE QCov2d
            weight1 = self.weight * self.scale + (self.weight - self.weight * self.scale).detach()
            weight = weight1 + (wage_quantizer.Q_w(weight1,self.wl_weight) -weight1).detach()
            output= F.conv2d(input, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        output = output/self.scale
        output = wage_quantizer.WAGEQuantizer_f(output, self.wl_activate, self.wl_error)
        
        return output


class QLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False,logger = None,clip_weight = False,wage_init=False,quantize_weight= False,clip_output =False,quantize_output = False,
	             wl_input =8,wl_activate=8,wl_error=8,wl_weight= 8,inference=0,onoffratio=10,cellBit=1,subArray=128,ADCprecision=5,vari=0,t=0,v=0,detect=0,target=0,debug = 0, name ='Qlinear' ):
        super(QLinear, self).__init__(in_features, out_features, bias)
        self.logger = logger
        self.clip_weight = clip_weight
        self.wage_init = wage_init
        self.quantize_weight = quantize_weight
        self.clip_output = clip_output
        self.debug = debug
        self.wl_weight = wl_weight
        self.quantize_output = quantize_output
        self.wl_activate = wl_activate
        self.wl_input = wl_input
        self.wl_error = wl_error
        self.inference = inference
        self.onoffratio = onoffratio
        self.cellBit = cellBit
        self.subArray = subArray
        self.ADCprecision = ADCprecision
        self.vari = vari
        self.t = t
        self.v = v
        self.detect = detect
        self.target = target
        self.name = name
        self.scale  = wage_initializer.wage_init_(self.weight, self.wl_weight, factor=1.0)

    def forward(self, input):

        weight1 = self.weight * self.scale + (self.weight - self.weight * self.scale).detach()
        weight = weight1 + (wage_quantizer.Q_w(weight1,self.wl_weight) -weight1).detach()
        outputOrignal = F.linear(input, weight, self.bias)
        output = torch.zeros_like(outputOrignal)

        bitWeight = int(self.wl_weight)
        bitActivation = int(self.wl_input)

        if self.inference == 1:
            # ----------------------------------------------------------------------
            # RRAM crossbar emulation of the quantised linear layer.
            #
            # FIX (accuracy collapse to ~10% at inference / sweep):
            #   The original implementation assumed both the quantised weight and the
            #   input activation already lived in the WAGE range [-1, 1] (true for the
            #   original ReLU CNN).  This Vision Transformer is QAT-trained with Adam +
            #   LayerNorm + residual connections, so its quantised weights span roughly
            #   +/-6 and its activations +/-20.  Feeding those into the old fixed-point
            #   decomposition —  round((2^bitWeight-1)/2*(weight+1))  and
            #   round((2^bitActivation-1)*input)  carried over only `bitActivation`
            #   bit-planes — overflowed silently through torch.fmod: out-of-range
            #   weights wrapped to the wrong conductance level (55-84% of them) and
            #   out-of-range activations were truncated to their low 8 bits.  Every
            #   layer produced garbage and accuracy fell to chance, even though the
            #   inference=0 path (used during training/eval) gave >85%.
            #
            #   The crossbar is now driven on PER-TENSOR-NORMALISED operands, exactly as
            #   a real analog tile with an input scaling factor (DAC full-scale = max|x|)
            #   and a weight scaling factor (conductance full-scale = max|W|).  The
            #   normalised operands are guaranteed to lie in [-1, 1]; the digital result
            #   is rescaled by both full-scales at the end.  Enough cellBit-wide cells
            #   are allocated to preserve the trained weight precision, and the ADC is
            #   modelled range-adaptively on the accumulated column current (one
            #   conversion per sub-array per input bit-plane) instead of clipping each
            #   partial sum to [-1, 1].
            #
            #   `weight` here already equals Q(self.weight) — the straight-through value
            #   computed above (self.scale only affects the gradient, not the forward
            #   value), i.e. the SAME weight the inference=0 path multiplies, so the two
            #   paths agree in the ideal-device limit.
            # ----------------------------------------------------------------------
            weight = wage_quantizer.Retention(weight, self.t, self.v, self.detect, self.target)
            onoffratio = self.onoffratio
            upper = 1.0
            lower = 1.0 / onoffratio
            cellRange = 2 ** self.cellBit

            # Per-tensor full-scales -> normalise both operands into [-1, 1].
            wMax = weight.abs().max().clamp(min=1e-8)
            iMax = input.abs().max().clamp(min=1e-8)
            w_n  = weight / wMax
            in_n = input / iMax

            # Cells needed to hold the normalised weight at its trained precision;
            # +2 bits of margin keeps the grid-alignment rounding error below 1 LSB.
            nbits = max(2 * self.cellBit,
                        int(np.ceil(np.log2(4.0 * wMax.item() + 1.0))) + 2)
            nbits = int(np.ceil(nbits / self.cellBit) * self.cellBit)
            numCell = nbits // self.cellBit

            dummyP = torch.zeros_like(weight)
            dummyP[:, :] = (cellRange - 1) * (upper + lower) / 2

            sub = self.subArray
            numSubArray = max(1, weight.shape[1] // sub)

            # Signed input bit-plane decomposition.  After normalisation
            # |inputQ| <= 2^bitActivation - 1, so torch.fmod reconstructs the signed
            # value exactly (negative digits sum correctly).
            inputQ = torch.round((2 ** bitActivation - 1) * in_n)
            output = torch.zeros_like(outputOrignal)
            for z in range(bitActivation):
                inputB = torch.fmod(inputQ, 2)
                inputQ = torch.round((inputQ - inputB) / 2)
                outputP = torch.zeros_like(outputOrignal)
                for s in range(numSubArray):
                    mask = torch.zeros_like(weight)
                    hi = weight.shape[1] if s == numSubArray - 1 else (s + 1) * sub
                    mask[:, s * sub:hi] = 1
                    # Map normalised weight [-1, 1] -> unsigned integer levels [0, 2^nbits-1].
                    X_decimal = torch.round((2 ** nbits - 1) / 2 * (w_n + 1)) * mask
                    outputSP = torch.zeros_like(outputOrignal)
                    outputD  = torch.zeros_like(outputOrignal)
                    for k in range(numCell):
                        remainder = torch.fmod(X_decimal, cellRange) * mask
                        X_decimal = torch.round((X_decimal - remainder) / cellRange) * mask
                        # On/off-ratio conductance mapping: levels [0, cellRange-1] -> [Gmin, Gmax].
                        remainderQ = (upper - lower) * remainder + (cellRange - 1) * lower
                        if self.vari > 0:
                            remainderQ = remainderQ + remainderQ * torch.normal(
                                0., torch.full(remainderQ.size(), self.vari, device=remainderQ.device))
                        outputPartial = F.linear(inputB, remainderQ * mask)
                        outputDummyPartial = F.linear(inputB, dummyP * mask)
                        scaler = cellRange ** k
                        outputSP = outputSP + outputPartial * scaler * 2 / (1 - 1 / onoffratio)
                        outputD  = outputD  + outputDummyPartial * scaler * 2 / (1 - 1 / onoffratio)
                    net = outputSP - outputD          # subtract dummy column -> signed result
                    # ADC digitises the accumulated column current (range-adaptive).
                    if self.ADCprecision > 0:
                        amax = net.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-9)
                        step = amax / (2 ** (self.ADCprecision - 1) - 1)
                        net = torch.round(net / step) * step
                    outputP = outputP + net
                output = output + outputP * (2 ** z)
            # Undo bit-plane / cell scaling and the two per-tensor full-scales,
            # leaving F.linear(input, weight) so the shared "/ self.scale" tail matches
            # the inference=0 path.
            output = output / (2 ** nbits) / (2 ** bitActivation - 1) * iMax * wMax
            if self.bias is not None:
                output = output + self.bias
        else:
            # original WAGE QCov2d
            weight1 = self.weight * self.scale + (self.weight - self.weight * self.scale).detach()
            weight = weight1 + (wage_quantizer.Q_w(weight1,self.wl_weight) -weight1).detach()
            output = F.linear(input, weight, self.bias)
        
        output = output/self.scale
        output = wage_quantizer.WAGEQuantizer_f(output,self.wl_activate, self.wl_error)
        
        return output

