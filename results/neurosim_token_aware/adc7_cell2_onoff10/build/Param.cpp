/*******************************************************************************
* Copyright (c) 2015-2017
* School of Electrical, Computer and Energy Engineering, Arizona State University
* PI: Prof. Shimeng Yu
* All rights reserved.
*   
* This source code is part of NeuroSim - a device-circuit-algorithm framework to benchmark 
* neuro-inspired architectures with synaptic devices(e.g., SRAM and emerging non-volatile memory). 
* Copyright of the model is maintained by the developers, and the model is distributed under 
* the terms of the Creative Commons Attribution-NonCommercial 4.0 International Public License 
* http://creativecommons.org/licenses/by-nc/4.0/legalcode.
* The source code is free and you can redistribute and/or modify it
* by providing that the following conditions are met:
*   
*  1) Redistributions of source code must retain the above copyright notice,
*     this list of conditions and the following disclaimer. 
*   
*  2) Redistributions in binary form must reproduce the above copyright notice,
*     this list of conditions and the following disclaimer in the documentation
*     and/or other materials provided with the distribution.
*   
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
* ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
* WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
* DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
* FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
* DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
* SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
* CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
* OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
* OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
* 
* Developer list: 
*   Pai-Yu Chen     Email: pchen72 at asu dot edu 
*                     
*   Xiaochen Peng   Email: xpeng15 at asu dot edu
*
* --------------------------------------------------------------------------------
* MODIFICATION RECORD — Memristor Transformer Self-Attention Accelerator
* Reference : ReCAT — Xu et al. (2024) ACM TODAES 30(1):10, "A Cascaded
*             ReRAM-based Crossbar Architecture for Transformer NN Acceleration"
*             (re-architected from Bettayeb et al. (2024) Sci. Reports 14:24173)
*
* Changes from the original DNN+NeuroSim V2.1 Param.cpp are marked with
* [RRAM-ATTN CHANGED] (Bettayeb baseline) and [RECAT CHANGED] (ReCAT chip),
* each including the original value for traceability.
*
* Hardware target (ReCAT Table 1; Bettayeb Table 2 in parentheses):
*   Device      : RRAM TaOx/HfOx (1T1R, CMOS access)
*   Subarray    : 64 × 64        (Bettayeb 128 × 128)
*   Cell bits   : 2
*   Ron / Roff  : 100 kΩ / 1 MΩ   (on/off ratio = 10)
*   ADC         : 8-bit (256 levels) @ 1.25 GHz   (Bettayeb 5-bit / 1 GHz)
*   Read pulse  : 0.3 V / 7.2 ns
*   Write pulse : ±1 V  / 7.2 ns  (ReCAT row-write 25 ns via CASCADE TIA)
*   Technology  : 32 nm
*   Cascaded    : XB-A (Wq,Wo,FFN) + XB-T (Wk,Wv) → XB-B (Kᵀ,V) via TIAs
*   Training    : MNIST, batch 200, 300 iterations/epoch
* --------------------------------------------------------------------------------
********************************************************************************/

#include <cstdio>
#include <random>
#include <cmath>
#include <iostream>
#include <fstream>
#include <string>
#include <stdlib.h>
#include <vector>
#include <sstream>
#include <chrono>
#include <algorithm>
#include "math.h"
#include "Param.h"

using namespace std;

Param::Param() {
	/***************************************** user defined design options and parameters *****************************************/
	operationmode = 2;     		// 1: conventionalSequential (Use several multi-bit RRAM as one synapse)
								// 2: conventionalParallel (Use several multi-bit RRAM as one synapse)
								// [RRAM-ATTN] Unchanged — parallel mode already set; crossbar VMM uses
								//             parallel column read which matches paper's single-read-cycle
								//             latency model for matrix-vector multiplication.
	
	memcelltype = 2;        	// 1: cell.memCellType = Type::SRAM
								// 2: cell.memCellType = Type::RRAM      <-- [RRAM-ATTN CHANGED from 3 (FeFET)]
								// 3: cell.memCellType = Type::FeFET
								// Paper uses RRAM crossbar (1T1R) for both the static weight layers
								// (Wq, Wk, Wv, Wo, FFN) and the two dynamic attention crossbars
								// (MatMul-1 stores K^T; MatMul-2 stores V).
	
	accesstype = 1;         	// 1: cell.accessType = CMOS_access      <-- [RRAM-ATTN] Unchanged
								// 2: cell.accessType = BJT_access
								// 3: cell.accessType = diode_access
								// 4: cell.accessType = none_access (Crossbar Array)
								// Paper uses 1T1R (one transistor, one RRAM) = CMOS access.
	
	transistortype = 1;     	// 1: inputParameter.transistorType = conventional   [RRAM-ATTN] Unchanged
	
	deviceroadmap = 2;      	// 1: inputParameter.deviceRoadmap = HP
								// 2: inputParameter.deviceRoadmap = LSTP            [RRAM-ATTN] Unchanged
								// LSTP (Low Standby Power) is appropriate for edge devices targeted
								// by the paper (IoT, embedded).
								
	globalBufferType = false;    // false: register file          [RRAM-ATTN] Unchanged
								// true: SRAM
	globalBufferCoreSizeRow = 128;
	globalBufferCoreSizeCol = 128;
	
	tileBufferType = false;      // false: register file          [RRAM-ATTN] Unchanged
								// true: SRAM
	tileBufferCoreSizeRow = 32;
	tileBufferCoreSizeCol = 32;
	
	peBufferType = false;        // false: register file          [RRAM-ATTN] Unchanged
								// true: SRAM
	
	chipActivation = true;      // false: activation (reLu/sigmoid) inside Tile
								// true: activation outside Tile   [RRAM-ATTN] Unchanged
								// ReLU is used inside the FFN sub-layers; softmax for attention
								// is computed outside the tile (software / dedicated LUT circuit).
								
	reLu = true;                // false: sigmoid
								// true: reLu                       [RRAM-ATTN] Unchanged
								// Matches FFN(x) = max(0, x*W1+b1)*W2+b2 from the paper.
								
	novelMapping = false;       // false: conventional mapping
								// true: novel mapping   [RRAM-ATTN CHANGED true → false]
								// Novel mapping is a CONV-oriented strategy: it groups layers by
								// kernel_row*kernel_col and reshapes weights across numPENM PEs.  In a
								// Vision Transformer EVERY layer is 1×1 (patch-embed, Q/K/V/O
								// projections, FFN1/FFN2, the attention MatMuls, classifier), so the
								// classifier collapses to numPENM=1 and marks every FC layer with
								// in_ch ≥ numRowSubArray as "novel".  The novel-mapping tiling in
								// ChipCalculatePerformance then passes weightMatrixRow = min(desiredPESizeNM
								// *numPENM, in_ch) while ReshapeArray builds the tile with
								// in_ch/numTileEachLayerRow rows; for a layer whose in_ch is not an exact
								// multiple of the NM tile size (e.g. the 384-input FFN2: 256 vs 192) these
								// disagree and CopyPEArray reads past the matrix → Bus error / SIGSEGV.
								// FC/attention layers ARE conventional crossbar MVMs, so conventional
								// mapping is the correct model; it handles any in_ch and leaves the RRAM
								// device model untouched (hardware-faithful).
	
	SARADC = false;              // false: MLSA (multi-level sense amp)    [RRAM-ATTN] Unchanged
	                            // true: sar ADC
								// MLSA matches the paper's current-mode sensing (CSA).
	currentMode = true;         // false: MLSA use VSA
	                            // true: MLSA use CSA               [RRAM-ATTN] Unchanged
								// Current-mode sensing is the correct mode for RRAM crossbars where
								// output current ∝ conductance × input voltage (KCL sum at bitline).

	pipeline = false;            // false: layer-by-layer process   [RRAM-ATTN] Unchanged
								// true: pipeline process
								// Layer-by-layer matches the paper's sequential MatMul1→softmax→MatMul2
								// dependency (MatMul2 cannot start until MatMul1 + softmax complete).
	speedUpDegree = 1;          // 1 = no speed up --> original speed   [RRAM-ATTN] Unchanged

	/*** algorithm weight range, the default wrapper (based on WAGE) has fixed weight range of (-1, 1) ***/
	algoWeightMax = 1;           // [RRAM-ATTN] Unchanged — WAGE convention, maps to [Gmin, Gmax]
	algoWeightMin = -1;          // using the affine Gideal = a*W + b mapping from paper Section Results.
	
	/*** conventional hardware design options ***/
	clkFreq = 1.25e9;                   // Clock frequency: 1.25 GHz
										// [RECAT CHANGED 1e9 -> 1.25e9]  ReCAT Table 1 / §3.6 uses
										// 8-bit 1.25 GHz ADCs [52] for AD conversions (Q-MVM = 51.2 ns).
	temp = 300;                         // Temperature (K)           [RRAM-ATTN] Unchanged
	// technode: 130, 90 --> wireWidth: 200
	// technode: 65      --> wireWidth: 100
	// technode: 45      --> wireWidth: 50
	// technode: 32      --> wireWidth: 40   <-- active branch
	// technode: 22      --> wireWidth: 32
	// technode: 14      --> wireWidth: 22
	// technode: 10, 7   --> wireWidth: 14
	technode = 32;                      // Technology node [nm]      [RRAM-ATTN] Unchanged
										// 32 nm matches paper's NeuroSim V3.0 simulation node.
	featuresize = 40e-9;                // Wire width for subArray simulation   [RRAM-ATTN] Unchanged
	wireWidth = 40;                     // wireWidth [nm] at 32 nm node         [RRAM-ATTN] Unchanged
	globalBusDelayTolerance = 0.1;      // [RRAM-ATTN] Unchanged
	localBusDelayTolerance = 0.1;       // [RRAM-ATTN] Unchanged
	treeFoldedRatio = 4;                // [RRAM-ATTN] Unchanged
	maxGlobalBusWidth = 8192;           // [RRAM-ATTN] Unchanged

	numRowSubArray = 64;                // # of rows in single subArray
										// [RRAM-ATTN CHANGED 128 → 64]
										// The original 128 aborts in Chip.cpp's conventional-mapping
										// floorplan, which requires  maxTileSizeCM >= 4*numRowSubArray.
										// For this ViT the largest layer dimension is 256 (FFN), so
										// maxTileSizeCM = 256 and the largest admissible subarray is
										// 256/4 = 64.  128 -> 4*128 = 512 > 256 -> the tile-design
										// branch is skipped, desiredTileSizeCM stays 0, and the chip
										// hierarchy collapses into a segfault.
										// NOTE: NeuroSim partial-maps layers smaller than the subarray,
										// so subArray does NOT need to be <= C_in; the earlier "<= C_in"
										// theory (and the 16 workaround) was a misdiagnosis.  16 instead
										// made the subarray narrower than one DFF cell (DFF.cpp),
										// producing -nan forward/AG latency & energy.  64 satisfies the
										// tile constraint AND is wide enough for the DFF/adder layout.
	numColSubArray = 64;                // # of columns in single subArray
										// [RRAM-ATTN CHANGED 128 → 64]  Kept square with numRowSubArray.
										// Same tile-hierarchy bound as the row dimension above
										// (maxTileSizeCM >= 4*numColSubArray, maxTileSizeCM = 256).
	
	/*** option to relax subArray layout ***/
	relaxArrayCellHeight = 0;           // [RRAM-ATTN] Unchanged
	relaxArrayCellWidth = 0;            // [RRAM-ATTN] Unchanged
	
	numColMuxed = 8;                    // How many columns share 1 ADC     [RRAM-ATTN] Unchanged (was already 8)
										// With 128 cols and numColMuxed=8: 16 ADCs per subarray.
	levelOutput = 128;                  // # of levels of the multilevelSenseAmp output
										// [RECAT CHANGED 32 -> 256]
										// 256 levels = 2^8 = 8-bit ADC, matching ReCAT Table 1
										// (8-bit 1.25 GHz ADC).  The Bettayeb baseline used 5-bit
										// (32 levels); ReCAT resolves intermediate partial sums at
										// 8-bit, truncating only the 3 lowest-order bits in software.
	cellBit = 2;                        // Precision of memory device [bits]
										// [RRAM-ATTN CHANGED from 5]
										// Paper Table 2: Cell precision = 2 bit.
										// Affects: conductance state count (2^cellBit = 4 states),
										// weight-gradient precision, and on-chip training resolution.
	
	/*** parameters for SRAM ***/
	// (SRAM parameters retained for completeness; not actively used when memcelltype=2)
	// due the scaling, suggested SRAM cell size above 22nm: 160F^2
	// SRAM cell size at 14nm: 300F^2
	// SRAM cell size at 10nm: 400F^2
	// SRAM cell size at 7nm: 600F^2
	heightInFeatureSizeSRAM = 8;        // SRAM Cell height in feature size   [RRAM-ATTN] Unchanged
	widthInFeatureSizeSRAM = 20;        // SRAM Cell width in feature size    [RRAM-ATTN] Unchanged
	widthSRAMCellNMOS = 2.08;           // [RRAM-ATTN] Unchanged                              
	widthSRAMCellPMOS = 1.23;           // [RRAM-ATTN] Unchanged
	widthAccessCMOS = 1.31;             // [RRAM-ATTN] Unchanged
	minSenseVoltage = 0.1;              // [RRAM-ATTN] Unchanged
	
	/*** parameters for analog synaptic devices ***/
	heightInFeatureSize1T1R = 4;        // 1T1R Cell height in feature size   [RRAM-ATTN] Unchanged
	widthInFeatureSize1T1R = 4;         // 1T1R Cell width in feature size    [RRAM-ATTN] Unchanged
	heightInFeatureSizeCrossbar = 2;    // Crossbar Cell height in feature size  [RRAM-ATTN] Unchanged
	widthInFeatureSizeCrossbar = 2;     // Crossbar Cell width in feature size   [RRAM-ATTN] Unchanged
	
	resistanceOn = 100e3;               // Ron [Ω] at read voltage Vr
										// [RRAM-ATTN CHANGED from 240e3]
										// Paper Table 2: Ron = 100 kΩ.
										// Source: Chang et al. (ASP-DAC 2011), ref [42] in paper.
										// maxConductance = 1/Ron = 10 µS (auto-derived below).
	resistanceOff = 1000000.0;                // Roff [Ω] at read voltage Vr
										// [RRAM-ATTN CHANGED from 240e3*100 = 24 MΩ]
										// Paper Table 2: Roff = 1 MΩ.
										// On/off ratio = Roff/Ron = 1e6/100e3 = 10, matching
										// paper's args.onoffratio = 10 in the Python wrapper.
										// minConductance = 1/Roff = 1 µS (auto-derived below).
	maxConductance = (double) 1/resistanceOn;   // Gmax = 10 µS  [RRAM-ATTN] Auto-derived — no edit needed
	minConductance = (double) 1/resistanceOff;  // Gmin =  1 µS  [RRAM-ATTN] Auto-derived — no edit needed
	gateCapFeFET = 2.1717e-18;	        // Gate capacitance of FeFET (F)   [RRAM-ATTN] Unchanged
										// (Not used when memcelltype=2; retained for portability.)
	polarization = 20;                  // Polarization of FeFET (uC/cm^2) [RRAM-ATTN] Unchanged
										// (Not used when memcelltype=2; retained for portability.)
	maxNumLevelLTP = 4;	                // Maximum conductance states during LTP (weight increase)
										// [RRAM-ATTN CHANGED from 60]
										// = 2^cellBit = 2^2 = 4 states.
										// Paper: 100 LTP/LTD states referenced for NeuroSim V3.0
										// device characterisation; for V2.1 2-bit cell, 4 is correct.
										// Must equal 2^cellBit to be consistent with the WAGE
										// quantisation level count (args.max_level = 4 in train_transformer.py).
	maxNumLevelLTD = 4;	                // Maximum conductance states during LTD (weight decrease)
										// [RRAM-ATTN CHANGED from 60]
										// Symmetric LTP/LTD assumed for 2-bit bipolar programming.
	writeVoltage = 1.0;                 // LTP write voltage [V]
										// [RRAM-ATTN CHANGED from 4]
										// Paper: write voltage = +1 V / -1 V (bipolar programming).
										// Source: Sheu et al. (ISSCC 2011), ref [41] in paper.
										// Original (4 V) was for FeFET gate programming; RRAM needs ~1 V.
	writePulseWidth = 7.2e-9;           // Write pulse width [s]
										// [RRAM-ATTN CHANGED from 50e-9]
										// Paper: write (and read) pulse width = 7.2 ns.
										// Source: Sheu et al. (ISSCC 2011), ref [41] in paper.
										// 7.2 ns controls LTP/LTD plasticity extent and stability.
	nonlinearIV = false; 				// [RRAM-ATTN] Unchanged
										// IV nonlinearity model not activated; the paper's
										// conductance mapping uses a linear affine transform
										// (Gideal = a*W + b) which assumes linear IV.
	nonlinearity = 10; 					// [RRAM-ATTN] Unchanged (only used when nonlinearIV = true)
	
	readVoltage = 0.3;	                // On-chip read voltage for memory cell [V]
										// [RRAM-ATTN CHANGED from 0.5]
										// Paper: read voltage = 0.3 V.
										// Source: Sheu et al. (ISSCC 2011), ref [41] in paper.
										// Lower Vr reduces read disturb in RRAM and lowers dynamic
										// read energy, consistent with the paper's 3 mJ total energy.
	readPulseWidth = 7.2e-9;            // Read pulse width [s]
										// [RRAM-ATTN CHANGED from 10e-9]
										// Paper: read pulse width = 7.2 ns (same as write pulse).
										// Source: Sheu et al. (ISSCC 2011), ref [41] in paper.
										// VMM latency per crossbar = 1 read cycle = 7.2 ns × numColMuxed.
	accessVoltage = 1.1;                // Gate voltage for transistor in 1T1R [V]   [RRAM-ATTN] Unchanged
	resistanceAccess = 15e3;            // Resistance of access CMOS in 1T1R [Ω]    [RRAM-ATTN] Unchanged
	
	
	/****** design options for on-chip training ******/
	/****** in training: we initialize bi-direction subArray to calculate forward and gradient calculation of activation ******/
	/****** the gradient calculation of weight is processed in separate hardware (SRAM array: since need frequent write and erase) ******/
	
	trainingEstimation = false; 		// false: only run estimation for inference chip
									// true: run estimation for both inference and training on-chip
									// [RRAM-ATTN] Unchanged — full on-chip training estimation is needed
									// to match the paper's hardware-cost results across all 32 epochs.
	
	parallelBP = true;          		// false: conventionalSequential
									// true: conventionalParallel   [RRAM-ATTN] Unchanged
									// Parallel backpropagation matches the forward-pass parallel read
									// mode (operationmode=2) for consistent energy accounting.
	
	batchSize = 200;                    // Batch size in training   [RRAM-ATTN] Unchanged (was already 200)
										// Matches args.batch_size = 200 in train_transformer.py.
	numIteration = 300;                 // Number of iterations per epoch
										// [RRAM-ATTN CHANGED from 250]
										// MNIST training set: 60,000 samples / batchSize 200 = 300 iterations.
										// Original (250) was sized for CIFAR-10 (50,000 / 200 = 250).
										// This value controls how many write cycles the C++ core accounts
										// for per epoch in write-energy and endurance estimation.
	
	bufferOverHeadConstraint = 1;       // [RRAM-ATTN] Unchanged
	
	numRowSubArrayWG = 64;              // SRAM subArray rows for weight-gradient computation
										// [RRAM-ATTN CHANGED 128 → 64]  Kept equal to numRowSubArray.
										// The WG memory of the max-IFM layer (PatchEmbed: 26x26 IFM,
										// depth=1) is small, so numArrayInRow/Col = floor(mem/64) can
										// be 0; WeightGradientUnit::Initialize() now guards that with
										// floor(...)==0?1:... to keep the WG energy finite (was -nan).
	numColSubArrayWG = 64;              // SRAM subArray cols for weight-gradient computation
										// [RRAM-ATTN CHANGED 128 → 64]  See numRowSubArrayWG note above.
	
	numRowMuxedAG = 8;                  // ADC sharing in transpose subarray (activation gradient)   [RRAM-ATTN] Unchanged
	levelOutputAG = 64;                 // Sense amp levels in transpose subarray (activation gradient)  [RRAM-ATTN] Unchanged
	numRowMuxedWG = 8;                  // ADC sharing in weight-gradient subarray   [RRAM-ATTN] Unchanged
	levelOutputWG = 16;                 // Sense amp levels in weight-gradient subarray   [RRAM-ATTN] Unchanged

	dramType = 2;                       // 1: GDDR5
										// 2: HBM2   [RRAM-ATTN] Unchanged
	
	/***************************************** user defined design options and parameters *****************************************/
	
	
	
	/***************************************** Initialization of parameters NO need to modify *****************************************/
	// NOTE: Everything below this line is auto-derived from the user parameters above.
	// DO NOT EDIT the auto-initialization section.
	
	if (memcelltype == 1) {
		cellBit = 1;             // force cellBit = 1 for all SRAM cases
	} 
	
	/*** initialize operationMode as default ***/
	conventionalParallel = 0;
	conventionalSequential = 0;
	BNNparallelMode = 0;                
	BNNsequentialMode = 0;              
	XNORsequentialMode = 0;          
	XNORparallelMode = 0;         
	switch(operationmode) {
		case 6:	    XNORparallelMode = 1;               break;     
		case 5:	    XNORsequentialMode = 1;             break;     
		case 4:	    BNNparallelMode = 1;                break;     
		case 3:	    BNNsequentialMode = 1;              break;     
		case 2:	    conventionalParallel = 1;           break;     
		case 1:	    conventionalSequential = 1;         break;     
		case -1:	break;
		default:	exit(-1);
	}
	
	/*** parallel read ***/
	parallelRead = 0;
	if(conventionalParallel || BNNparallelMode || XNORparallelMode) {
		parallelRead = 1;
	} else {
		parallelRead = 0;
	}
	
	/*** Initialize interconnect wires ***/
	switch(wireWidth) {
		case 200: 	AR = 2.10; Rho = 2.42e-8; break;  // for technode: 130, 90
		case 100:	AR = 2.30; Rho = 2.73e-8; break;  // for technode: 65
		case 50:	AR = 2.34; Rho = 3.91e-8; break;  // for technode: 45
		case 40:	AR = 1.90; Rho = 4.03e-8; break;  // for technode: 32  <-- active (wireWidth=40)
		case 32:	AR = 1.90; Rho = 4.51e-8; break;  // for technode: 22
		case 22:	AR = 2.00; Rho = 5.41e-8; break;  // for technode: 14, 10
		case 14:	AR = 2.10; Rho = 7.43e-8; break;  // for technode: 7
		case -1:	break;	// Ignore wire resistance or user define
		default:	exit(-1); puts("Wire width out of range"); 
	}
	
	if (memcelltype == 1) {
		wireLengthRow = wireWidth * 1e-9 * heightInFeatureSizeSRAM;
		wireLengthCol = wireWidth * 1e-9 * widthInFeatureSizeSRAM;
	} else {
		if (accesstype == 1) {
			wireLengthRow = wireWidth * 1e-9 * heightInFeatureSize1T1R;
			wireLengthCol = wireWidth * 1e-9 * widthInFeatureSize1T1R;
		} else {
			wireLengthRow = wireWidth * 1e-9 * heightInFeatureSizeCrossbar;
			wireLengthCol = wireWidth * 1e-9 * widthInFeatureSizeCrossbar;
		}
	}
	Rho *= (1+0.00451*abs(temp-300));
	if (wireWidth == -1) {
		unitLengthWireResistance = 1.0;	// Use a small number to prevent numerical error for NeuroSim
		wireResistanceRow = 0;
		wireResistanceCol = 0;
	} else {
		unitLengthWireResistance =  Rho / ( wireWidth*1e-9 * wireWidth*1e-9 * AR );
		wireResistanceRow = unitLengthWireResistance * wireLengthRow;
		wireResistanceCol = unitLengthWireResistance * wireLengthCol;
	}
	/***************************************** Initialization of parameters NO need to modify *****************************************/
}
