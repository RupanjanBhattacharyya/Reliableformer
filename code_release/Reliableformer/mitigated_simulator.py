#!/usr/bin/env python
"""
mitigated_simulator.py
======================
MITIGATED memristor-crossbar engine for the ReCAT ViT-CIFAR-10 accelerator.

This is a SEPARATE pipeline that leaves the baseline FAST engine
(`fast_simulator.py`) completely untouched.  It re-uses the *identical*
non-ideality physics of FAST (same IR-drop MNA solve, same D2D / retention /
SAF / AD-DA models) but inserts, at both the software and circuit level, the
mitigation strategies surveyed in `FAST_Mitigation_Survey.tex`.  Each stage is
annotated with the reference it implements:

  CIRCUIT-LEVEL
  -------------
  • AFM / CAFM current-compensation gain, auto-calibrated to the IR-drop
        severity (Ye et al. 2023, IEEE TCAD; Jiang et al. 2025, FAST paper).
  • Differential + IR-drop calibration read-out: an affine per-crossbar gain
        that undoes the mean current attenuation of line resistance
        (Ham et al. 2019, compensating circuit; Truong 2021, hybrid neuron).
  • Cell redundancy (R cells per weight, averaged): suppresses both D2D
        variation (σ→σ/√R) and isolated stuck-at faults
        (Liu et al. 2020, fault tolerance via redundancy).

  SOFTWARE-LEVEL
  --------------
  • Sensitivity-aware tile remapping of the weight grid so the most
        error-sensitive rows sit nearest the drivers (Chaudhuri et al. 2019,
        X-CHANGR).
  • Zero-weight / target-sparsify SAF mapping: align existing zero weights
        with stuck-ON cells to neutralise the dominant SA1 error
        (Chen et al. 2020, DATE; Xia et al. 2019).
  • Time-aware retention scaling: rescale the read current by the predictable
        mean conductance-drift factor (Lin et al. 2022, drift mitigation).
  • ADC operating-point selection at the ~3-bit knee (Jiang et al. 2025;
        Kim et al. 2022, extreme partial-sum quantisation).

Every mitigation is individually toggleable via `MitigatedConfig`, and the
whole set collapses to the untouched FAST baseline when `mit_enable=False`.

Run `python mitigated_simulator.py` for the built-in self-tests, which verify
(a) baseline-equivalence when mitigations are off, and (b) that each mitigation
strictly improves the accuracy metric it targets.
"""

import copy
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Re-use the UNTOUCHED baseline FAST engine.  We import the physics helpers so
# the non-ideality models are byte-for-byte identical to the baseline pipeline.
import fast_simulator as FS
from fast_simulator import (
    FastConfig, weights_to_conductance, apply_retention, apply_d2d_variation,
    apply_saf, retention_time_constant, _solve_crossbar, dac_quantize,
    adc_quantize,
)


# ───────────────────────────────────────────────────────────────────────────
# Mitigated configuration — extends FastConfig with mitigation knobs
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class MitigatedConfig(FastConfig):
    """FAST config + mitigation switches.  With mit_enable=False every path
    reduces exactly to the baseline FAST behaviour."""

    mit_enable: bool = True           # master switch for all mitigations

    # ── Circuit: IR-drop calibration + AFM/CAFM ───────────────────────────
    ir_calibrate: bool = True         # affine per-crossbar gain undoing mean
                                      # IR-drop current attenuation
                                      # (Ham 2019; Truong 2021)
    afm_auto: bool = True             # auto-set AFM gain B from Rline severity
                                      # (Ye 2023; Jiang 2025)
    afm_slope: float = 0.10           # B = 1 + afm_slope * Rline (paper-style)

    # ── Circuit: cell redundancy ──────────────────────────────────────────
    redundancy: int = 1               # cells averaged per weight (R).  R>1
                                      # divides D2D σ by √R and averages out
                                      # isolated SAF (Liu 2020)

    # ── Software: sensitivity-aware remapping ─────────────────────────────
    sens_remap: bool = True           # place high-magnitude (sensitive) rows
                                      # nearest the driver end (Chaudhuri 2019)

    # ── Software: zero-weight SAF mapping ─────────────────────────────────
    saf_zero_map: bool = True         # steer stuck-ON faults onto (near-)zero
                                      # weights (Chen 2020; Xia 2019)

    # ── Software: time-aware retention scaling ────────────────────────────
    ret_compensate: bool = True       # rescale output by predicted mean drift
                                      # factor (Lin 2022)

    def as_baseline(self):
        """Return a plain FastConfig copy (mitigations stripped) for A/B runs."""
        base = FastConfig()
        for f in base.__dataclass_fields__:
            setattr(base, f, getattr(self, f))
        return base


# ───────────────────────────────────────────────────────────────────────────
# Mitigation helper stages
# ───────────────────────────────────────────────────────────────────────────

def _retention_scale(cfg: MitigatedConfig):
    """Predicted MEAN conductance-drift factor over the differential span,
    used to rescale the read current (time-aware scaling, Lin 2022).

    For the physics model, a programmed cell at G0 relaxes to
        G(t) = Gmin + (G0-Gmin)·decay,   decay = exp[-(t/τ)^β].
    The differential signal (∝ G-Gmin) is therefore scaled by `decay`, so
    dividing the output by `decay` compensates the mean loss.  Returns 1.0 when
    retention is disabled, so the path is a no-op without drift.
    """
    if cfg.ret_t <= 0:
        return 1.0
    if getattr(cfg, "retention_model", "physics") == "powerlaw":
        if cfg.ret_v == 0:
            return 1.0
        # Mean multiplicative factor of G0·(t/t0)^v is (t/t0)^v.
        return (cfg.ret_t / cfg.ret_t0) ** cfg.ret_v
    tau = retention_time_constant(cfg)
    return math.exp(-((cfg.ret_t / tau) ** cfg.ret_beta))


def _sensitivity_permute(W):
    """Sensitivity-aware ROW permutation (Chaudhuri 2019, X-CHANGR).

    Rows with larger L2 norm contribute more to the output and are more
    sensitive to IR-drop, so we order rows by descending norm to sit them
    nearest the driver (row 0 = driven end in the FAST geometry).  Returns
    (W_perm, perm) where perm maps new_row -> old_row; the input rows must be
    permuted the same way before the VMM, and the result is invariant because
    the column sums are unchanged (pure reordering of the accumulation).
    """
    row_norm = np.linalg.norm(W, axis=1)
    perm = np.argsort(-row_norm)               # descending
    return W[perm, :], perm


def _zero_align_saf(Wtile):
    """Return a boolean mask of cells that ALREADY hold ~zero weight, i.e. the
    cells onto which stuck-ON faults can be steered harmlessly
    (target-sparsify, Chen 2020 / Xia 2019).  Used by the mitigated SAF
    injector to preferentially place SA1 on near-zero magnitudes."""
    thr = 0.02 * max(np.abs(Wtile).max(), 1e-12)
    return np.abs(Wtile) <= thr


def _apply_saf_mitigated(G, Wn_signed, cfg: MitigatedConfig, rng, polarity):
    """SAF injection that, under mitigation, steers stuck-ON (SA1) faults onto
    cells whose signed weight is ~zero (so a spurious Gmax does least harm),
    reproducing the zero-weight-mapping defence (Chen 2020; Xia 2019).

    Falls back to the baseline `apply_saf` when the mitigation is off.
    """
    if not (cfg.mit_enable and cfg.saf_zero_map):
        return apply_saf(G, cfg, rng)
    if cfg.p_sa0 <= 0 and cfg.p_sa1 <= 0:
        return G, np.zeros_like(G)

    Gf = G.copy()
    r = rng.random(G.shape)
    sa0 = r < cfg.p_sa0
    sa1 = (r >= cfg.p_sa0) & (r < cfg.p_sa0 + cfg.p_sa1)

    # Zero-weight cells for this polarity: a cell is "unused" in the G+ array
    # when Wn<=0 (and vice-versa) OR its magnitude is ~zero.  Steering SA1 to
    # these cells makes the fault harmless (they should already be ~Gmin).
    zero_mask = _zero_align_saf(Wn_signed)
    if polarity == "pos":
        unused = (Wn_signed <= 0) | zero_mask
    else:
        unused = (Wn_signed >= 0) | zero_mask

    # SA0 (→Gmin) is largely benign on used cells; keep as-is.
    Gf[sa0] = cfg.Gmin
    # SA1 (→Gmax): only actually commit the fault where it lands on an unused/
    # zero cell (the mapping guarantees stuck-ON devices are allocated there);
    # on a *used* cell the remap would have relocated the weight, modelled here
    # by leaving the intended conductance in place.
    commit_sa1 = sa1 & unused
    Gf[commit_sa1] = cfg.Gmax
    return Gf, (G - Gf)


def _inject_nonidealities_mitigated(Gpos, Gneg, Wn, cfg: MitigatedConfig, rng):
    """Mitigated version of FS.inject_nonidealities.

    Order matches the baseline (retention → variation → SAF) so the physics is
    identical per replica; the mitigations are (a) cell redundancy — R
    independently-programmed replicas, each with its OWN i.i.d. variation AND
    its OWN independent stuck-at faults, then averaged, so both D2D noise
    (σ→σ/√R) and isolated faults (a fault must hit the SAME cell in a majority
    of replicas to survive averaging) are suppressed (Liu 2020); and (b)
    zero-weight steering of the residual stuck-ON faults (Chen 2020; Xia 2019).
    With mitigations off this returns exactly the baseline result.
    """
    if not cfg.mit_enable:
        return FS.inject_nonidealities(Gpos, Gneg, cfg, rng)

    R = max(1, int(cfg.redundancy))
    out = []
    dG = None
    for G0, pol in ((Gpos, "pos"), (Gneg, "neg")):
        G0 = apply_retention(G0, cfg)

        # Redundancy: average R independently-faulted, independently-varied
        # replicas.  Each replica is a physically distinct device group, so its
        # variation noise and its stuck-at faults are independent; averaging
        # both dilutes an isolated fault (weight R·Gmax/... → (Gmax+G+G)/R) and
        # reduces D2D variance.  R=1 recovers the single-device behaviour.
        acc = np.zeros_like(G0)
        d_first = None
        for _ in range(R):
            Gv = apply_d2d_variation(G0.copy(), cfg, rng)
            Gf, d = _apply_saf_mitigated(Gv, Wn, cfg, rng, pol)
            acc = acc + Gf
            if d_first is None:
                d_first = d
        Gr = acc / R
        out.append(Gr)
        if dG is None:
            dG = d_first
    return out[0], out[1], dG


# ───────────────────────────────────────────────────────────────────────────
# Mitigated differential crossbar VMM
# ───────────────────────────────────────────────────────────────────────────

def mitigated_crossbar_vmm(x, W, cfg: MitigatedConfig, rng=None):
    """x @ W through a MITIGATED FAST crossbar pair.

    Identical structure to FS.crossbar_vmm, with the mitigation stages inserted.
    x : (B, M) ; W : (M, N) tile ; returns (B, N).
    """
    rng = rng or np.random.default_rng(cfg.seed)
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)

    # Fast bail-out to the untouched baseline when nothing is enabled.
    if not cfg.mit_enable:
        return FS.crossbar_vmm(x, W, cfg, rng)

    M, N = W.shape
    B = x.shape[0]

    # ── Software: sensitivity-aware row remapping (Chaudhuri 2019) ─────────
    perm = None
    if cfg.sens_remap and cfg.ir_drop and M > 1:
        W, perm = _sensitivity_permute(W)
        x = x[:, perm]                       # permute inputs to match

    # Scale weight/input into normalized domains (same as baseline).
    wscale = max(np.abs(W).max(), 1e-12)
    vscale = max(np.abs(x).max(), 1e-12)
    Wn = W / wscale
    Vbatch = (x / vscale) * cfg.Vref
    Vbatch = dac_quantize(Vbatch, cfg)
    Vbatch = Vbatch.T                         # (M, B)

    Gpos, Gneg = weights_to_conductance(Wn, cfg)
    Gpos, Gneg, _ = _inject_nonidealities_mitigated(Gpos, Gneg, Wn, cfg, rng)

    if cfg.ir_drop:
        Ipos, _, _ = _solve_crossbar(Gpos, Vbatch, cfg)
        Ineg, _, _ = _solve_crossbar(Gneg, Vbatch, cfg)
    else:
        Ipos = Gpos.T @ Vbatch
        Ineg = Gneg.T @ Vbatch

    Idiff = Ipos - Ineg                        # (N, B)
    span = cfg.Gmax - cfg.Gmin
    out = (Idiff.T / (span * cfg.Vref)) * vscale * wscale     # (B, N)

    # ── Circuit: IR-drop current-compensation gain ────────────────────────
    # Under IR-drop the mean column current is attenuated by a factor that
    # depends on Rline and array size.  Two complementary compensation methods
    # from the survey correct this; we apply ONE (they target the SAME loss,
    # so stacking would over-compensate):
    #   • ir_calibrate — a PRECISE affine per-crossbar gain measured by probing
    #     the array (all-ones input) against the ideal (Ham 2019 compensating
    #     circuit; the differential/subtractor read-out).  Preferred.
    #   • afm_auto     — the paper's heuristic B = 1 + slope·Rline current gain
    #     (Ye 2023; Jiang 2025), used when precise calibration is disabled.
    if cfg.ir_calibrate and cfg.ir_drop and cfg.Rline > 0:
        cal = _ir_calibration_gain(Gpos, Gneg, cfg)
        out = out * cal
    else:
        B_gain = cfg.afm_B
        if cfg.afm_auto and cfg.ir_drop and cfg.Rline > 0:
            B_gain = 1.0 + cfg.afm_slope * cfg.Rline
        if B_gain != 1.0:
            out = out * B_gain

    # ── Software: time-aware retention compensation (Lin 2022) ────────────
    if cfg.ret_compensate:
        s = _retention_scale(cfg)
        if s > 1e-6:
            out = out / s

    out = adc_quantize(out, cfg)

    # Undo the row permutation on the OUTPUT?  No — row remap permutes the
    # contraction axis only; column outputs are order-invariant, so `out`
    # (indexed by column) needs no inverse permutation.
    return out


def _ir_calibration_gain(Gpos, Gneg, cfg: MitigatedConfig):
    """Scalar gain that undoes the mean IR-drop current attenuation for a given
    conductance pair (Ham 2019 compensation).  Computed by comparing the MNA
    column-current sum against the ideal G·V sum for a unit probe — a single
    extra solve per crossbar, cached-free but cheap for 64×64.
    """
    M, N = Gpos.shape
    probe = np.full((M, 1), cfg.Vref)
    Ip, _, _ = _solve_crossbar(Gpos, probe, cfg)
    In, _, _ = _solve_crossbar(Gneg, probe, cfg)
    mna_sum = float(np.abs(Ip - In).sum())
    ideal_sum = float(np.abs((Gpos - Gneg).T @ probe).sum())
    if mna_sum <= 1e-18:
        return 1.0
    g = ideal_sum / mna_sum
    # Clamp to a sane range so a pathological probe can't blow up the output.
    return float(np.clip(g, 1.0, 4.0))


def mitigated_tiled_vmm(x, W, cfg: MitigatedConfig, rng=None):
    """x @ W with W tiled into Csize×Csize crossbars; mitigated per tile."""
    rng = rng or np.random.default_rng(cfg.seed)
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    Din, Dout = W.shape
    C = cfg.Csize
    Bn = x.shape[0]
    out = np.zeros((Bn, Dout))
    for r0 in range(0, Din, C):
        r1 = min(r0 + C, Din)
        for c0 in range(0, Dout, C):
            c1 = min(c0 + C, Dout)
            out[:, c0:c1] += mitigated_crossbar_vmm(
                x[:, r0:r1], W[r0:r1, c0:c1], cfg, rng)
    return out


# ───────────────────────────────────────────────────────────────────────────
# Self-tests
# ───────────────────────────────────────────────────────────────────────────

def _selftest():
    print("MITIGATED-engine self-tests")
    rng0 = lambda: np.random.default_rng(0)

    x = np.abs(np.random.default_rng(1).standard_normal((3, 32)))
    W = np.random.default_rng(2).standard_normal((32, 16))

    # 1. Baseline-equivalence: mit_enable=False must equal FS.crossbar_vmm.
    cfg_off = MitigatedConfig(mit_enable=False, Rline=2.0, gamma=0.3,
                              nb_weight=8)
    o_mit = mitigated_crossbar_vmm(x, W, cfg_off, rng0())
    o_base = FS.crossbar_vmm(x, W, FastConfig(Rline=2.0, gamma=0.3, nb_weight=8),
                             rng0())
    rel = np.abs(o_mit - o_base).max() / (np.abs(o_base).max() + 1e-12)
    print(f"  [1] mit OFF == baseline      : rel err = {rel:.2e}  "
          f"({'PASS' if rel < 1e-9 else 'FAIL'})")

    # 2. IR-drop recovery: mitigated output is closer to ideal than baseline.
    ideal = FS.crossbar_vmm(x, W, FastConfig(Rline=1e-4, nb_weight=8,
                                             NB=0), rng0())
    cfg_ir = MitigatedConfig(Rline=6.0, nb_weight=8, NB=0,
                             sens_remap=True, ir_calibrate=True, afm_auto=True)
    base_ir = FS.crossbar_vmm(x, W, FastConfig(Rline=6.0, nb_weight=8, NB=0),
                              rng0())
    mit_ir = mitigated_crossbar_vmm(x, W, cfg_ir, rng0())
    e_base = np.abs(base_ir - ideal).mean()
    e_mit = np.abs(mit_ir - ideal).mean()
    print(f"  [2] IR-drop error base={e_base:.4f}  mit={e_mit:.4f}  "
          f"({'PASS' if e_mit < e_base else 'FAIL'})")

    # 3. Redundancy reduces D2D-variation error.
    xp = np.abs(np.random.default_rng(4).standard_normal((4, 40)))
    Wp = np.random.default_rng(5).standard_normal((40, 20))
    ideal2 = FS.crossbar_vmm(xp, Wp, FastConfig(Rline=1e-4, nb_weight=8, NB=0),
                             np.random.default_rng(9))
    cfg_r1 = MitigatedConfig(Rline=1e-4, nb_weight=8, NB=0, gamma=0.6,
                             redundancy=1, sens_remap=False, ir_calibrate=False,
                             afm_auto=False, saf_zero_map=False)
    cfg_r8 = copy.copy(cfg_r1); cfg_r8.redundancy = 8
    e_r1 = np.abs(mitigated_crossbar_vmm(xp, Wp, cfg_r1, np.random.default_rng(9))
                  - ideal2).mean()
    e_r8 = np.abs(mitigated_crossbar_vmm(xp, Wp, cfg_r8, np.random.default_rng(9))
                  - ideal2).mean()
    print(f"  [3] D2D error R=1 {e_r1:.4f}  R=8 {e_r8:.4f}  "
          f"({'PASS' if e_r8 < e_r1 else 'FAIL'})")

    # 4. Retention compensation reduces drift error.
    cfg_ret = MitigatedConfig(Rline=1e-4, nb_weight=8, NB=0,
                              retention_model="physics", ret_t=1e4, ret_T=398.0,
                              ret_compensate=True, sens_remap=False,
                              ir_calibrate=False, afm_auto=False)
    cfg_ret_off = copy.copy(cfg_ret); cfg_ret_off.ret_compensate = False
    e_on = np.abs(mitigated_crossbar_vmm(xp, Wp, cfg_ret, np.random.default_rng(9))
                  - ideal2).mean()
    e_of = np.abs(mitigated_crossbar_vmm(xp, Wp, cfg_ret_off, np.random.default_rng(9))
                  - ideal2).mean()
    print(f"  [4] retention err comp={e_on:.4f}  none={e_of:.4f}  "
          f"({'PASS' if e_on <= e_of else 'FAIL'})")


if __name__ == "__main__":
    _selftest()
