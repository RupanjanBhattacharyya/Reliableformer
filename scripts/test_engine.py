"""Validation of rf_engine against the NumPy reference pipelines."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np, torch
import rf_engine as E, fast_simulator as FS, inference_fast as IF, mitigated_simulator as MS


def main():
    rng = np.random.default_rng(3); W = rng.standard_normal((100, 70)); x = rng.standard_normal((50, 100))
    for rl in (1.0, 5.0):
        ref = FS.tiled_vmm(x, W, FS.FastConfig(Rline=rl, NB=8), np.random.default_rng(0))
        cfg = E.EngCfg(Rline=rl, NB=8, ir_drop=True, nb_weight=0)
        lay = E.StaticLayer(W, cfg, torch.Generator(device=E.DEV), "t"); lay.finalize(cfg, E.transfer_matrices(lay.arrays(), cfg))
        got = lay(torch.tensor(x, dtype=E.DT, device=E.DEV), cfg).cpu().numpy()
        print("[1] baseline tiled VMM with IR-drop, Rline", rl, "max rel err", np.abs(got - ref).max() / np.abs(ref).max())
        mc = MS.MitigatedConfig(Rline=rl, NB=8, redundancy=1, nb_weight=0)
        ref = MS.mitigated_tiled_vmm(x, W, mc, np.random.default_rng(0))
        cfg = E.EngCfg(Rline=rl, NB=8, ir_drop=True, nb_weight=0, mit=True, redundancy=1)
        lay = E.StaticLayer(W, cfg, torch.Generator(device=E.DEV), "t"); lay.finalize(cfg, E.transfer_matrices(lay.arrays(), cfg))
        got = lay(torch.tensor(x, dtype=E.DT, device=E.DEV), cfg).cpu().numpy()
        print("[1b] mitigated tiled VMM (remap + calibration), Rline", rl, "max rel err", np.abs(got - ref).max() / np.abs(ref).max())
    P = E.load_params(); xs, ys = E.test_set(200)
    _, Pn = IF.load_vit(P["path"])
    ref = np.concatenate([IF.fast_forward(xs[i:i + 100].numpy(), Pn, FS.FastConfig(ir_drop=False, NB=8, nb_weight=8),
                                          np.random.default_rng(0)) for i in (0, 100)])
    chip = E.Chip(P, E.EngCfg(ir_drop=False, NB=8, nb_weight=8), 0)
    got = torch.cat([chip.forward(xs[i:i + 100].to(E.DEV), P) for i in (0, 100)]).cpu().numpy()
    print("[2] full network, ideal arrays: argmax agreement", (got.argmax(1) == ref.argmax(1)).mean(),
          "median |logit diff|", np.median(np.abs(got - ref)), "ref acc", (ref.argmax(1) == ys.numpy()).mean(),
          "engine acc", (got.argmax(1) == ys.numpy()).mean())
    for cfg, lab in ((E.EngCfg(nb_weight=8, ir_drop=True, Rline=3.0), "IR R3"),
                     (E.EngCfg(nb_weight=8, gamma=0.2, mit=True, redundancy=3), "mit g0.2")):
        t = time.time(); r = E.evaluate(cfg, seeds=(0,), n=2000, P=P)
        print("[3]", lab, r["acc"], "seconds per 2000 images incl. build", round(time.time() - t, 1))


if __name__ == "__main__":
    main()
