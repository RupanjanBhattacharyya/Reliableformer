import os, sys, time, json, subprocess
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np
def main():
    import rf_engine as E
    P = E.load_params()
    out = {}
    for lab, cfg in (("ideal", E.EngCfg(nb_weight=8)), ("ir5", E.EngCfg(nb_weight=8, ir_drop=True, Rline=5.0)),
                     ("ret1e5", E.EngCfg(nb_weight=8, ret_t=1e5, ret_T=358.15)), ("g02", E.EngCfg(nb_weight=8, gamma=0.2))):
        t = time.time(); r = E.evaluate(cfg, seeds=(0,), n=2000, P=P, return_preds=True)
        out[lab] = dict(acc=r["acc"][0], t=time.time() - t, preds=r["preds"][0].tolist())
        print(os.environ.get("RF_DTYPE"), lab, r["acc"][0], round(time.time() - t, 1), flush=True)
    json.dump(out, open(f"/tmp/claude-1000/fp_{os.environ.get('RF_DTYPE','fp64')}.json", "w"))
if __name__ == "__main__":
    main()
