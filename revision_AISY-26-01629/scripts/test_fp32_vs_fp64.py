import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
def main():
    import rf_engine as E
    P = E.load_params()
    for lab, cfg in (("ref/ideal_NB8_w8", E.EngCfg(nb_weight=8)),
                     ("ir/base/R8.0", E.EngCfg(nb_weight=8, ir_drop=True, Rline=8.0)),
                     ("ir/mit/R8.0", E.EngCfg(nb_weight=8, ir_drop=True, Rline=8.0, mit=True, redundancy=3))):
        t = time.time(); r = E.evaluate(cfg, seeds=(0,), n=10000, P=P)
        print(os.environ.get("RF_DTYPE"), lab, f"{r['acc'][0]:.2f}", f"{time.time()-t:.1f}s", flush=True)
if __name__ == "__main__":
    main()
