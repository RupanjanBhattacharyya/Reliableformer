"""Re-run the factorial cells in which both D2D variation and retention are present
with programming variation applied at write time (before drift), and a leave-one-out
study at a corner where the mitigated pipeline still works. Appends to campaign.jsonl
(later lines override earlier ones with the same label)."""
import json, os, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import revision_campaign as RC, rf_engine as E


def main():
    pts = []
    for lab, cfg, n, seeds in RC.factorial_points(2000):
        if lab.startswith("fact/"):
            bits = lab.split("/")[2]
            if bits[2] == "1" and bits[3] == "1":
                c = copy.copy(cfg); c.var_before_ret = True
                pts.append((lab, c, n, seeds))
    # leave-one-out at IR 5 ohm + D2D 0.1 + retention 1e5 s (85 C) + SA1 0.2 %, 8-bit
    corner = RC.clean(ir_drop=True, Rline=5.0, gamma=0.1, ret_t=1e5, ret_T=RC.T85, p_sa1=0.002,
                      var_before_ret=True)
    pts.append(("loo2/base", corner, 2000, (0, 1, 2)))
    for off in ("none", "redundancy", "sens_remap", "saf_zero_map", "ret_compensate", "ir_calibrate"):
        m = RC.mit(corner)
        if off == "redundancy":
            m.redundancy = 1
        elif off != "none":
            setattr(m, off, False)
        pts.append((f"loo2/{off}", m, 2000, (0, 1, 2)))
    P = E.load_params()
    for i, (lab, cfg, n, seeds) in enumerate(pts, 1):
        t0 = time.time()
        r = E.evaluate(cfg, seeds=seeds, n=n, P=P)
        r["label"] = lab
        open(RC.OUT, "a").write(json.dumps(r) + "\n")
        print(f"[{i}/{len(pts)}] {lab:24s} {r['mean']:6.2f} sd {r['std']:5.2f} {time.time() - t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
