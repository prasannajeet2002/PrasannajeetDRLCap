"""Summary of a real_control.py run (no GPU).

  python synth/analyze_real.py [dir]      (default: directory in out/LATEST_REAL)

Per program: true slowdown = mean run time / mean 'none' run time - 1 (also per
run, against the mean 'none' time), energy saved vs the mean 'none' energy,
EDP improvement, the controller's own final estimate vs the true value.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POL = ["guarded", "kguarded"]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else open(os.path.join(HERE, "out", "LATEST_REAL")).read().strip()
    if not os.path.isabs(d):
        d = os.path.join(HERE, "..", d)
    rows = [r for r in csv.DictReader(open(os.path.join(d, "runs.csv"))) if not r["error"]]
    by = defaultdict(list)
    for r in rows:
        by[(r["workload"], r["policy"])].append(r)
    progs = [p for p in dict.fromkeys(r["workload"] for r in rows) if by.get((p, "none"))]
    out = []
    print(f"{'program':11s} {'base s':>7s} |" + "".join(f" {p:>38s} |" for p in POL))
    print(f"{'':11s} {'':>7s} |" + " slowdown% (max run)  E saved%  est-true pp |" * len(POL))
    for p in progs:
        tb = np.mean([float(r["time_s"]) for r in by[(p, "none")]])
        eb = np.mean([float(r["energy_j"]) for r in by[(p, "none")]])
        noise = 100 * np.std([float(r["time_s"]) for r in by[(p, "none")]]) / tb
        line = f"{p:11s} {tb:7.1f} |"
        for pol in POL:
            rs = by.get((p, pol), [])
            if not rs:
                line += " " * 39 + "|"
                continue
            sl = [100 * (float(r["time_s"]) / tb - 1) for r in rs]
            es = [100 * (1 - float(r["energy_j"]) / eb) for r in rs]
            err = [float(r["est_final_pct"]) - s for r, s in zip(rs, sl) if r["est_final_pct"] != ""]
            line += f" {np.mean(sl):6.2f} ({max(sl):5.2f})   {np.mean(es):6.2f}    {np.mean(err):+6.2f}     |"
            out.append({"program": p, "policy": pol, "runs": len(rs), "base_time_s": round(tb, 2),
                        "base_noise_pct": round(noise, 2), "slowdown_pct": round(np.mean(sl), 2),
                        "max_run_slowdown_pct": round(max(sl), 2), "runs_over_budget": sum(s > 5 for s in sl),
                        "energy_saved_pct": round(np.mean(es), 2),
                        "edp_improved_pct": round(100 * (1 - np.mean([float(r["energy_j"]) * float(r["time_s"]) for r in rs]) / (eb * tb)), 2),
                        "est_minus_true_pp": round(np.mean(err), 2) if err else ""})
        print(line + f"  (default-clock noise {noise:.2f} %)")
    print()
    for pol in POL:
        o = [x for x in out if x["policy"] == pol]
        if not o:
            continue
        gm = lambda k: 100 * (1 - np.exp(np.mean([np.log(1 - x[k] / 100) for x in o])))  # noqa: E731
        sl = 100 * (np.exp(np.mean([np.log(1 + x["slowdown_pct"] / 100) for x in o])) - 1)
        print(f"{pol:9s} geomean energy saved {gm('energy_saved_pct'):5.1f} %  slowdown {sl:4.1f} %  "
              f"EDP improved {gm('edp_improved_pct'):5.1f} %  programs over budget (mean) "
              f"{sum(x['slowdown_pct'] > 5 for x in o)}/{len(o)}  runs over budget "
              f"{sum(x['runs_over_budget'] for x in o)}/{sum(x['runs'] for x in o)}  "
              f"est-true MAE {np.mean([abs(x['est_minus_true_pp']) for x in o if x['est_minus_true_pp'] != '']):.2f} pp")
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
