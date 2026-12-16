"""Live shield sweep on phasebench: monitoring interval x margin, plus adaptive and oracle.

  python synth/sweep_control.py [--scen a,b] [--out DIR]     (resumes: skips finished tags)

Each run is one call of control.py (own process, own guard preflight).
Order: scenario by scenario; within a scenario the policies are shuffled with
a fixed seed so slow drift does not favour one setting.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SCEN = ["alt_200ms", "alt_1000ms", "late_trap", "hidden_ai384", "markov_300ms_s1", "markov_1000ms_s2"]
INTERVALS = [0.2, 0.3, 0.6, 1.0, 2.0]
MARGINS = [0.0, 0.5, 1.0]


def plan():
    p = [("fixed", i, m) for i in INTERVALS for m in MARGINS]
    p += [("adaptive", 0.2, 0.0), ("oracle", 0.3, 0.0), ("none", 0.3, 0.0)]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default=",".join(SCEN))
    ap.add_argument("--out", default=os.path.join(HERE, "out", time.strftime("sweep_%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    done = set()
    res = os.path.join(a.out, "results.csv")
    if os.path.exists(res):
        for r in csv.DictReader(open(res)):
            done.add((r["scenario"], r["policy"], r["interval"], r["margin"]))
    for scen in a.scen.split(","):
        runs = plan()
        random.Random(scen).shuffle(runs)
        for pol, i, m in runs:
            tag = f"{scen}_{pol}_i{i:g}_m{m:g}"
            if os.path.exists(os.path.join(a.out, f"log_{tag}.csv")):
                continue
            cmd = [PY, os.path.join(HERE, "control.py"), "--scen", scen, "--policy", pol,
                   "--interval", str(i), "--margin", str(m), "--out", a.out, "--tag", tag]
            r = subprocess.run(cmd, capture_output=True, text=True)
            last = (r.stdout.strip().splitlines() or [""])[-1]
            print(time.strftime("%H:%M:%S"), tag, "rc", r.returncode, last[:300], flush=True)
            if r.returncode != 0:
                print(r.stderr[-800:], flush=True)
                if "GUARD" in r.stdout + r.stderr:
                    raise SystemExit("guard tripped; stopping the sweep")


if __name__ == "__main__":
    main()
