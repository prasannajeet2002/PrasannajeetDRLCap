"""Combine repeats of the final phasebench comparison (run_kernel.sh outputs).

  python synth/analyze_repeats.py DIR1 DIR2 ...   (default: kernel2 + kernel2r2 + kernel2r3)

For every policy and every repeat it computes the six-program summary used in
the deck (worst peak, total overshoot, total time over 5.5 %, mean energy saved
against the untraced no-capping run of the SAME repeat, mean estimate error),
then prints the mean and the range (min to max) over repeats, and a
per-program table of the final slowdown (mean and range).
Writes repeats_summary.csv and repeats_per_program.csv next to the first DIR.
"""
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
POLS = ["guarded", "kguarded", "kprobe", "oracle_guarded"]
NAMES = {"guarded": "NVML", "kguarded": "Kernel timing", "kprobe": "Kernel timing + probing",
         "oracle_guarded": "Oracle"}


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def load(d):
    rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
    base = {r["scenario"]: f(r["energy_j"]) for r in rows
            if r["policy"] == "none" and r["traced"] in ("0", "False", "")}
    return rows, base


def summarise(rows, base, pol):
    g = [r for r in rows if r["policy"] == pol]
    if not g:
        return None
    return {"runs": len(g),
            "peak": max(f(r["max_true_slowdown_pct"]) for r in g),
            "overshoot": sum(f(r["excess_pp_s"]) for r in g),
            "over55": sum(f(r["time_over_5p5_s"]) for r in g),
            "energy": 100 * sum(1 - f(r["energy_j"]) / base[r["scenario"]] for r in g) / len(g),
            "mae": sum(f(r["est_mae_pp"]) for r in g) / len(g)}


def main():
    dirs = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "out", "kernel2_*")) +
                                  glob.glob(os.path.join(HERE, "out", "kernel2r*_*")))
    dirs = [d for d in dirs if os.path.isdir(d) and os.path.exists(os.path.join(d, "results.csv"))]
    data = [load(d) for d in dirs]
    print("repeats:", len(dirs), *[os.path.basename(d) for d in dirs], sep="\n  ")
    keys = ["peak", "overshoot", "over55", "energy", "mae"]
    out = []
    print(f"\n{'estimate':26s}" + "".join(f"{k:>24s}" for k in keys))
    for pol in POLS:
        s = [summarise(r, b, pol) for r, b in data]
        s = [x for x in s if x]
        if not s:
            continue
        row = {"policy": pol, "name": NAMES[pol], "repeats": len(s)}
        cells = []
        for k in keys:
            v = [x[k] for x in s]
            row[k + "_mean"], row[k + "_min"], row[k + "_max"] = (round(sum(v) / len(v), 2), round(min(v), 2),
                                                                  round(max(v), 2))
            cells.append(f"{row[k + '_mean']:8.2f} ({row[k + '_min']:.2f}-{row[k + '_max']:.2f})")
        out.append(row)
        print(f"{NAMES[pol]:26s}" + "".join(f"{c:>24s}" for c in cells))
    with open(os.path.join(dirs[0], "repeats_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    # per program: final and peak true slowdown
    prog = {}
    for rows, _ in data:
        for r in rows:
            if r["policy"] in POLS:
                prog.setdefault((r["scenario"], r["policy"]), []).append((f(r["final_slowdown_pct"]),
                                                                          f(r["max_true_slowdown_pct"])))
    pp = []
    print(f"\n{'program':18s}{'estimate':26s}{'final % mean (range)':>26s}{'peak % mean (range)':>26s}")
    for (sc, pol), v in sorted(prog.items()):
        fin, pk = [x[0] for x in v], [x[1] for x in v]
        pp.append({"scenario": sc, "policy": pol, "n": len(v), "final_mean": round(sum(fin) / len(fin), 2),
                   "final_min": min(fin), "final_max": max(fin), "peak_mean": round(sum(pk) / len(pk), 2),
                   "peak_min": min(pk), "peak_max": max(pk)})
        print(f"{sc:18s}{NAMES[pol]:26s}{pp[-1]['final_mean']:10.2f} ({min(fin):.2f}-{max(fin):.2f})"
              f"{pp[-1]['peak_mean']:12.2f} ({min(pk):.2f}-{max(pk):.2f})")
    with open(os.path.join(dirs[0], "repeats_per_program.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(pp[0]))
        w.writeheader()
        w.writerows(pp)


if __name__ == "__main__":
    main()
