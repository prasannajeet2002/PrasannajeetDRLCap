"""Offline evaluation of kernel-timing estimator variants on recorded inputs.

  python synth/eval_replay.py RUN_DIR [RUN_DIR ...] [--variants v2,...] [--ref RECORD_DIR]

For every kin_<tag>.jsonl in the run folders (written by control.py with kest_v3),
replays the recorded estimator inputs through each variant and compares the
estimate with the true slowdown from the run's ticks_<tag>.csv and the reference
runs (same rule as control.py: truth at the estimate's time T, from 2 s on).

Per run and variant it reports
  mae   mean |estimate - truth| (pp)
  bias  mean (estimate - truth) (pp); negative = under-estimate (unsafe)
  min   most negative error (pp)
  under share of readings with estimate < truth - 0.5 pp
  unk   mean share of the last second's kernel time without a reference
and writes replay_eval.csv in the first folder. Variants are estimator classes
registered in VARIANTS below; v2 is kest.py's estimator (replayed exactly).
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kest_v3 as K  # noqa: E402

RATE_W = 2.0   # s, window for the slowdown rate
VARIANTS = {"v2": (K.KEst, {})}


def register(name, cls, **kw):
    VARIANTS[name] = (cls, kw)


import kest_variants as KV  # noqa: E402
register("v3a", KV.KEst3a)
register("v3b", KV.KEst3b)
register("v3c", KV.KEst3c)
register("v3c_noclip", KV.KEst3cNoClip)
register("v3d", KV.KEst3d)
register("v3e", KV.KEst3e)
register("v3f", KV.KEst3f)
register("v3g", KV.KEst3g)


def ref_timeline(ref_dir, scen):
    curves = []
    for p in sorted(glob.glob(os.path.join(ref_dir, f"ticks_{scen}_r*.csv"))):
        rows = list(csv.DictReader(ln for ln in open(p) if not ln.startswith("#")))
        curves.append((np.array([int(r["units_done"]) for r in rows]), np.array([float(r["t_s"]) for r in rows])))
    if not curves:
        return None, None
    n = min(len(c[0]) for c in curves)
    return curves[0][0][:n], np.mean([c[1][:n] for c in curves], axis=0)


def truth(run_dir, tag, ref_dir, scen):
    ru, rt = ref_timeline(ref_dir, scen)
    p = os.path.join(run_dir, f"ticks_{tag}.csv")
    if rt is None or not os.path.exists(p):
        return None, None
    tu = lambda q: open(q).readline().split("tick_units")[1].split()[0]
    refs = sorted(glob.glob(os.path.join(ref_dir, f"ticks_{scen}_r*.csv")))
    if tu(p) != tu(refs[0]):              # run and reference logged ticks at different spacing
        print(f"skip {tag}: tick units {tu(p)} vs reference {tu(refs[0])}")
        return None, None
    rows = list(csv.DictReader(ln for ln in open(p) if not ln.startswith("#")))
    t = np.array([float(r["t_s"]) for r in rows])
    n = min(len(rt), len(t))
    ok = rt[:n] > 0.5
    return t[:n][ok], 100 * (t[:n][ok] / rt[:n][ok] - 1)


def scen_of(run_dir, tag):
    # tags are <scenario>_<policy>[...]; take the longest scenario name that matches
    names = [os.path.basename(p)[:-7] for p in glob.glob(os.path.join(HERE, "scenarios", "*.phases"))]
    m = [s for s in names if tag.startswith(s + "_")]
    return max(m, key=len) if m else None


def evaluate(path, run_dir, ref_dir, variants):
    tag = os.path.basename(path)[4:-6]
    scen = scen_of(run_dir, tag)
    tt, st = truth(run_dir, tag, ref_dir, scen)
    if tt is None:
        return []
    out = []
    for name in variants:
        cls, kw = VARIANTS[name]
        rep = K.replay(path, cls, **kw)
        e, unk = [], []
        for T, now, s_rec, s_new, u in rep:
            if 2.0 <= T <= tt[-1]:
                e.append(100 * s_new - float(np.interp(T, tt, st)))
                unk.append(u)
        if not e:
            continue
        e = np.array(e)
        # rate of slowdown d(sigma)/dt over RATE_W s windows (pp/s), estimate vs truth (16 Dec)
        Ts = np.array([r[0] for r in rep]); Ss = 100 * np.array([r[3] for r in rep])
        re_ = []
        for T in np.arange(2.0 + RATE_W, tt[-1], RATE_W / 2):
            se = np.interp([T - RATE_W, T], Ts, Ss)
            st_ = np.interp([T - RATE_W, T], tt, st)
            re_.append((se[1] - se[0]) / RATE_W - (st_[1] - st_[0]) / RATE_W)
        re_ = np.array(re_) if re_ else np.array([np.nan])
        out.append({"run": os.path.basename(run_dir), "tag": tag, "scenario": scen, "variant": name,
                    "readings": len(e), "mae": round(float(np.mean(np.abs(e))), 3),
                    "bias": round(float(np.mean(e)), 3), "min": round(float(e.min()), 3),
                    "under": round(float(np.mean(e < -0.5)), 3), "unk": round(float(np.mean(unk)), 3),
                    "rate_mae": round(float(np.nanmean(np.abs(re_))), 3), "rate_bias": round(float(np.nanmean(re_)), 3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--variants", default="v2")
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    ref = a.ref or open(os.path.join(HERE, "out", "LATEST_RECORD")).read().strip()
    if not os.path.isabs(ref):
        ref = os.path.join(HERE, "..", ref)
    variants = a.variants.split(",")
    rows = []
    for d in a.runs:
        for p in sorted(glob.glob(os.path.join(d, "kin_*.jsonl"))):
            rows += evaluate(p, d, ref, variants)
    if not rows:
        raise SystemExit("no kin_*.jsonl with ticks and reference found")
    print(f"{'tag':34s}{'variant':10s}{'mae':>7s}{'bias':>8s}{'min':>8s}{'under':>7s}{'unk':>6s}{'rMAE':>7s}{'rbias':>7s}")
    for r in rows:
        print(f"{r['tag'][:33]:34s}{r['variant']:10s}{r['mae']:7.2f}{r['bias']:8.2f}{r['min']:8.2f}{r['under']:7.2f}{r['unk']:6.2f}{r['rate_mae']:7.2f}{r['rate_bias']:7.2f}")
    for v in variants:
        g = [r for r in rows if r["variant"] == v]
        print(f"{'ALL (' + str(len(g)) + ' runs)':34s}{v:10s}{np.mean([r['mae'] for r in g]):7.2f}"
              f"{np.mean([r['bias'] for r in g]):8.2f}{min(r['min'] for r in g):8.2f}"
              f"{np.mean([r['under'] for r in g]):7.2f}{np.mean([r['unk'] for r in g]):6.2f}"
              f"{np.nanmean([r['rate_mae'] for r in g]):7.2f}{np.nanmean([r['rate_bias'] for r in g]):7.2f}")
    with open(os.path.join(a.runs[0], "replay_eval.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
