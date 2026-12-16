"""phasebench tools: calibrate, characterise.

  python synth/pb.py calibrate            -> synth/calib_<gpu>.json  (default clocks, ~2 min)
  python synth/pb.py characterize [caps]  -> synth/out/char_*/       (default 0 2400 2100 1800)

calibrate: tunes each kernel kind's size parameter so that one unit takes
about 1 ms at the default clock, and records the measured ms per unit.

characterize: runs every calibrated kind as a 3 s phase (300 ms idle between)
at each cap and reports, per kind, the TRUE slowdown against the default
clock and the NVML signature at default (utilisation and memory utilisation
from the driver's 200 ms samples, power), i.e. what a controller would see.
This is the benchmark's ground-truth sensitivity table.

Safety: GPU 1 only; clock caps only through safe_clock; thermal_guard
preflight and watch; clocks reset at the end and on any error.
"""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.join(HERE, "..")
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "..", "drlcap_faithful"))

UUID = "GPU-16e1da48-3185-15f7-c3fe-f48c4502a770"
BIN = os.path.join(HERE, "phasebench")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES=UUID)
AI_K = [0, 128, 256, 320, 384, 448, 512, 768, 1024, 2048]


def pb(*args, timeout=600):
    r = subprocess.run([BIN] + [str(a) for a in args], env=ENV, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"phasebench {args} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def timed(kind, p1, p2, units=300):
    return json.loads(pb("calibrate", kind, units, p1, p2))["ms_per_unit"]


def tune(kind, p1, p2, which, lo, hi, target=1.0, units=300):
    """Scale parameter `which` (1 or 2) so a unit takes ~target ms; clip to [lo, hi]."""
    p = [p1, p2]
    for _ in range(4):
        ms = timed(kind, *p, units=units)
        new = min(max(p[which - 1] * target / ms, lo), hi)
        if abs(new / p[which - 1] - 1) < 0.03:
            break
        p[which - 1] = round(new)
    return p, timed(kind, *p, units=units if units < 300 else 500)


def guard_start(out, on_trip=None, handle=None):
    import thermal_guard
    g = thermal_guard.Guard(os.path.join(out, "guard.csv"), on_trip=on_trip, nvml_handle=handle)
    print("preflight:", g.preflight(timeout=900), flush=True)
    g.start()
    return g


def calibrate():
    info = json.loads(pb("info"))
    out = os.path.join(HERE, "out", time.strftime("calib_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    g = guard_start(out)
    kinds = {}
    try:
        kinds["fma"] = tune("fma", 20000, 0, 1, 100, 10**7)
        for k in AI_K:
            kinds[f"ai{k}"] = tune("ai", k, 4 << 20, 2, 1 << 14, info["ai_n4_max"])
        kinds["l2"] = tune("l2", info["l2_n4"], 8, 2, 1, 10**5)
        kinds["lowocc"] = tune("lowocc", 400000, 2, 1, 100, 10**8)
        kinds["launch"] = tune("launch", 50, 0, 1, 1, 10**5)
        kinds["pcie_h2d"] = tune("pcie", 8 << 20, 0, 1, 1 << 16, info["copy_bytes_max"])
        kinds["pcie_d2h"] = tune("pcie", 8 << 20, 1, 1, 1 << 16, info["copy_bytes_max"])
        kinds["host"] = ([1000, 0], timed("host", 1000, 0, units=300))
        if g.tripped:
            raise RuntimeError("guard tripped: " + g.tripped)
    finally:
        g.stop()
    base = {"ai": "ai", "pcie_h2d": "pcie", "pcie_d2h": "pcie"}
    cal = {"gpu": info["name"], "sms": info["sms"], "l2_bytes": info["l2_bytes"], "created": time.strftime("%Y-%m-%d %H:%M"),
           "kinds": {name: {"kind": base.get(name, "ai" if name.startswith("ai") else name),
                            "p1": p[0], "p2": p[1], "ms_per_unit": round(ms, 5)}
                     for name, (p, ms) in kinds.items()}}
    path = os.path.join(HERE, "calib_" + info["name"].split()[-2].lower() + info["name"].split()[-1].lower() + ".json")
    json.dump(cal, open(path, "w"), indent=1)
    json.dump(cal, open(os.path.join(out, "calib.json"), "w"), indent=1)
    for n, v in cal["kinds"].items():
        print(f"{n:9s} {v['kind']:7s} p1={v['p1']:<10} p2={v['p2']:<10} {v['ms_per_unit']:.3f} ms/unit")
    print("wrote", path, "| guard peaks:", g.peak)


def calibrate_v3():
    """Add the v3 kinds to the existing calibration file (old kinds unchanged):
    long kernels (one launch = 250 ms or 1 s) and two kernels overlapping in time."""
    cal = load_calib()
    path = sorted(__import__('glob').glob(os.path.join(HERE, 'calib_*.json')))[-1]
    out = os.path.join(HERE, 'out', time.strftime('calibv3_%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    g = guard_start(out)
    ai0 = cal['kinds']['ai0']
    new = {}
    try:
        for L in (250, 1000):
            u = max(3, round(2000 / L))
            new[f'fma_L{L}'] = ('fma', tune('fma', 20000 * L, 0, 1, 100, 10**10, target=L, units=u))
            for k in (0, 384):
                n0 = round(ai0['p2'] * L / ai0['ms_per_unit'])
                new[f'ai{k}_L{L}'] = ('aiw', tune('aiw', k, n0, 2, 1 << 20, 10**12, target=L, units=u))
        new['overlap'] = ('overlap', tune('overlap', 20000, ai0['p2'] // 2, 1, 100, 10**7))
        if g.tripped:
            raise RuntimeError('guard tripped: ' + g.tripped)
    finally:
        g.stop()
    for name, (kind, (p, ms)) in new.items():
        cal['kinds'][name] = {'kind': kind, 'p1': p[0], 'p2': p[1], 'ms_per_unit': round(ms, 5)}
        print(f'{name:12s} {kind:8s} p1={p[0]:<12} p2={p[1]:<14} {ms:.3f} ms/unit')
    cal['v3_added'] = time.strftime('%Y-%m-%d %H:%M')
    json.dump(cal, open(path, 'w'), indent=1)
    json.dump(cal, open(os.path.join(out, 'calib.json'), 'w'), indent=1)
    print('updated', path, '| guard peaks:', g.peak)


def load_calib():
    import glob
    paths = sorted(glob.glob(os.path.join(HERE, "calib_*.json")))
    if not paths:
        raise SystemExit("run `pb.py calibrate` first")
    return json.load(open(paths[-1]))


def characterize(caps):
    import gpu_control as G
    import pynvml
    import safe_clock
    cal = load_calib()
    out = os.path.join(HERE, "out", time.strftime("char_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    names = list(cal["kinds"])
    phases = os.path.join(out, "char.phases")
    with open(phases, "w") as f:
        f.write("idle 1000\n")
        for n in names:
            v = cal["kinds"][n]
            units = max(1, round(3000 / v["ms_per_unit"]))
            f.write(f"{v['kind']} {units} {v['p1']} {v['p2']}  # {n}\n")
            f.write("idle 300\n")
    line_of = {}
    for i, ln in enumerate(open(phases), 1):
        if "#" in ln:
            line_of[i] = ln.split("#")[1].strip()
    G.init()
    safe_clock.install(G, os.path.join(out, "clock_cmds.csv"))
    child = [None]

    def trip(why):
        print("GUARD TRIP:", why, flush=True)
        if child[0] is not None and child[0].poll() is None:
            child[0].terminate()
        G.reset_clocks()

    g = guard_start(out, trip, G._handle)
    dur, sig = {}, {}
    try:
        for cap in caps:
            if g.tripped:
                break
            if cap:
                G.set_cap(cap)
            else:
                G.reset_clocks()
            t0 = time.time()
            while time.time() - t0 < 2.5:
                G.read()
                time.sleep(0.1)
            ticks = os.path.join(out, f"ticks_cap{cap}.csv")
            _, last = pynvml.nvmlDeviceGetSamples(G._handle, pynvml.NVML_GPU_UTILIZATION_SAMPLES, 0)
            ts0 = max(s.timeStamp for s in last) if last else 0
            # one tick per unit: long kinds (1 s units) need a tick inside every phase (test programs keep 5)
            child[0] = subprocess.Popen(["taskset", "-c", "7", BIN, "run", phases, ticks],   # pinned: launch kind is CPU-bound
                                        env=dict(ENV, PHASEBENCH_TICK="1"),
                                        stdout=subprocess.PIPE, text=True)
            power, samples = [], []
            while child[0].poll() is None:
                G.read()
                power.append((time.time(), pynvml.nvmlDeviceGetPowerUsage(G._handle) / 1000))
                if cap == 0:      # drain internal samples often: the driver buffer is short
                    for kind, nm in ((pynvml.NVML_GPU_UTILIZATION_SAMPLES, "util"),
                                     (pynvml.NVML_MEMORY_UTILIZATION_SAMPLES, "mem")):
                        try:
                            _, ss = pynvml.nvmlDeviceGetSamples(G._handle, kind, ts0)
                            samples += [(s.timeStamp / 1e6, nm, s.sampleValue.uiVal) for s in ss]
                        except pynvml.NVMLError:
                            pass
                time.sleep(0.1)
            if child[0].returncode != 0:
                raise RuntimeError(f"phasebench exited {child[0].returncode}")
            hdr = open(ticks).readline().split()
            epoch0 = float(hdr[2])
            rows = list(csv.DictReader(ln for ln in open(ticks) if not ln.startswith("#")))
            for ln, name in line_of.items():
                sel = [r for r in rows if int(r["line"]) == ln]
                if not sel:
                    print("no ticks for", name, "- skipped", flush=True)
                    continue
                prev = [r for r in rows if int(r["tick"]) < int(sel[0]["tick"])][-1]
                t_a, t_b = float(prev["t_s"]), float(sel[-1]["t_s"])
                dur[(cap, name)] = t_b - t_a
                if cap == 0:
                    a, b = epoch0 + t_a + 0.5, epoch0 + t_b - 0.1      # skip the first 0.5 s of the phase
                    s = {}
                    for nm in ("util", "mem"):
                        v = sorted({(t, x) for t, k, x in samples if k == nm and a <= t <= b})
                        s[nm] = float(np.mean([x for _, x in v])) if v else float("nan")
                    pw = [p for t, p in power if a <= t <= b]
                    s["power"] = float(np.mean(pw)) if pw else float("nan")
                    sig[name] = s
            print(f"cap {cap or 'default'} done", flush=True)
    finally:
        G.reset_clocks()
        g.stop()
    F0 = 2720.0
    with open(os.path.join(out, "sensitivity.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "util_pct", "mem_util_pct", "power_w"]
                   + [f"slowdown_pct_{c}" for c in caps if c] + [f"model_pct_{c}" for c in caps if c])
        for name in names:
            s = sig.get(name, {})
            b = min(max(s.get("util", 0) / 100 * (1 - 0.9 * s.get("mem", 0) / 100), 0), 1)
            row = [name, f"{s.get('util', float('nan')):.0f}", f"{s.get('mem', float('nan')):.0f}",
                   f"{s.get('power', float('nan')):.0f}"]
            row += [f"{100 * (dur[(c, name)] / dur[(0, name)] - 1):.2f}" if (c, name) in dur else "" for c in caps if c]
            row += [f"{100 * (b * F0 / c + 1 - b - 1):.2f}" for c in caps if c]
            w.writerow(row)
    print(open(os.path.join(out, "sensitivity.csv")).read())
    print("guard peaks:", g.peak, "| tripped:", g.tripped, "| clocks:", safe_clock.summary(), "| out:", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        calibrate()
    elif len(sys.argv) > 1 and sys.argv[1] == "calibrate_v3":
        calibrate_v3()
    elif len(sys.argv) > 1 and sys.argv[1] == "characterize":
        characterize([int(c) for c in sys.argv[2:]] or [0, 2400, 2100, 1800])
    else:
        print(__doc__)
