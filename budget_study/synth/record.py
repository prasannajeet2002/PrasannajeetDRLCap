"""Run phasebench scenarios at fixed clock conditions and record everything.

  python synth/record.py [--scen a,b,...] [--out DIR]    (resumes an existing DIR)

For each scenario, runs in this order (interleaved so slow drift such as
heating affects all conditions alike): ref r0, cap 2400, ref r1, cap 2100,
ref r2. "ref" = NVIDIA default clocks; the reference runs give the true
default-clock timeline and its run-to-run noise.

Per run it saves:
  ticks_<scen>_<cond>.csv   phasebench heartbeats (ground truth)
  tel_<scen>_<cond>.csv     NVML every 50 ms: 1 s-snapshot util and mem util,
                            power, SM clock, temperature, energy counter
  drv_<scen>_<cond>.csv     driver's internal utilisation samples (200 ms)
and appends to runs.csv. Safety: GPU 1 only, safe_clock, thermal_guard
(on a trip: stop the benchmark, reset clocks, end the session), skip a run
if another process is using GPU 1.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import pynvml

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.join(HERE, "..")
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "..", "drlcap_faithful"))
import gpu_control as G  # noqa: E402
import safe_clock  # noqa: E402
import thermal_guard  # noqa: E402

UUID = "GPU-16e1da48-3185-15f7-c3fe-f48c4502a770"
BIN = os.path.join(HERE, "phasebench")
CONDS = [("r0", 0), ("c2400", 2400), ("r1", 0), ("c2100", 2100), ("r2", 0)]
POLL = 0.05


def others_on_gpu():
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(G._handle)
    except pynvml.NVMLError:
        return False
    # small contexts (remote desktop, display server: a few MB) are not GPU jobs
    return any(p.pid != os.getpid() and (p.usedGpuMemory or 0) > 200 * 2**20 for p in procs)


def tick_env(phases):
    """PHASEBENCH_TICK=1 for programs with long kernels (one unit >= 250 ms)."""
    txt = open(phases).read()
    return {"PHASEBENCH_TICK": "1"} if ("_L250" in txt or "_L1000" in txt) else {}


def run_one(out, scen, cond, cap, guard, child):
    tag = f"{scen}_{cond}"
    ticks = os.path.join(out, f"ticks_{tag}.csv")
    if os.path.exists(ticks):
        return "exists"
    if cap:
        G.set_cap(cap)
    else:
        G.reset_clocks()
    t0 = time.time()
    while time.time() - t0 < 3.0:              # safe_clock sends the cap; clocks settle
        G.read()
        time.sleep(0.1)
    if others_on_gpu():
        return "skipped: GPU busy"
    _, last = pynvml.nvmlDeviceGetSamples(G._handle, pynvml.NVML_GPU_UTILIZATION_SAMPLES, 0)
    ts = {pynvml.NVML_GPU_UTILIZATION_SAMPLES: max((s.timeStamp for s in last), default=0)}
    ts[pynvml.NVML_MEMORY_UTILIZATION_SAMPLES] = ts[pynvml.NVML_GPU_UTILIZATION_SAMPLES]
    tel, drv = [], []
    e0 = G.energy_j()
    child[0] = subprocess.Popen([BIN, "run", os.path.join(HERE, "scenarios", scen + ".phases"), ticks + ".part"],
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=UUID,
                                         **tick_env(os.path.join(HERE, "scenarios", scen + ".phases"))),
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    while child[0].poll() is None:
        r = G.read()
        tel.append((time.time(), r["util"], r["mem_util"], r["power"], r["clock"], r["temp"], r["energy_j"] - e0))
        for kind, nm in ((pynvml.NVML_GPU_UTILIZATION_SAMPLES, "util"), (pynvml.NVML_MEMORY_UTILIZATION_SAMPLES, "mem")):
            try:
                _, ss = pynvml.nvmlDeviceGetSamples(G._handle, kind, ts[kind])
            except pynvml.NVMLError:
                continue
            for s in ss:
                if s.timeStamp > ts[kind]:
                    drv.append((s.timeStamp / 1e6, nm, s.sampleValue.uiVal))
            if ss:
                ts[kind] = max(ts[kind], max(s.timeStamp for s in ss))
        time.sleep(POLL)
    err = child[0].stderr.read()
    if child[0].returncode != 0:
        return f"failed ({child[0].returncode}): {err.strip()[:200]}"
    with open(os.path.join(out, f"tel_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "util", "mem_util", "power", "clock", "temp", "energy_j"])
        w.writerows(tel)
    with open(os.path.join(out, f"drv_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "kind", "value"])
        w.writerows(sorted(drv))
    os.replace(ticks + ".part", ticks)
    last_t = open(ticks).read().strip().splitlines()[-1].split(",")[-1]
    return f"ok {float(last_t):.2f} s, {tel[-1][-1]:.0f} J"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "out", time.strftime("record_%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    man = json.load(open(os.path.join(HERE, "scenarios", "manifest.json")))
    scens = a.scen.split(",") if a.scen else list(man["scenarios"])
    os.makedirs(a.out, exist_ok=True)
    json.dump({"scenarios": scens, "conds": CONDS, "manifest": man}, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    G.init()
    safe_clock.install(G, os.path.join(a.out, "clock_cmds.csv"))
    child = [None]

    def trip(why):
        print("GUARD TRIP:", why, flush=True)
        if child[0] is not None and child[0].poll() is None:
            child[0].terminate()
        G.reset_clocks()

    guard = thermal_guard.Guard(os.path.join(a.out, "guard.csv"), on_trip=trip, nvml_handle=G._handle)
    print("preflight:", guard.preflight(timeout=1800), flush=True)
    guard.start()
    try:
        with open(os.path.join(a.out, "runs.csv"), "a", newline="") as f:
            w = csv.writer(f)
            for scen in scens:
                for cond, cap in CONDS:
                    if guard.tripped:
                        raise SystemExit("stopped by guard: " + guard.tripped)
                    res = run_one(a.out, scen, cond, cap, guard, child)
                    w.writerow([time.strftime("%H:%M:%S"), scen, cond, cap, res])
                    f.flush()
                    print(f"{time.strftime('%H:%M:%S')} {scen:22s} {cond:6s} {res}", flush=True)
    finally:
        G.reset_clocks()
        guard.stop()
        print("guard peaks:", guard.peak, "| clocks:", safe_clock.summary(), "| out:", a.out, flush=True)


if __name__ == "__main__":
    main()
