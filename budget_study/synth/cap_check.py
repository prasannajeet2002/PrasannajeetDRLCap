"""Short GPU check of phasebench under clock caps (about one minute).

  python synth/cap_check.py [caps...]          default: 0 2400 2100  (0 = NVIDIA default)

For each cap it runs synth/check.phases (3 s compute, 1 s idle, 3.3 s memory)
and reports how much longer each phase takes than at the default clock,
next to what the speed model predicts. During the default run it also polls
NVML every 10 ms to find how often utilisation and power readings refresh.

Safety: clocks only through safe_clock (clipped, at most one command per 2 s,
reset on exit); thermal_guard preflight and watch (resets clocks and stops
the benchmark on a trip). GPU 1 (RTX 4070 Ti) only.
"""
import csv
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.join(HERE, "..")
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "..", "drlcap_faithful"))

import gpu_control as G  # noqa: E402
import safe_clock  # noqa: E402
import thermal_guard  # noqa: E402

UUID = "GPU-16e1da48-3185-15f7-c3fe-f48c4502a770"
F0 = 2720.0
OUT = os.path.join(HERE, "out", time.strftime("capcheck_%Y%m%d_%H%M%S"))
_child = None


def run_bench(tag, poll=False):
    global _child
    log = os.path.join(OUT, f"ticks_{tag}.csv")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=UUID)
    samples = []
    _child = subprocess.Popen([os.path.join(HERE, "phasebench_v1"), os.path.join(HERE, "check.phases"), log], env=env)
    while _child.poll() is None:
        if poll:
            r = G.read()
            samples.append((time.perf_counter(), r["util"], r["mem_util"], r["power"], r["clock"]))
            time.sleep(0.01)
        else:
            G.read()                          # also lets safe_clock flush a pending cap
            time.sleep(0.1)
    if _child.returncode != 0:
        raise RuntimeError(f"phasebench exited {_child.returncode}")
    rows = list(csv.DictReader(ln for ln in open(log) if not ln.startswith("#")))
    dur = {}
    for k in ("C", "I", "M"):
        ph = [r for r in rows if r["kind"] == k]
        prev = [r for r in rows if int(r["tick"]) < int(ph[0]["tick"])][-1]
        dur[k] = float(ph[-1]["t_s"]) - float(prev["t_s"])
    return dur, samples


def refresh_periods(samples):
    out = {}
    for i, name in ((1, "util"), (2, "mem_util"), (3, "power"), (4, "clock")):
        ch = [samples[j][0] for j in range(1, len(samples)) if samples[j][i] != samples[j - 1][i]]
        gaps = [b - a for a, b in zip(ch, ch[1:])]
        gaps.sort()
        out[name] = (len(ch), gaps[len(gaps) // 2] if gaps else None)
    return out


def main():
    caps = [int(c) for c in sys.argv[1:]] or [0, 2400, 2100]
    os.makedirs(OUT, exist_ok=True)
    G.init()
    safe_clock.install(G, os.path.join(OUT, "clock_cmds.csv"))

    def trip(why):
        print("GUARD TRIP:", why, flush=True)
        if _child is not None and _child.poll() is None:
            _child.terminate()
        G.reset_clocks()

    guard = thermal_guard.Guard(os.path.join(OUT, "guard.csv"), on_trip=trip, nvml_handle=G._handle)
    print("preflight:", guard.preflight(timeout=600), flush=True)
    guard.start()
    res = {}
    try:
        for cap in caps:
            if guard.tripped:
                break
            if cap:
                G.set_cap(cap)
                t0 = time.time()
                while time.time() - t0 < 2.5:      # let safe_clock send it and the clock settle
                    G.read()
                    time.sleep(0.1)
            else:
                G.reset_clocks()
            dur, samples = run_bench(f"cap{cap}", poll=(cap == 0))
            res[cap] = dur
            print(f"cap {cap or 'default'}: C {dur['C']:.3f} s  I {dur['I']:.3f} s  M {dur['M']:.3f} s", flush=True)
            if samples:
                for k, (n, med) in refresh_periods(samples).items():
                    print(f"  NVML {k}: {n} changes, median gap {med and round(med * 1000)} ms", flush=True)
    finally:
        G.reset_clocks()
        guard.stop()
    base = res.get(0)
    if base:
        with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cap_mhz", "phase", "seconds", "slowdown_pct", "model_pct"])
            for cap, d in res.items():
                for k, b in (("C", 1.0), ("M", 0.1), ("I", 0.0)):
                    model = 100 * (b * F0 / cap + 1 - b - 1) if cap else 0.0
                    sl = 100 * (d[k] / base[k] - 1)
                    w.writerow([cap or "default", k, f"{d[k]:.3f}", f"{sl:.2f}", f"{model:.2f}"])
                    print(f"cap {cap or 'default':>7} {k}: slowdown {sl:6.2f} %   speed model {model:6.2f} %")
    print("peaks:", guard.peak, "guard:", guard.tripped, "| clock cmds:", safe_clock.summary())
    print("out:", OUT)


if __name__ == "__main__":
    main()
