"""How fast do NVML readings follow a change in the workload? (default clocks)

  python synth/nvml_refresh.py

Runs phasebench with compute and memory phases alternating every P ms
(P = 500, 100, 20) and reads NVML every 5 ms: utilisation, memory
utilisation, power. Also pulls NVML's own timestamped utilisation samples
(nvmlDeviceGetSamples), which the driver keeps at its internal rate.
Reports how often each reading changes and how far the memory-utilisation
reading lags behind the true phase switches recorded by phasebench.
No clock commands; thermal_guard preflight and watch.
"""
import csv
import os
import subprocess
import sys
import time

import numpy as np
import pynvml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import thermal_guard  # noqa: E402

UUID = "GPU-16e1da48-3185-15f7-c3fe-f48c4502a770"
OUT = os.path.join(HERE, "out", time.strftime("nvmlrefresh_%Y%m%d_%H%M%S"))
PERIODS = [500, 100, 20]
TOTAL_MS = 6000


def main():
    os.makedirs(OUT, exist_ok=True)
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(1)
    assert "4070 Ti" in pynvml.nvmlDeviceGetName(h)
    child = [None]

    def trip(why):
        print("GUARD TRIP:", why)
        if child[0] is not None and child[0].poll() is None:
            child[0].terminate()

    guard = thermal_guard.Guard(os.path.join(OUT, "guard.csv"), on_trip=trip, nvml_handle=h)
    print("preflight:", guard.preflight(timeout=600))
    guard.start()
    summary = []
    try:
        for p in PERIODS:
            if guard.tripped:
                break
            phases = os.path.join(OUT, f"alt{p}.phases")
            with open(phases, "w") as f:
                f.write("I 500\n")
                for _ in range(TOTAL_MS // (2 * p)):
                    f.write(f"C {p}\nM {p}\n")
            ticks = os.path.join(OUT, f"ticks_alt{p}.csv")
            try:                                           # drain old internal samples
                _, last = pynvml.nvmlDeviceGetSamples(h, pynvml.NVML_GPU_UTILIZATION_SAMPLES, 0)
                ts0 = max(s.timeStamp for s in last) if last else 0
            except pynvml.NVMLError:
                ts0 = None
            child[0] = subprocess.Popen([os.path.join(HERE, "phasebench_v1"), phases, ticks],
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=UUID))
            rows = []
            while child[0].poll() is None:
                u = pynvml.nvmlDeviceGetUtilizationRates(h)
                rows.append((time.time(), u.gpu, u.memory, pynvml.nvmlDeviceGetPowerUsage(h) / 1000))
                time.sleep(0.005)
            internal = []
            if ts0 is not None:
                for kind, name in ((pynvml.NVML_GPU_UTILIZATION_SAMPLES, "gpu"),
                                   (pynvml.NVML_MEMORY_UTILIZATION_SAMPLES, "mem")):
                    try:
                        _, ss = pynvml.nvmlDeviceGetSamples(h, kind, ts0)
                        internal += [(s.timeStamp / 1e6, name, s.sampleValue.uiVal) for s in ss]
                    except pynvml.NVMLError as e:
                        print("  nvmlDeviceGetSamples", name, e)
            with open(os.path.join(OUT, f"poll_alt{p}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "util", "mem_util", "power"])
                w.writerows(rows)
            with open(os.path.join(OUT, f"internal_alt{p}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "kind", "value"])
                w.writerows(sorted(internal))
            a = np.array(rows)
            res = {"period_ms": p}
            for i, k in ((1, "util"), (2, "mem_util"), (3, "power")):
                ch = a[1:, 0][np.diff(a[:, i]) != 0]
                res[f"{k}_changes"] = len(ch)
                res[f"{k}_median_gap_ms"] = round(1000 * float(np.median(np.diff(ch))), 1) if len(ch) > 2 else None
            m = a[:, 2]
            res["mem_util_min_max"] = (int(m[len(m) // 5:].min()), int(m[len(m) // 5:].max()))
            for name in ("gpu", "mem"):
                ts = sorted(t for t, k, _ in internal if k == name)
                res[f"internal_{name}_n"] = len(ts)
                res[f"internal_{name}_gap_ms"] = round(1000 * float(np.median(np.diff(ts))), 1) if len(ts) > 2 else None
            vals = [v for t, k, v in internal if k == "mem"]
            res["internal_mem_min_max"] = (min(vals), max(vals)) if vals else None
            summary.append(res)
            print(res, flush=True)
            time.sleep(1)
    finally:
        guard.stop()
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        for r in summary:
            f.write(repr(r) + "\n")
    print("peaks:", guard.peak, "| out:", OUT)


if __name__ == "__main__":
    main()
