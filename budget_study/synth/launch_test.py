"""Launch-kind drift test (15 Dec): is the run-to-run spread of the `launch` kind CPU-side?

Interleaves default-clock and 2100 MHz runs of a launch-only phase file (3 s each),
3 pairs unpinned, then 3 pairs pinned to one CPU core with taskset; reports ms/unit.
Safety: GPU 1 only, clocks through safe_clock, thermal_guard. ~4 min.
  python synth/launch_test.py
"""
import csv
import json
import os
import statistics as st
import subprocess
import time

import pb
from pb import BIN, ENV, HERE
import gpu_control as G  # noqa: E402  (path set up by pb)
import safe_clock  # noqa: E402

OUT = os.path.join(HERE, "out", time.strftime("launchtest_%Y%m%d_%H%M%S"))
CORE = "7"


def main():
    os.makedirs(OUT)
    c = json.load(open(os.path.join(HERE, "calib_4070ti.json")))["kinds"]["launch"]
    phases = os.path.join(OUT, "launch.phases")
    open(phases, "w").write(f"launch 3000 {c['p1']} 0  # launch\n")
    G.init()
    safe_clock.install(G, os.path.join(OUT, "clock_cmds.csv"))
    child = [None]

    def trip(why):
        print("GUARD TRIP:", why, flush=True)
        if child[0] is not None and child[0].poll() is None:
            child[0].terminate()
        G.reset_clocks()

    g = pb.guard_start(OUT, trip, G._handle)
    res = []
    try:
        for pin in (False, True):
            for rep in range(3):
                for cap in (0, 2100):
                    if g.tripped:
                        raise SystemExit("guard: " + g.tripped)
                    G.set_cap(cap) if cap else G.reset_clocks()
                    t0 = time.time()
                    while time.time() - t0 < 2.5:
                        G.read()
                        time.sleep(0.1)
                    ticks = os.path.join(OUT, f"ticks_{'pin' if pin else 'free'}_{rep}_{cap}.csv")
                    cmd = (["taskset", "-c", CORE] if pin else []) + [BIN, "run", phases, ticks]
                    child[0] = subprocess.Popen(cmd, env=ENV, stdout=subprocess.DEVNULL)
                    child[0].wait()
                    rows = list(csv.DictReader(ln for ln in open(ticks) if not ln.startswith("#")))
                    ms = 1000 * (float(rows[-1]["t_s"]) - float(rows[1]["t_s"])) / (int(rows[-1]["units_done"]) - int(rows[1]["units_done"]))
                    res.append((pin, rep, cap, ms))
                    print(f"pin={pin} rep={rep} cap={cap or 'default'} {ms:.4f} ms/unit", flush=True)
    finally:
        G.reset_clocks()
        g.stop()
    with open(os.path.join(OUT, "launch_test.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("pinned", "rep", "cap", "ms_per_unit")] + res)
    for pin in (False, True):
        d = [x[3] for x in res if x[0] == pin and x[2] == 0]
        k = [x[3] for x in res if x[0] == pin and x[2] == 2100]
        print(f"pinned={pin}: default {st.mean(d):.4f} (spread {100*(max(d)-min(d))/st.mean(d):.1f} %), "
              f"2100 {st.mean(k):.4f} (spread {100*(max(k)-min(k))/st.mean(k):.1f} %), slowdown {100*(st.mean(k)/st.mean(d)-1):+.2f} %")


if __name__ == "__main__":
    main()
