"""Does polling NVML change the measured energy? And does NVML's clock reading lag?

A: one fixed 16 s program (fma <-> ai0, 1 s each) at default and 2100 MHz, with different polling:
   none (counter read only before/after), full G.read() every 300 / 50 / 20 ms, and 20 ms without
   the energy counter ("noE": power, clock, util only).
B: fma only, cap toggled every 3 s; NVML clock polled every 5 ms vs the real speed from per-unit ticks.
"""
import csv, json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BS = os.path.join(HERE, "..")
sys.path[:0] = [HERE, BS, os.path.join(BS, "..", "drlcap_faithful")]
import gpu_control as G, safe_clock, thermal_guard, pynvml
from scenarios import load_calib
UUID = "GPU-16e1da48-3185-15f7-c3fe-f48c4502a770"
out = os.path.join(HERE, "out", time.strftime("energypoll_%Y%m%d_%H%M%S")); os.makedirs(out)
k = load_calib()["kinds"]
def line(n, ms): v = k[n]; return f"{v['kind']} {round(ms/v['ms_per_unit'])} {v['p1']} {v['p2']}\n"
pa = os.path.join(out, "a.phases"); open(pa, "w").write("".join(line("fma", 1000)+line("ai0", 1000) for _ in range(8)))
pb = os.path.join(out, "b.phases"); open(pb, "w").write(line("fma", 18000))
G.init(); safe_clock.install(G, os.path.join(out, "clock.csv"))
h = G._handle
child = [None]
def trip(w):
    print("GUARD TRIP", w)
    if child[0] and child[0].poll() is None: child[0].terminate()
    G.reset_clocks()
g = thermal_guard.Guard(os.path.join(out, "guard.csv"), on_trip=trip, nvml_handle=h); g.preflight(900); g.start()
def start(p, t, **e):
    child[0] = subprocess.Popen([os.path.join(HERE, "phasebench"), "run", p, t], env=dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, **e), stdout=subprocess.DEVNULL)
    return child[0]
rows = []
try:
    for rep in range(2):
        for cap in (0, 2100):
            for mode in ("none", "300", "50", "20", "20noE"):
                if g.tripped: raise SystemExit(g.tripped)
                (G.set_cap(cap) if cap else G.reset_clocks())
                t0 = time.time()
                while time.time()-t0 < 2.5: safe_clock.flush(); time.sleep(.1)
                e0 = G.energy_j(); t0 = time.time(); p = start(pa, os.path.join(out, "t.csv")); n = 0; pw = []
                while p.poll() is None:
                    if mode == "none": time.sleep(.05); continue
                    if mode == "20noE":
                        pw.append(pynvml.nvmlDeviceGetPowerUsage(h)/1000); pynvml.nvmlDeviceGetClockInfo(h, 1); pynvml.nvmlDeviceGetUtilizationRates(h); time.sleep(.02)
                    else: pw.append(G.read()["power"]); time.sleep(int(mode)/1000)
                    n += 1
                wall = time.time()-t0; e = G.energy_j()-e0
                rows.append(dict(rep=rep, cap=cap or "default", poll=mode, reads=n, wall_s=round(wall, 2), energy_J=round(e), counter_W=round(e/wall, 1), mean_power_W=round(float(np.mean(pw)), 1) if pw else ""))
                print(rows[-1], flush=True)
    w = csv.DictWriter(open(os.path.join(out, "energy.csv"), "w", newline=""), list(rows[0])); w.writeheader(); w.writerows(rows)
    G.reset_clocks(); time.sleep(2.5)
    tb = os.path.join(out, "tb.csv"); p = start(pb, tb, PHASEBENCH_TICK="1"); t0 = time.time(); clk = []; ev = []; nxt = t0+3; caps = [2100, 2700]*4; i = 0
    while p.poll() is None:
        now = time.time()
        if now > nxt and i < 5:
            a = time.time(); G.set_cap(caps[i]); ev.append((a, time.time(), caps[i])); i += 1; nxt = now+3
        clk.append((time.time(), pynvml.nvmlDeviceGetClockInfo(h, 1))); time.sleep(.005)
    L = open(tb).read().splitlines(); ep = float(L[0].split()[2]); t = np.array([float(r["t_s"]) for r in csv.DictReader(L[1:])])+ep
    d = np.diff(t)*1000; tm = t[1:]; med = np.convolve(d, np.ones(15)/15, "same")
    for a, b, c in ev:
        thr = 1.14; real = [x for x, y in zip(tm, med) if a-.05 < x < a+2.5 and ((y > thr) if c == 2100 else (y < thr))]
        nv = [x for x, y in clk if a < x < a+2.5 and ((y < 2400) if c == 2100 else (y > 2400))]
        print(f"cap->{c}: command took {1e3*(b-a):.0f} ms; real speed changed {1e3*(real[0]-a):.0f} ms, NVML clock changed {1e3*(nv[0]-a) if nv else float('nan'):.0f} ms after the request", flush=True)
finally:
    G.reset_clocks(); g.stop(); print("peaks", g.peak, "out", out)
