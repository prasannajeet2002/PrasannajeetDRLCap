"""Online slowdown-budget controllers on phasebench, with ground truth.

  python synth/control.py --scen alt_1000ms --policy fixed --interval 0.3 --margin 1.0
  python synth/control.py --scen alt_1000ms --policy adaptive
  python synth/control.py --scen alt_1000ms --policy oracle --interval 0.3

All policies pick, at every reading, the LOWEST cap they consider safe
(a non-learning controller, so the result shows the effect of interval and
margin alone; the same shields can wrap DRLCap's agent later).

  fixed     reading every --interval s; budget check with --margin pp (the
            current shield): keep caps c with (T+D)/(W + D s(c)) - 1 <= delta - margin,
            s(c) from the current speed-model inputs (driver 200 ms samples).
  adaptive  rate-aware (this work): b_hi = highest clock sensitivity seen in
            the last 2 s; caps must keep the predicted slowdown with b_hi
            within delta - eps; the next reading is taken after the longest
            interval in [0.2, 2] s over which even a fully clock-bound phase
            at the chosen cap could not reach delta (time to violation).
  guarded   rate-bound rule (this work, v2): cap c is allowed only if a FULLY
            clock-bound next interval (b = 1) at c keeps the running slowdown within
            delta - eps after D_MIN (the actuation delay), so the cap choice does not
            trust the current sensitivity reading; the next reading comes after the
            longest D in [0.2, 2] s for which that worst case still holds.
            Early in a run (little work done) this keeps caps high; as work
            accumulates, the same headroom allows deeper caps.
  oracle_guarded  guarded rule on the TRUE slowdown (progress record).
  kguarded  guarded rule on the kernel-timing slowdown estimate (kest.py, CUPTI
            tracer libkernel_stream2.so), deployable.
  kprobe    kguarded + probing: when over 30 % of the last second's kernel time
            has no reference duration, run one 0.35 s interval at the highest cap
            (costs no slowdown) so those kernels get a reference.
  none      never caps (NVIDIA default clocks): same-session energy reference.
  oracle    reads the TRUE slowdown live from phasebench's progress record
            and the reference timeline; same rule as fixed with margin 0.
            Not deployable: the best any estimator could do.

Ground truth afterwards with truth.py-style alignment (same tick sequence as
the reference runs in --ref). Safety: safe_clock, thermal_guard, GPU 1 only.
"""
import argparse
import csv
import glob
import json
import mmap
import os
import struct
import subprocess
import sys
import time

import numpy as np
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
F0, GM = 2720.0, 0.9
IDLE_W = 58.0                                # W: below this the GPU runs no kernel (4070 Ti)
CAPS = list(range(2100, 2746, 15))          # DRLCap's 44 caps
EPS = 0.5                                    # adaptive: estimator error allowance (pp)
D_MIN, D_MAX = 0.2, 2.0
CLOCK_MIN_INTERVAL = 0.2


def speed(b, f):
    return 1.0 / (b * F0 / max(f, 1.0) + 1.0 - b)


def fast_read():
    """Clock reading for the 20 ms loop. NOT G.read(): that also reads the energy counter, and each
    read of it discards ~11 ms worth of energy (energy_poll_test.py: -46 % at 20 ms, -3 % at 300 ms).
    The counter is read only before and after a run."""
    safe_clock.flush()
    return {"clock": float(pynvml.nvmlDeviceGetClockInfo(G._handle, pynvml.NVML_CLOCK_SM))}


class Drv:
    """Driver utilisation samples (200 ms), drained on every read."""

    def __init__(self, h):
        self.h = h
        _, last = pynvml.nvmlDeviceGetSamples(h, pynvml.NVML_GPU_UTILIZATION_SAMPLES, 0)
        self.ts = max((s.timeStamp for s in last), default=0)
        self.buf = []                       # (t, util, mem)

    def drain(self):
        new = {}
        top = self.ts
        for kind, nm in ((pynvml.NVML_GPU_UTILIZATION_SAMPLES, "u"), (pynvml.NVML_MEMORY_UTILIZATION_SAMPLES, "m")):
            try:
                _, ss = pynvml.nvmlDeviceGetSamples(self.h, kind, self.ts)
            except pynvml.NVMLError:
                continue
            for s in ss:
                if s.timeStamp > self.ts:
                    new.setdefault(s.timeStamp, {})[nm] = s.sampleValue.uiVal
                    top = max(top, s.timeStamp)
        self.ts = top
        for t in sorted(new):
            self.buf.append((t / 1e6, new[t].get("u", 0), new[t].get("m", 0)))
        self.buf = self.buf[-100:]

    def b_since(self, t0):
        sel = [(u, m) for t, u, m in self.buf if t > t0]
        if not sel:
            sel = [(u, m) for _, u, m in self.buf[-1:]]
        if not sel:
            return 0.0
        bs = [min(max(u / 100 * (1 - GM * m / 100), 0), 1) for u, m in sel]
        return float(np.mean(bs))

    def b_max(self, t0):
        bs = [min(max(u / 100 * (1 - GM * m / 100), 0), 1) for t, u, m in self.buf if t > t0]
        return max(bs) if bs else 0.0


class Progress:
    FMT = "<Qdqiid ii"

    def __init__(self, path):
        self.path, self.m = path, None

    def read(self):
        if self.m is None:
            try:
                f = open(self.path, "rb")
                self.m = mmap.mmap(f.fileno(), 64, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                return None
        for _ in range(10):
            a = struct.unpack_from("<Q", self.m, 0)[0]
            v = struct.unpack_from("<Qdqiid", self.m, 0)
            b = struct.unpack_from("<Q", self.m, 0)[0]
            if a == b and a % 2 == 0 and a > 0:     # a == 0: warm-up, timing not started yet (fix 15 Dec)
                return {"t": v[1], "units": v[2]}
        return None


def tick_env(phases):
    """PHASEBENCH_TICK=1 for programs with long kernels (one unit >= 250 ms)."""
    txt = open(phases).read()
    return {"PHASEBENCH_TICK": "1"} if ("_L250" in txt or "_L1000" in txt) else {}


def ref_timeline(ref_dir, scen):
    """Mean reference time per units_done (piecewise-linear), from record.py's r* runs."""
    curves = []
    for p in sorted(glob.glob(os.path.join(ref_dir, f"ticks_{scen}_r*.csv"))):
        rows = list(csv.DictReader(ln for ln in open(p) if not ln.startswith("#")))
        curves.append((np.array([int(r["units_done"]) for r in rows]), np.array([float(r["t_s"]) for r in rows])))
    if not curves:
        raise SystemExit(f"no reference runs for {scen} in {ref_dir}")
    n = min(len(c[0]) for c in curves)
    return curves[0][0][:n], np.mean([c[1][:n] for c in curves], axis=0), curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", required=True)
    ap.add_argument("--policy", choices=["fixed", "adaptive", "guarded", "oracle", "oracle_guarded", "kguarded", "kprobe", "none", "sched"], required=True)
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=5.0)
    ap.add_argument("--ref", default=None, help="record.py directory with reference runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--trace", action="store_true", help="run under the CUPTI tracer (implied by k* policies)")
    ap.add_argument("--kest", default="v2", choices=["v2", "v3a", "v3b", "v3c", "v3e", "v3f", "v3g"], help="kernel-timing estimator variant")
    ap.add_argument("--kbuf", type=int, default=0, help="CUPTI buffer size in KB (0 = library default, 32)")
    ap.add_argument("--eps", type=float, default=EPS, help="error allowance for guarded rules (pp)")
    ap.add_argument("--sched", default="0:4,2100:4,2400:4,2250:4",
                    help="policy sched: cycle of cap:seconds (0 = default clocks)")
    a = ap.parse_args()
    ref = a.ref or open(os.path.join(HERE, "out", "LATEST_RECORD")).read().strip()
    if not os.path.isabs(ref):
        ref = os.path.join(BS, ref)
    out = a.out or os.path.join(HERE, "out", "control")
    os.makedirs(out, exist_ok=True)
    tag = a.tag or f"{a.scen}_{a.policy}_i{a.interval:g}_m{a.margin:g}"
    ru, rt, _ = ref_timeline(ref, a.scen)

    G.init()
    # benchmark control runs only: allow one clock command per 0.2 s (approved 2026-12-10;
    # the freezes were traced to overheating). thermal_guard stays on. Default elsewhere: 2 s.
    safe_clock.MIN_INTERVAL = CLOCK_MIN_INTERVAL
    safe_clock.install(G, os.path.join(out, f"clock_{tag}.csv"))
    child = [None]

    def trip(why):
        print("GUARD TRIP:", why, flush=True)
        if child[0] is not None and child[0].poll() is None:
            child[0].terminate()
        G.reset_clocks()

    guard = thermal_guard.Guard(os.path.join(out, f"guard_{tag}.csv"), on_trip=trip, nvml_handle=G._handle)
    guard.preflight(timeout=1800)
    guard.start()
    drv = Drv(G._handle)
    prog_path = os.path.join(out, f"progress_{tag}.bin")
    prog = Progress(prog_path)
    ticks = os.path.join(out, f"ticks_{tag}.csv")
    log = []
    delta = a.delta
    kpol = a.policy in ("kguarded", "kprobe")
    sched = [(int(c), float(d)) for c, d in (x.split(":") for x in a.sched.split(","))]
    if a.policy == "sched":
        a.trace = True
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, PHASEBENCH_PROGRESS=prog_path)
    env.update(tick_env(os.path.join(HERE, "scenarios", a.scen + ".phases")))
    kest = None
    if kpol or a.trace:
        import kest_v3 as KE
        kdir = os.path.join(out, f"ktrace_{tag}")
        os.makedirs(kdir, exist_ok=True)
        env.update(CUDA_INJECTION64_PATH=os.path.join(BS, "cupti", os.environ.get("KSTREAM_LIB", "libkernel_stream2.so")), KTRACE_DIR=kdir,
                   KSTREAM_FLUSH_MS="100")
        if a.kbuf:
            env["KSTREAM_BUF_KB"] = str(a.kbuf)
        if a.kest in ("v3a", "v3b", "v3c", "v3e", "v3f", "v3g"):
            import kest_variants as KV
            KCls = {"v3a": KV.KEst3a, "v3b": KV.KEst3b, "v3c": KV.KEst3c, "v3e": KV.KEst3e, "v3f": KV.KEst3f, "v3g": KV.KEst3g}[a.kest]
        else:
            KCls = KE.KEst
        kest = KCls(kdir, record=os.path.join(out, f"kin_{tag}.jsonl"))
    probe_until, last_probe, n_probe = 0.0, -10.0, 0
    try:
        G.reset_clocks()
        e0 = G.energy_j()
        child[0] = subprocess.Popen([BIN, "run", os.path.join(HERE, "scenarios", a.scen + ".phases"), ticks],
                                    env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        while prog.read() is None and child[0].poll() is None:
            time.sleep(0.01)
        t_start = time.time()
        W, T, last_t, cap = 0.0, 0.0, t_start, CAPS[-1]
        hist_b = []
        D = a.interval if a.policy in ("fixed", "oracle", "none") else D_MIN
        if a.policy == "sched":
            D = 0.2
        unk = 0.0
        lim_prev, t_check = safe_clock._current, t_start
        next_t = t_start + D
        while child[0].poll() is None:
            r0 = fast_read()                             # flushes a deferred cap (safe_clock)
            now = time.time()
            if kest is not None:
                kest.clock(now, r0["clock"])
                if safe_clock._current != lim_prev:   # a limit command went out since the last check
                    kest.limit(t_check, now, safe_clock._current)
                    lim_prev = safe_clock._current
                t_check = now
            if now < next_t:
                time.sleep(min(0.02, next_t - now))
                continue
            drv.drain()
            r = fast_read()
            f = r["clock"]
            dt = now - last_t
            b = drv.b_since(last_t)
            s = speed(b, f)
            W += dt * s
            T = now - t_start
            sig = T / W - 1 if W > 0 else 0.0
            hist_b.append((now, b))
            if a.policy in ("oracle", "oracle_guarded"):
                p = prog.read()
                if p is not None and p["units"] > 0:
                    t_ref = float(np.interp(p["units"], ru, rt))
                    if t_ref > 0.2:
                        sig = p["t"] / t_ref - 1
                        W = T / (1 + sig)
            if kest is not None:
                idle_t = [t for t, u, _ in drv.buf if u == 0]
                # 16 Dec: the driver can read 0 % while 1 s kernels run (hidden_ai384_L1000), so an idle
                # mark counts only if board power also says idle (RTX 4070 Ti: idle/host 46-48 W, any kernel >= 55 W)
                if idle_t and pynvml.nvmlDeviceGetPowerUsage(G._handle) / 1000 < IDLE_W:
                    kest.idle(max(idle_t))
                kest.update(now)
                sig_k, W_k, unk = kest.sigma(T, now, f)
                if kpol:
                    sig, W = sig_k, W_k
            dsig = delta / 100
            if kpol:
                lim = dsig - a.eps / 100
                ok = [c for c in CAPS if (T + D_MIN) / (W + D_MIN * speed(1.0, c)) - 1 <= lim]
                cap_new = min(ok) if ok else CAPS[-1]
                s_wc = speed(1.0, cap_new)
                D = D_MIN
                for cand in (2.0, 1.5, 1.0, 0.6, 0.4, 0.3, 0.2):
                    if (T + cand) / (W + cand * s_wc) - 1 <= lim:
                        D = cand
                        break
                if a.policy == "kprobe":
                    if now < probe_until:
                        cap_new, D = CAPS[-1], max(0.05, probe_until - now)
                    elif unk > 0.3 and now - last_probe > 1.5 and cap_new < CAPS[-1]:
                        probe_until, last_probe, n_probe = now + 0.35, now, n_probe + 1
                        cap_new, D = CAPS[-1], 0.35
            elif a.policy in ("fixed", "oracle"):
                lim = dsig - (a.margin if a.policy == "fixed" else 0.0) / 100
                ok = [c for c in CAPS if (T + D) / (W + D * speed(b, c)) - 1 <= lim]
                cap_new = min(ok) if ok else CAPS[-1]
            elif a.policy in ("guarded", "oracle_guarded"):
                lim = dsig - (a.eps if a.policy == "guarded" else 0.0) / 100
                ok = [c for c in CAPS if (T + D_MIN) / (W + D_MIN * speed(1.0, c)) - 1 <= lim]
                cap_new = min(ok) if ok else CAPS[-1]
                s_wc = speed(1.0, cap_new)
                D = D_MIN
                for cand in (2.0, 1.5, 1.0, 0.6, 0.4, 0.3, 0.2):
                    if (T + cand) / (W + cand * s_wc) - 1 <= lim:
                        D = cand
                        break
            else:
                b_hi = max([x for t, x in hist_b if t > now - 2.0] + [b])
                lim = dsig - EPS / 100
                ok = [c for c in CAPS if (T + D_MIN) / (W + D_MIN * speed(b_hi, c)) - 1 <= lim]
                cap_new = min(ok) if ok else CAPS[-1]
                # time to violation: longest D such that a fully clock-bound phase at cap_new stays within delta
                s_wc = speed(1.0, cap_new)
                D = D_MIN
                for cand in (2.0, 1.5, 1.0, 0.6, 0.4, 0.3, 0.2):
                    if (T + cand) / (W + cand * s_wc) - 1 <= lim:
                        D = cand
                        break
            if a.policy == "sched":                   # preset schedule, independent of any estimate
                ph = T % sum(d for _, d in sched)
                for c_s, d_s in sched:
                    if ph < d_s:
                        break
                    ph -= d_s
                cap_new, D = (c_s if c_s else CAPS[-1]), 0.2
            if a.policy == "none":                    # NVIDIA default clocks: energy/time reference
                cap_new = cap
            if cap_new != cap:
                G.set_cap(cap_new)
                cap = cap_new
            log.append((T, f, b, s, sig * 100, cap, D, unk))
            last_t = now
            next_t = now + D
        err = child[0].stderr.read()
        if child[0].returncode != 0:
            raise RuntimeError(f"phasebench failed {child[0].returncode}: {err[:200]}")
        energy = G.energy_j() - e0
    finally:
        G.reset_clocks()
        guard.stop()

    # ground truth: true slowdown at every tick, against the reference timeline
    rows = list(csv.DictReader(ln for ln in open(ticks) if not ln.startswith("#")))
    u = np.array([int(r["units_done"]) for r in rows])
    t = np.array([float(r["t_s"]) for r in rows])
    n = min(len(rt), len(t))
    okm = rt[:n] > 0.5
    sig_true = 100 * (t[:n][okm] / rt[:n][okm] - 1)
    over = sig_true > a.delta
    tt = t[:n][okm]
    dtt = np.diff(tt, append=tt[-1])
    time_over = float(np.sum(dtt[over]))
    time_over_tol = float(np.sum(dtt[sig_true > a.delta + 0.5]))
    excess_area = float(np.sum(dtt * np.clip(sig_true - a.delta, 0, None)))
    # estimator accuracy at the readings: estimate minus truth (pp), from 2 s on
    errs = [x[4] - float(np.interp(x[0], tt, sig_true)) for x in log if x[0] >= 2.0 and x[0] <= tt[-1]]
    res = {"scenario": a.scen, "policy": a.policy, "interval": a.interval if a.policy in ("fixed", "oracle", "none") else ("sched" if a.policy == "sched" else "adaptive"),
           "traced": int(kest is not None),
           "kest": a.kest if kest is not None else "", "kbuf": a.kbuf,
           "margin": a.margin if a.policy == "fixed" else ("eps%.2g" % a.eps if a.policy in ("adaptive", "guarded", "kguarded", "kprobe") else 0),
           "time_s": round(float(t[-1]), 3), "ref_time_s": round(float(rt[-1]), 3),
           "final_slowdown_pct": round(float(100 * (t[-1] / rt[-1] - 1)), 3),
           "max_true_slowdown_pct": round(float(sig_true.max()), 3),
           "time_over_budget_s": round(time_over, 3),
           "time_over_5p5_s": round(time_over_tol, 3), "excess_pp_s": round(excess_area, 3), "energy_j": round(energy, 1),
           "readings": len(log), "mean_interval_s": round(float(np.mean([x[6] for x in log])), 3) if log else None,
           "clock_cmds": safe_clock.STATS["sent"], "probes": n_probe, "modes": kest.n_modes if kest is not None else 0,
           "est_bias_pp": round(float(np.mean(errs)), 3) if errs else None,
           "est_mae_pp": round(float(np.mean(np.abs(errs))), 3) if errs else None,
           "est_min_pp": round(float(np.min(errs)), 3) if errs else None,
           "guard": guard.tripped}
    if kest is not None:                       # learned tables, for diagnosis
        json.dump({"learn": {k: {str(l): v for l, v in d.items()} for k, d in kest.learn.items()},
                   "acc": {k: {str(l): v for l, v in d.items()} for k, d in kest.acc.items()},
                   "ref": {k: kest.ref(k) for k in kest.acc}, "clocks_tail": kest.clocks[-50:]},
                  open(os.path.join(out, f"kest_{tag}.json"), "w"), indent=0)
    with open(os.path.join(out, f"log_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["T", "clock", "b", "s", "sigma_est_pct", "cap", "interval", "unknown_share"])
        w.writerows(log)
    with open(os.path.join(out, "results.csv"), "a", newline="") as f:
        w = csv.DictWriter(f, list(res))
        if f.tell() == 0:
            w.writeheader()
        w.writerow(res)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
