"""Guarded slowdown-budget controllers on the real test programs (DRLCap's test set).

  python synth/real_control.py [--workloads a b] [--repeats 3] [--out DIR]   (resumes)

Policies, rotated per program and repeat:
  none      NVIDIA default clocks, same controller loop (reference time and energy)
  guarded   guarded rule on the NVML estimate (driver 200 ms samples, speed model)
  kguarded  guarded rule on the CUPTI kernel-timing estimate (kest.py); the
            tracer runs only for this policy, so its overhead counts against it
The rule is control.py's: cap c allowed only if a fully clock-bound next 0.2 s
at c keeps the running slowdown within delta - eps; next reading after the
longest D in [0.2, 2] s for which that worst case still holds; the lowest
allowed cap is taken (no learning agent). No ground truth inside the run here:
true slowdown = run time / mean 'none' run time - 1, per program.
Safety: GPU 1 (workloads.gpu_env), safe_clock (0.2 s minimum between clock
commands, approved for these controller runs), thermal_guard (preflight before
every run; on a trip: stop the program, reset clocks, end the session).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "..", "drlcap_faithful"))

import gpu_control as G  # noqa: E402
import safe_clock  # noqa: E402
import thermal_guard  # noqa: E402
import workloads as W  # noqa: E402
from control import CAPS, D_MIN, EPS, IDLE_W, Drv, fast_read, speed  # noqa: E402
import pynvml  # noqa: E402

POL = ["none", "guarded", "kguarded"]
LIB = os.path.join(BS, "cupti", os.environ.get("KSTREAM_LIB", "libkernel_stream2.so"))   # KSTREAM_LIB: 16 Dec
ORDER = ["minife", "minibude", "comd", "vgg16", "tealeaf", "gromacs", "googlenet", "lulesh", "cloverleaf", "qe"]


class Runner(threading.Thread):
    """Runs all repetitions of a workload (as workloads.run_blocking) in a thread."""

    def __init__(self, name, extra_env):
        super().__init__(daemon=True)
        self.name_, self.env = name, extra_env
        self.proc, self.err, self.stop = None, None, False

    def run(self):
        w = W.WORKLOADS[self.name_]
        try:
            W.prepare(self.name_)
            for _ in range(w["repeat"]):
                if self.stop:
                    return
                cmd = list(w["cmd"])
                if self.name_ == "gromacs" and os.environ.get("GMX_NOTUNEPME"):   # 16 Dec test: no PME tuning
                    cmd.append("-notunepme")
                self.proc = subprocess.Popen(cmd, cwd=w["cwd"], env={**W.gpu_env(), **w["env"], **self.env},
                                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                _, err = self.proc.communicate()
                if self.proc.returncode not in w.get("ok_exit", (0,)):
                    self.err = f"exit {self.proc.returncode}: {err[-300:]}"
                    return
        except Exception as e:      # noqa: BLE001
            self.err = repr(e)

    def kill(self):
        self.stop = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def run_one(name, policy, out, tag, guard, delta=5.0, eps=EPS):
    kest = None
    extra = {}
    if policy in ("kguarded", "none_traced"):
        import kest_v3 as KE
        kdir = os.path.join(out, f"ktrace_{tag}")
        os.makedirs(kdir, exist_ok=True)
        extra = {"CUDA_INJECTION64_PATH": LIB, "KTRACE_DIR": kdir, "KSTREAM_FLUSH_MS": "100"}
        if os.environ.get("KSTREAM_BUF_KB"):                # tracer buffer size test (15 Dec)
            extra["KSTREAM_BUF_KB"] = os.environ["KSTREAM_BUF_KB"]
        if os.environ.get("KSTREAM_DUTY"):                  # duty-cycled tracing (16 Dec)
            extra["KSTREAM_DUTY"] = os.environ["KSTREAM_DUTY"]
        KCls = KE.KEst
        if os.environ.get("KEST_VARIANT") in ("v3a", "v3b", "v3c", "v3e", "v3f", "v3g"):     # estimator variant (15 Dec)
            import kest_variants as KV
            KCls = {"v3a": KV.KEst3a, "v3b": KV.KEst3b, "v3c": KV.KEst3c, "v3e": KV.KEst3e, "v3f": KV.KEst3f, "v3g": KV.KEst3g}[os.environ["KEST_VARIANT"]]
        kest = KCls(kdir, record=os.path.join(out, f"kin_{tag}.jsonl"))
    G.reset_clocks()
    drv = Drv(G._handle)
    runner = Runner(name, extra)
    guard.on_trip = lambda why: (print("GUARD TRIP:", why, flush=True), runner.kill(), G.reset_clocks())
    log = []
    e0 = G.energy_j()
    t_start = time.time()
    runner.start()
    W_, last_t, cap, D = 0.0, t_start, CAPS[-1], D_MIN
    next_t = t_start + D
    lim_prev, t_check = safe_clock._current, t_start
    try:
        while runner.is_alive():
            r0 = fast_read()
            now = time.time()
            if kest is not None:
                kest.clock(now, r0["clock"])
                if safe_clock._current != lim_prev:
                    kest.limit(t_check, now, safe_clock._current)
                    lim_prev = safe_clock._current
                t_check = now
            if now < next_t:
                time.sleep(min(0.02, next_t - now))
                continue
            drv.drain()
            f = r0["clock"]
            b = drv.b_since(last_t)
            W_ += (now - last_t) * speed(b, f)
            T = now - t_start
            sig = T / W_ - 1 if W_ > 0 else 0.0
            unk = 0.0
            if kest is not None:
                idle_t = [t for t, u, _ in drv.buf if u == 0]
                # 16 Dec: the driver can read 0 % while 1 s kernels run, so an idle mark counts only
                # if board power also says idle (see control.IDLE_W)
                if idle_t and pynvml.nvmlDeviceGetPowerUsage(G._handle) / 1000 < IDLE_W:
                    kest.idle(max(idle_t))
                kest.update(now)
                sig, W_k, unk = kest.sigma(T, now, f)
                Wu = W_k
            else:
                Wu = W_
            if policy in ("none", "none_traced"):
                D = 0.3
            else:
                lim = delta / 100 - eps / 100
                ok = [c for c in CAPS if (T + D_MIN) / (Wu + D_MIN * speed(1.0, c)) - 1 <= lim]
                cap_new = min(ok) if ok else CAPS[-1]
                D = D_MIN
                for cand in (2.0, 1.5, 1.0, 0.6, 0.4, 0.3, 0.2):
                    if (T + cand) / (Wu + cand * speed(1.0, cap_new)) - 1 <= lim:
                        D = cand
                        break
                if cap_new != cap:
                    G.set_cap(cap_new)
                    cap = cap_new
            log.append((round(T, 3), f, round(b, 4), round(sig * 100, 3), cap, D, round(unk, 3)))
            last_t = now
            next_t = now + D
        runner.join()
        t_run = time.time() - t_start
        energy = G.energy_j() - e0
    finally:
        runner.kill()
        G.reset_clocks()
    with open(os.path.join(out, f"log_{tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T", "clock", "b", "sigma_est_pct", "cap", "interval", "unknown_share"])
        w.writerows(log)
    if kest is not None:
        json.dump({"ref": {k: kest.ref(k) for k in kest.acc}, "modes": kest.n_modes,
                   "learn": {k: {str(l): v for l, v in d.items()} for k, d in kest.learn.items()}},
                  open(os.path.join(out, f"kest_{tag}.json"), "w"))
    caps = [x[4] for x in log]
    return {"time_s": round(t_run, 3), "energy_j": round(energy, 1), "error": runner.err,
            "est_final_pct": log[-1][3] if log else "", "readings": len(log),
            "mean_cap": round(sum(caps) / len(caps), 1) if caps else "",
            "modes": kest.n_modes if kest is not None else "", "clock_cmds": safe_clock.STATS["sent"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", nargs="+", default=ORDER)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--policies", nargs="+", default=POL,
                    help="none, guarded, kguarded, none_traced (tracer on, no capping)")
    ap.add_argument("--out", default=os.path.join(HERE, "out", time.strftime("real_%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)        # workloads run in their own directories (KTRACE_DIR must be absolute)
    os.makedirs(a.out, exist_ok=True)
    G.init()
    safe_clock.MIN_INTERVAL = 0.2
    safe_clock.install(G, os.path.join(a.out, "clock_cmds.csv"))
    guard = thermal_guard.Guard(os.path.join(a.out, "guard.csv"), on_trip=None, nvml_handle=G._handle)
    res_path = os.path.join(a.out, "runs.csv")
    done = set()
    if os.path.exists(res_path):
        done = {(r["workload"], r["policy"], r["repeat"]) for r in csv.DictReader(open(res_path))}
    fields = ["time", "workload", "policy", "repeat", "time_s", "energy_j", "error", "est_final_pct",
              "readings", "mean_cap", "modes", "clock_cmds", "cpu_c", "gpu_c"]
    guard.start()
    try:
        for name in a.workloads:
            for rep in range(a.repeats):
                k = (rep + a.workloads.index(name)) % len(a.policies)
                for pol in a.policies[k:] + a.policies[:k]:
                    if (name, pol, str(rep)) in done:
                        continue
                    if guard.tripped:
                        raise SystemExit("guard tripped: " + guard.tripped)
                    guard.preflight(timeout=1800)
                    tag = f"{name}_{pol}_r{rep}"
                    res = run_one(name, pol, a.out, tag, guard)
                    if name == "gromacs":                      # keep md.log (PME tuning choice), 16 Dec
                        import shutil
                        try:
                            shutil.copy(os.path.join(W.WORKLOADS[name]["cwd"], "md.log"), os.path.join(a.out, f"md_{tag}.log"))
                        except OSError:
                            pass
                    s = guard.sample()
                    row = {"time": time.strftime("%H:%M:%S"), "workload": name, "policy": pol, "repeat": rep,
                           **res, "cpu_c": s.get("cpu"), "gpu_c": s.get("gpu")}
                    new = not os.path.exists(res_path)
                    with open(res_path, "a", newline="") as fh:
                        w = csv.DictWriter(fh, fields)
                        if new:
                            w.writeheader()
                        w.writerow(row)
                    print(json.dumps(row), flush=True)
                    if res["error"]:
                        print("ERROR in run:", res["error"], flush=True)
                    time.sleep(2.0)
    finally:
        G.reset_clocks()
        guard.stop()
        print("clocks:", safe_clock.summary(), "| guard peaks:", guard.peak, flush=True)


if __name__ == "__main__":
    main()
