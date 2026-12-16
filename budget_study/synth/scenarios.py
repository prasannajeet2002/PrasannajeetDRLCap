"""phasebench scenario generator.

  python synth/scenarios.py [--out synth/scenarios] [--scale 1.0]

Writes one phase file per named scenario plus manifest.json. Durations are
given in milliseconds at the default clock and converted to units with the
calibration file (calib_<gpu>.json), so a scenario means the same thing on
any calibrated GPU. Every random scenario has a fixed seed.

Scenario families (axes of the benchmark)
  steady_*    one kind for the whole run (sensitivity end points)
  alt_*       compute <-> memory, fixed dwell 50 ms ... 5 s (dwell vs sampling)
  markov_*    random kinds, log-normal dwell times (realistic mixing)
  late_trap   long memory-bound start, compute burst near the end
  ramp        intensity rising from memory-bound to compute-bound
  alias_1s    500 ms / 500 ms switching, in step with the 1 s NVML snapshot
  hidden_*    kinds whose NVML signature misleads (balanced, PCIe, low occupancy)
  churn_*     v3: one kernel whose work per call keeps changing (mode churn)
  *_L250 ...  v3: long kernels (250 ms, 1 s per launch); longmix_s4 mixes long and short
  *_overlap   v3: two kernels overlapping in time on two streams
"""
import argparse
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))


def load_calib():
    paths = sorted(glob.glob(os.path.join(HERE, "calib_*.json")))
    if not paths:
        raise SystemExit("run `pb.py calibrate` first")
    return json.load(open(paths[-1]))


class Builder:
    def __init__(self, cal):
        self.k = cal["kinds"]
        self.lines, self.ms = [], 0.0

    def add(self, name, ms):
        if name == "idle":
            self.lines.append(f"idle {ms:.0f}")
        else:
            v = self.k[name]
            units = max(1, round(ms / v["ms_per_unit"]))
            self.lines.append(f"{v['kind']} {units} {v['p1']} {v['p2']}  # {name}")
        self.ms += ms
        return self

    def text(self, title):
        return f"# {title}\n# nominal {self.ms / 1000:.1f} s at the default clock\n" + "\n".join(self.lines) + "\n"


def alt(b, a, c, dwell, total):
    n = int(total // (2 * dwell))
    for _ in range(n):
        b.add(a, dwell).add(c, dwell)


def scenarios(cal, scale=1.0):
    S = {}
    T = 40000 * scale

    def new():
        return Builder(cal)

    for k in ("fma", "ai0", "ai384", "l2"):
        S[f"steady_{k}"] = (new().add(k, T), f"steady {k}")
    for d in (50, 200, 1000, 5000):
        b = new()
        alt(b, "fma", "ai0", d, T)
        S[f"alt_{d}ms"] = (b, f"fma <-> ai0, dwell {d} ms")
    b = new()
    alt(b, "fma", "ai0", 500, T)
    S["alias_1s"] = (b, "fma <-> ai0 every 500 ms: period equals the 1 s NVML snapshot")
    S["late_trap"] = (new().add("ai0", 0.8 * T).add("fma", 0.2 * T), "memory-bound 80 %, then compute burst")
    b = new()
    ks = ["ai0", "ai128", "ai256", "ai320", "ai384", "ai512", "ai1024", "ai2048"]
    for k in ks:
        b.add(k, T / len(ks))
    S["ramp"] = (b, "intensity ramp from memory-bound to compute-bound")
    for k in ("ai384", "pcie_h2d", "lowocc"):
        b = new()
        alt(b, k, "ai0", 1000, T)
        S[f"hidden_{k}"] = (b, f"{k} <-> ai0, dwell 1 s (NVML signature misleads)")
    for seed, mean in ((1, 300), (2, 1000), (3, 3000)):
        rng = random.Random(seed)
        pool = ["fma", "ai0", "ai320", "ai384", "ai1024", "l2", "lowocc", "pcie_h2d", "host", "idle"]
        b = new()
        while b.ms < T:
            b.add(rng.choice(pool), min(20000, max(20, rng.lognormvariate(0, 1) * mean)))
        S[f"markov_{mean}ms_s{seed}"] = (b, f"random kinds, log-normal dwell, median {mean} ms, seed {seed}")
    # ---- v3 families (2026-12-13) ----
    # churn: ONE kernel (ai) whose cost per call changes all the time, as in Quantum ESPRESSO;
    # the kernel name and launch size never change, only the work per call.
    for seed, dwell in ((5, 10), (6, 100)):
        rng = random.Random(seed)
        b = new()
        while b.ms < T:
            b.add(rng.choice(["ai0", "ai128", "ai384", "ai1024"]), dwell)
        S[f"churn_{dwell}ms_s{seed}"] = (b, f"same kernel, intensity changes every {dwell} ms, seed {seed}")
    k = cal["kinds"]
    if "ai384_L250" in k:      # long kernels: one launch lasts 250 ms or 1 s
        S["steady_ai384_L250"] = (new().add("ai384_L250", T), "steady ai384, 250 ms kernels")
        b = new()
        alt(b, "fma_L250", "ai0_L250", 1000, T)
        S["alt_long_250"] = (b, "fma <-> ai0 with 250 ms kernels, dwell 1 s")
        b = new()
        alt(b, "ai384_L1000", "ai0_L1000", 2000, T)
        S["hidden_ai384_L1000"] = (b, "ai384 <-> ai0 with 1 s kernels, dwell 2 s")
        rng = random.Random(4)
        pool = ["fma", "ai0", "ai384", "fma_L250", "ai0_L250", "ai384_L250", "ai384_L1000", "l2", "idle"]
        b = new()
        while b.ms < T:
            b.add(rng.choice(pool), min(20000, max(250, rng.lognormvariate(0, 1) * 1000)))
        S["longmix_s4"] = (b, "random short and long kernels, log-normal dwell, median 1 s, seed 4")
    if "overlap" in k:         # two kernels running at the same time on two streams
        S["steady_overlap"] = (new().add("overlap", T), "steady overlap (fma and ai0 on two streams)")
        b = new()
        alt(b, "overlap", "ai0", 1000, T)
        S["hidden_overlap"] = (b, "overlap <-> ai0, dwell 1 s")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "scenarios"))
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    cal = load_calib()
    os.makedirs(a.out, exist_ok=True)
    man = {"gpu": cal["gpu"], "calibration": cal["created"], "scale": a.scale, "scenarios": {}}
    for name, (b, title) in scenarios(cal, a.scale).items():
        open(os.path.join(a.out, name + ".phases"), "w").write(b.text(title))
        man["scenarios"][name] = {"title": title, "nominal_s": round(b.ms / 1000, 2), "lines": len(b.lines)}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    for n, v in man["scenarios"].items():
        print(f"{n:22s} {v['nominal_s']:6.1f} s {v['lines']:6d} lines  {v['title']}")


if __name__ == "__main__":
    main()
