# phasebench: a ground-truth benchmark for slowdown-constrained GPU frequency control

Working name: phasebench. Status: v2 kernels and tools done; scenario generator and controller harness next.

## 1. Why a new benchmark

Online frequency/power controllers for GPUs (DRLCap, GPOEO and others) are evaluated on application
suites such as Rodinia, Parboil, SHOC and PolyBench. Those suites have three gaps for this kind of study:

1. **No ground truth during the run.** You only know the final run time, so you cannot tell whether a
   controller broke a slowdown budget *during* the run, by how much, or for how long.
2. **No control over the factors that make control hard.** Phase length relative to the sampling
   interval, how sudden the changes are, how sensitive each phase is to the clock, and how well that
   sensitivity shows in telemetry. Real programs mix all of these in fixed, unknown proportions.
3. **Telemetry is taken on trust.** NVML utilisation is the input to most controllers. On our RTX
   4070 Ti it refreshes only about once a second, as a short snapshot. It also counts any running
   kernel as 100 % busy, however few SMs it uses (NVIDIA forum, see references).

phasebench fills these gaps. It is a program whose work is fixed and known, built from phases whose
clock sensitivity is measured. A scenario generator controls the factors above, and heartbeat ticks
record the true progress every few milliseconds.

## 2. Design principles

| Principle | How |
|---|---|
| Fixed work, not fixed time | A phase is N *units* of work. A lower clock stretches it, as in a real program. |
| Calibrated units | `pb.py calibrate` sizes every kind so one unit is about 1 ms at the default clock on the GPU in use, and stores the result in `calib_<gpu>.json`. The benchmark is portable through calibration. |
| Measured, not assumed, sensitivity | `pb.py characterize` measures each kind's true slowdown at several caps (the ground-truth sensitivity table). |
| Ground truth at ms resolution | Heartbeats (after Application Heartbeats) every 5 units, about 5 ms. The true slowdown at work point w is T_cap(w) / T_default(w) − 1. |
| Live progress channel | An optional shared-memory record (seqlock, 64 B) lets a controller, or an *oracle* controller, read progress online. It gives an upper bound and lets estimator error be measured live. |
| Deterministic and reproducible | Plain-text phase files, generator seeds, a checksum against dead-code elimination, and per-run headers (epoch, version, tick size). |
| Safe to run | GPU selected by UUID; harness uses `safe_clock` (rate-limited, clipped clock commands) and `thermal_guard` (CPU/GPU temperature and load watchdog). |

## 3. Kernel kinds (v2)

| Kind | What it does | Why it is there |
|---|---|---|
| `fma` | FMA chains in registers, full occupancy | Fully clock-bound reference |
| `ai k` | Load float4 from DRAM, 4k FMA, store (mixbench-style intensity knob) | Continuous sensitivity from memory-bound to compute-bound |
| `l2` | Stream a buffer in half of L2 | Clock-bound "memory" traffic (L2 runs on the core clock) |
| `lowocc` | FMA on 2 thread blocks only (2 of 60 SMs) | NVML util 99 % with the GPU mostly idle; low power but fully clock-bound |
| `launch` | Many tiny kernels | Launch- and host-overhead bound |
| `pcie` | Pinned host↔device copies | Clock-insensitive, but NVML util reads 99 % |
| `host` | CPU busy loop, GPU idle | Host phases inside a GPU program |
| `idle` | Sleep | Gaps |

## 4. First characterisation (RTX 4070 Ti, 2026-12-10, one run per cap)

Measured slowdown against the default clock, the NVML signature at default (driver 200 ms samples),
and what our speed model (b = util·(1 − 0.9·mem)) predicts:

| Kind | util / mem util / power | True 2400 / 2100 / 1800 MHz | Model 2400 / 2100 / 1800 |
|---|---|---|---|
| fma | 99 / 0 / 150 W | 13.2 / 29.3 / 50.8 % | 13.2 / 29.2 / 50.6 % |
| lowocc | 99 / 0 / **63 W** | 13.7 / 29.9 / 51.6 % | 13.2 / 29.2 / 50.6 % |
| ai0–ai256 | 99 / 100 / 115–198 W | ≈ 0 (ai256 rises at 1800) | 1.3 / 2.9 / 5.1 % |
| ai320 | 99 / 100 / 224 W | 5.1 / 19.8 / 39.7 % | 1.3 / 2.9 / 5.1 % |
| ai384–ai2048 | 99 / **100→19** / 199–232 W | ≈ 12.8 / 28.8 / 50.2 % | 1.3–10.9 / 2.9–24.2 / 5.1–42.0 % |
| l2 | 99 / 33 / 155 W | 14.4 / 25.8 / 40.2 % | 9.3 / 20.6 / 35.7 % |
| launch | 67 / 0 / 54 W | 9.3 / −2.0 / 0.8 % (noisy) | 8.9 / 19.8 / 34.2 % |
| pcie | **99** / 3 / 50 W | 0.0 / 0.0 / 0.0 % | 12.8 / 28.4 / 49.2 % |
| host | 0 / 0 / 47 W | 0 / 0 / 0 % | 0 / 0 / 0 % |

**Findings**

1. **High NVML memory utilisation does not mean memory-bound.** ai384 reads mem util 100 % yet is fully
   clock-bound, and the model predicts 1.3 % for a true 12.7 %. This is the dangerous direction: it
   breaks the budget. It matches the bias seen on CloverLeaf and LULESH (estimate low by about 1.7 pp).
2. **Sensitivity near the ridge depends on the cap.** ai320 is memory-bound at the default clock and
   increasingly compute-bound at lower caps. A reading taken at one clock does not predict another.
3. **Over-estimates waste energy.** PCIe copies show util 99 % but do not slow at all, so the model
   predicts up to 49 %. Any controller using NVML util would refuse caps it could safely use.
4. **Power does not reveal sensitivity.** lowocc draws 63 W, which looks like light work, but slows
   as much as fma. A power-based estimator would allow a deep cap here.
5. **Telemetry refresh.** NVML util snapshots refresh about every 1 s. Driver samples arrive every
   200 ms. Power refreshes every 500 ms.

## 5. Next steps

1. **Scenario generator** (`pb.py gen`), along these axes:
   - Phase dwell time relative to the sampling interval (20 ms … 10 s; fixed, exponential, heavy-tailed).
   - Sensitivity contrast between phases.
   - Change shape: abrupt, ramp, or flicker.
   - Program length: 10 s … 5 min.
   - Adversarial cases: aliasing with the 1 s NVML snapshot; a late compute burst after a long
     memory-bound phase ("late trap"); balanced kernels that NVML reports as memory-bound.
   - A named suite with seeds.
2. **Truth tool** (`pb.py truth`): the work-aligned true slowdown curve from a run and its reference
   run(s); metrics are time over budget, maximum overshoot, energy, budget utilisation and
   phase-change detection delay.
3. **Repeatability:** 5 reference runs per scenario to measure the noise floor. Re-check `launch`
   and `ai256`, which were noisy.
4. **Controller harness:** DRLCap + shield with interval × margin sweeps, the rate-aware adaptive
   shield, and an oracle that uses the progress channel.
5. **Better estimator:** use the driver's 200 ms samples, and possibly DCGM SM-active, to fix
   findings 1–4.

## References (to check before citing)

- K. Konstantinidis, Y. Cotronis: mixbench, a quantitative roofline model using micro-benchmarks, JPDC 2017.
- Application Heartbeats (MIT CSAIL, Hoffmann et al.): progress reporting API for adaptive systems.
- NVML API reference, nvmlUtilization_t: utilisation is the share of the sample period (1/6 s to 1 s, product dependent) with one or more kernels running.
- NVIDIA developer forum threads on NVML utilisation semantics (binary "any kernel running").

## 6. Results so far (2026-12-10, RTX 4070 Ti, budget δ = 5 %)

### 6.1 Measurement study (`record.py`, `truth.py`; out/record_20261210_090620)
- 17 scenarios at caps 2400 and 2100, with 3 reference runs at default (reference noise ≤ 0.03 %).
- We replayed what a controller would estimate at reading intervals of 0.1–2 s and measured the margin needed so the true slowdown never exceeds the estimate.
- NVML 1 s snapshot: on compute/memory alternation, 4–9 pp of margin is needed even at 0.3 s.
- The driver's 200 ms samples bring this to ≤ 0.4 pp.
- Speed-model bias dominates on balanced kernels (`ai384`, `l2`, `ramp`, `markov`): 6–19 pp of underestimation from either source, at any interval.
- With the true per-phase sensitivity, ≤ 1 pp (0.3 s) is enough.

### 6.2 Live shields (`control.py`; out/sweep_20261210_101312, out/guarded_20261210_113130)
- In the 108-run sweep over fixed interval × margin, most overshoots happened in the first second, for every method including the oracle.
- In that sweep, faster monitoring gave a WORSE worst case (21 % at 0.2 s vs 15 % at 2 s), because caps are lowered before any work has been banked.
- Guarded rule:
  - A cap is allowed only if a fully clock-bound next interval (b = 1) over the 0.2 s actuation delay keeps the running slowdown within δ − ε.
  - The next reading is timed by the same worst case, at 0.2–2 s.
  - On the true slowdown, it cut the over-budget excess about 6× (18.4 → 3.2 pp·s), with 40 % fewer readings.

### 6.3 Kernel-timing estimator (`kest.py`, `cupti/libkernel_stream2.so`; out/kernel_20261210_*)

| Method (guarded rule) | Worst true slowdown | Excess (pp·s, 6 scenarios) | Energy saved | Estimate MAE |
|---|---|---|---|---|
| NVML speed model | 14.6 % | 363.6 | 16.5 % | 2.37 pp |
| Kernel timing (kguarded) | 8.1 % | 7.5 | 12.7 % | 1.08 pp |
| Kernel timing + probing | 7.6 % | 15.3 | 13.3 % | 1.03 pp |
| Oracle (true slowdown) | 7.5 % | 4.5 | 16.3 % | 0.02 pp |

- Tracer overhead: 0.12 % mean final slowdown, 1.8 % worst (markov_300ms), with no capping.
- **Estimator fixes** that the ground truth exposed:
  1. A forced CUPTI flush every 100 ms. Without it, records arrived only when 8 MB buffers filled.
  2. Bins are tagged with the commanded clock limit. NVML's clock reading lags by up to ~1 s.
  3. Kernels are keyed by name + launch shape.
  4. Kernel "modes": one kernel whose per-call time changes > 6 % at a fixed clock is treated as a different workload (`ai0` and `ai384` share a kernel).
- **Remaining gaps:**
  - About 3 pp of energy is left unused relative to the oracle. This comes from the conservative default for unknown kernels and modes; on markov_1000ms the estimate is too high by 3.6 pp on average.
  - Transient overshoot to about 7–8 % on phases shorter than the actuation delay. The oracle shows the same overshoot.

## 7. Corrections (2026-12-11): read before using section 6
- **Energy values in section 6 are invalid.** The controller polled NVML's energy counter every 20 ms, and each read loses ~11 ms worth of energy (−46 % at 20 ms, −18 % at 50 ms, −3 % at 300 ms; `energy_poll_test.py`). Slowdowns are time-based and stand.
- **The 6.3 table is superseded** by `out/LATEST_KERNEL2` (final estimator, counter read only before and after each run; 6 scenarios, 1 run each):

| Estimate (guarded rule) | Peak | Overshoot | Energy saved | MAE |
|---|---|---|---|---|
| NVML | 13.9 % | 352.4 pp·s | 17.6 % | 2.28 pp |
| Kernel timing | 6.6 % | 1.1 | 14.3 % | 0.43 |
| Kernel timing + probing | 5.9 % | 0.4 | 13.9 % | 0.54 |
| Oracle (no 0.5 pp allowance) | 6.0 % | 2.3 | 18.7 % | 0.03 |

- NVML's clock reading lags the real speed by ~0.11 s, not ~1 s. A cap takes effect ~35 ms after the request.
- 0.2 s between clock commands is our own safety setting, not a hardware limit. Remaining peaks fall in the first few seconds of a run.
- Forced flushing (6.3, fix 1) was replaced by 32 KB buffers with the default flush: forced flushes lose kernels that are still running.
- Reference runs agree within 0.1 % (not 0.03 %).
