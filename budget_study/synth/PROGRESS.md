# Progress log, 13 Dec 2026 – 8 Jan 2027 (plan: see the sources-and-plan doc)

## Week 1 (to Fri 18 Dec)

### Repeats of the final phasebench comparison (13 Dec)
- 3 repeats: out/kernel2_20261210_234336, out/kernel2r2_20261213_205659, out/kernel2r3_20261213_212217.
- Each repeat covers 6 programs; results come from `python synth/analyze_repeats.py`.
- Summary file: repeats_summary.csv in the first folder.

| Estimate | Peak %, mean (range) | Overshoot pp·s | Time > 5.5 % (s) | Energy saved % | MAE pp |
|---|---|---|---|---|---|
| NVML | 14.49 (13.25–16.32) | 364.6 (352.4–378.7) | 65.2 | 17.37 (17.06–17.58) | 2.36 |
| Kernel timing | 6.50 (6.34–6.58) | 1.09 (0.67–1.48) | 0.97 | 14.01 (13.86–14.32) | 0.47 |
| Kernel timing + probing | 6.80 (5.92–8.02) | 1.93 (0.37–4.75) | 1.24 | 13.99 (13.94–14.06) | 0.57 |
| Oracle | 7.04 (5.96–7.72) | 3.29 (2.34–3.80) | 1.56 | 18.66 (18.42–18.86) | 0.02 |

Observations:
- Kernel timing is stable across repeats.
- Probing does not help.
- Even the oracle peaks at up to 7.7 %. The remaining peaks therefore come from the rule and actuation (early in a run), not from the estimate. To study in week 4.

### Benchmark v3 (13 Dec)
- phasebench.cu adds kind `aiw` (ai with wrap-around: one long kernel per unit) and kind `overlap` (fma and ai0 on two streams at the same time).
- Binary phasebench_v3, now installed as phasebench; the old one is kept as phasebench_v2.
- Check: v2 and v3 time fma, ai384 and ai0 within 1 %.
- scenarios.py adds churn_10ms_s5, churn_100ms_s6, steady_ai384_L250, alt_long_250, hidden_ai384_L1000, longmix_s4, steady_overlap and hidden_overlap.
- The 18 old programs are byte-identical.
- pb.py calibrate_v3 adds the long and overlap kinds to calib_4070ti.json.

### Estimator v3 (13 Dec)
- kest_v3.py = kest.py plus an input recorder (kin_<tag>.jsonl) and replay().
- Replay reproduces live estimates exactly; tested.
- control.py and real_control.py now use kest_v3 and record inputs (patch_control_v3.py; backups *.bak_20261213v3).
- control.py has a new policy `sched`: a preset cap cycle with the tracer on, for collecting estimator test data.

### Characterisation of all kinds (13 Dec, out/char_20261213_215747/sensitivity.csv)
- Long kernels behave like their 1 ms versions. At 2100 MHz: ai384 1 ms 28.3 %, 250 ms 28.6 %, 1 s 28.2 %; ai0 0.2 / 0.8 / 0.8 %.
- The NVML model still says 3.1–4.3 % for ai384 at any kernel length.
- overlap (fma and ai0 at once): true 16.7 % at 2100 MHz; the model says 16.6 %.
- pb.py characterize now ticks every unit (PHASEBENCH_TICK=1) so that 1 s kinds have ticks. Test programs keep 5.
- launch is still noisy (−7 % to −1 %): not fixed. ai256 reads −2.8 % at 2100 MHz: probably noise; to recheck.

### Queued (13 Dec, 22:05)
- queue_week1b.sh step 4: tracer overhead on the 10 real programs (none vs none_traced, 3 repeats), out/realoverhead_*.
- queue_week2.sh, after that:
  1. reference runs for the 8 new programs (into record_20261210_090620);
  2. sched runs on all 26 programs (out/sched_*, kin_*.jsonl for replay);
  3. live comparison on the 8 new programs, 3 repeats (out/v3live_r*).

### CUPTI tracer overhead on the 10 real programs (13–14 Dec, out/realoverhead_20261213_220422)
3 runs per policy, no capping; run time traced/untraced − 1.

| Program | Overhead % | Untraced spread % | Estimate at default % | Modes |
|---|---|---|---|---|
| miniFE | −0.45 | 1.47 | 0.14 | 14–20 |
| miniBUDE | 0.14 | 0.52 | 0.03 | 0 |
| CoMD | −0.09 | 0.29 | −0.02 | 95–139 |
| VGG16 | 1.48 | 1.46 | −0.10 | 234–251 |
| TeaLeaf | 0.00 | 0.03 | 0.00 | 28–33 |
| GROMACS | 0.71 | 0.15 | 0.00 | 461–516 |
| GoogLeNet | 0.84 | 0.40 | 0.02 | 5627–6095 |
| LULESH | −0.01 | 0.17 | 0.00 | 68–79 |
| CloverLeaf | 0.16 | 0.09 | 0.00 | 5159–5840 |
| Quantum ESPRESSO | 2.51 | 0.13 | 0.00 | 1279–1470 |

- Overhead is at or below the noise, except on QE (2.5 %) and slightly on GROMACS and GoogLeNet.
- No false slowdown at default clocks (|estimate| ≤ 0.14 %).
- Mode splitting happens even at the default clock: thousands of modes on GoogLeNet, CloverLeaf and QE, each starting without a reference. This is the main target for week 3.

### First offline replay of the CUPTI test data (14 Dec, out/sched_20261214_010700, 25 programs)
- Tool: eval_replay.py, which replays recorded inputs through estimator variants against the ticks truth.
- All 25 programs in scenarios/ (17 old + 8 new) were covered.
- v2 (the live estimator): MAE 2.72 pp; worst under-estimate −19.2 pp.
  - Good on the old 18 programs: MAE ≤ 1.1 pp.
  - Bad on the new ones:
    - long kernels: MAE 8.5–12 pp;
    - overlap: over-estimate +3.4 / +6.8 pp (two streams counted twice, as predicted);
    - churn: +6.6 pp, and unknown share 0.4 because of new modes.

Two problems found with long kernels:
1. **Tracer delivers nothing for back-to-back long kernels.** CUPTI hands over only full 32 KB buffers (about 200 records). At one kernel per second that takes minutes, so the whole run is "tail".
   - v2 charges the tail at the CURRENT clock, so the estimate jumps with the cap: about 0 % at default (truth 8 %), 29 % at 2100 (truth 14 %).
   - Fix v3a (kest_variants.py): integrate the tail over the clock-limit history. Offline result: steady_ai384_L250 MAE 8.5 → 0.7 pp; all programs 2.72 → 1.88 pp.
   - Tracer-side fix (smaller buffers, KSTREAM_BUF_KB) is to test in week 3, together with its overhead. The same issue affects miniBUDE (1.5 s kernels).
2. **Ground truth for long-kernel programs was too coarse.** phasebench logged one tick per 5 units, which is 5 s for 1 s kernels.
   - Fix: patch_tick.py makes record.py and control.py use PHASEBENCH_TICK=1 when a program has _L250 or _L1000 lines.
   - The old tick-5 references were moved to record_20261210_090620/tick5_old/ (nothing deleted).
   - queue_week2b.sh re-records the 4 long programs and reruns their sched runs.
   - The live v3live runs of these 4 programs (tick 5) must be rerun.

### Long programs re-recorded with per-unit ticks; tracer buffer size test (14 Dec, 03:00–03:40)
- Re-recorded references: out/record_20261210_090620; the old tick-5 files are in tick5_old/.
- sched runs: out/sched_long_20261214_032212 (32 KB buffer), out/sched_buf4_20261214_032655, out/sched_buf1_20261214_033212.
- One run per program and buffer size, so these numbers are indicative only.

MAE in pp for v2 / v3a by buffer size (KSTREAM_BUF_KB):

| Program | 32 KB | 4 KB | 1 KB |
|---|---|---|---|
| steady_ai384_L250 | 9.63 / 1.89 | 1.11 / **0.25** | 8.35 / 0.59 |
| alt_long_250 | 12.25 / 6.11 | 1.98 / **1.82** | 9.85 / 6.18 |
| hidden_ai384_L1000 | 11.73 / 6.05 | 7.03 / **4.66** | 10.41 / 6.33 |
| longmix_s4 | 12.34 / 11.24 | 15.19 / 15.56 | 16.27 / 15.11 |
| steady_ai384 (short kernels) | – | 0.06 / 0.04 | 0.04 / 0.04 |

- With a 4 KB buffer, records arrive during the run for 250 ms kernels. That plus v3a gives the best results.
- 1 KB is worse than 4 KB. Not understood yet (hypothesis: CUPTI handles very small buffers differently); to check.
- Run times are identical for all three buffer sizes, so no overhead is visible on phasebench. Overhead on real programs is still to measure, especially QE and GoogLeNet with their many small kernels.
- longmix_s4 over-estimates by 9–15 pp at every buffer size. To investigate in week 3. It is safe but costs energy.
- The −28 pp minimum on hidden_ai384_L1000 is at the start of the run. There the "truth" reads 28 % at default clocks because the first 1 s kernel of the run starts about 0.28 s later than in the reference runs (startup). It is a measurement artefact; week 3 will start the truth after the first kernel.

Next:
- Week 3: KSTREAM_BUF_KB=4 overhead on the real programs (QE, GoogLeNet, CloverLeaf, miniBUDE), then make 4 KB the default if the overhead is acceptable.
- Rerun the live comparison on the 4 long programs with per-unit ticks.

### 15 Dec
- report/main.tex: the DRLCap bibitem now lists all 7 authors and the doi (user said ok; backup main.tex.bak_20261215). No LaTeX on the server, so the report was not rebuilt.
- Running: tracer overhead with 4 KB buffers on the 10 real programs (KSTREAM_BUF_KB=4; none and none_traced, 2 repeats), in out/realbuf4_20261215_071358, about 1.7 h.
  - real_control.py now passes KSTREAM_BUF_KB through to the workload (backup .bak_20261215).
- Diagnosis of the noisy `launch` kind (out/char_20261213_215747):
  - Within a run it is stable: per-quarter means agree to 0.2 % and the per-unit coefficient of variation is ~1 %.
  - Between runs it moves by up to 7 %: 1.043 / 1.036 / 0.966 / 1.025 ms per unit at default / 2400 / 2100 / 1800.
  - The order of the caps does not explain this.
  - The kind is bound by CPU launch rate (468 launches per ms ≈ 2.1 µs each), and the CPU governor is schedutil on a shared 128-core server. Hypothesis: CPU frequency and core placement of the launching thread change from run to run.
  - Its true GPU-clock sensitivity is probably ~0; the measured "−7 %" is CPU drift, not GPU.
  - Planned test (~5 min GPU, after the overhead runs): interleave default and 2100 runs of the launch kind, 3 each, with and without `taskset` pinning to one core. If pinning removes the drift, use it for every launch-containing program.

### 4 KB tracer buffers on the real programs (15 Dec, out/realbuf4_20261215_071358)
2 repeats per policy. The 32 KB column is from out/realoverhead_* (13–14 Dec, 3 repeats).

| Program | Overhead with 4 KB % | Overhead with 32 KB % | Untraced spread % |
|---|---|---|---|
| miniFE | 0.25 | −0.45 | 0.07 |
| miniBUDE | −0.11 | 0.14 | 0.00 |
| CoMD | 0.32 | −0.09 | 0.29 |
| VGG16 | 0.79 | 1.48 | 0.95 |
| TeaLeaf | 0.02 | 0.00 | 0.00 |
| GROMACS | 0.83 | 0.71 | 0.18 |
| GoogLeNet | 0.73 | 0.84 | 0.36 |
| LULESH | −0.51 | −0.01 | 0.95 |
| CloverLeaf | 0.15 | 0.16 | 0.08 |
| QE | **3.74** | 2.51 | 0.20 |

- With 4 KB, every program is ≤ 0.8 % except QE, where 4 KB costs about 1.2 pp more than 32 KB.
- The estimate at default clocks stays ≈ 0 (|est| ≤ 0.22 %).
- Option to test: 8 KB as a compromise, or 4 KB only when the kernel rate is low.

### Launch-kind drift test (15 Dec, out/launchtest_*; launch_test.py)
3 interleaved pairs per condition, 3 s each.
- Not pinned: default 0.996 ms/unit (spread 4.0 %), 2100 1.016 (spread 9.9 %), apparent slowdown +1.9 %.
- Pinned to one core (`taskset -c 7`): default 0.957 (spread **0.2 %**), 2100 0.963 (spread 2.2 %), slowdown +0.7 %.

Conclusion: the drift is CPU-side (thread placement and CPU clock); pinning removes most of it. The launch kind's true GPU-clock sensitivity is small (< 1 %).
No test program in scenarios/ uses the launch kind (checked with grep), so the drift affects only the characterisation table, not any controller result.
Fix: pb.py characterize runs phasebench pinned (taskset -c 7). The test programs are unchanged.

### Long-kernel live comparison, per-unit ticks, 3 repeats (15 Dec, out/longlive_r*; LATEST_LONGLIVE)

| Program | NVML guarded | Kernel timing v2, 32 KB | Kernel timing v3a, 4 KB | Oracle guarded |
|---|---|---|---|---|
| steady_ai384_L250 | final 17.3, peak 17.7 | 19.4 / 19.7 | **4.7 / 5.8** | 5.0 / 7.4 |
| alt_long_250 | 4.6 / 5.8 | 9.3 / 23.9 | 4.7 / 19.4 | 4.8 / 8.2 |
| hidden_ai384_L1000 | 10.0 / 21.9 | 12.1 / 26.1 | **2.9 / 3.1** | 5.0 / 22.6 |
| longmix_s4 | 8.6 / 18.3 | 4.1 / 27.5 | 4.1 / 11.8 | 5.0 / 17.1 |

Seconds over 5.5 %, v2 → v3a, by program:

| Program | v2 (s) | v3a (s) |
|---|---|---|
| steady_ai384_L250 | 44.8 | 3.3 |
| alt_long_250 | 42.9 | 3.9 |
| hidden_ai384_L1000 | 43.7 | 0.0 |
| longmix_s4 | 12.9 | 9.9 |

Energy saved, v3a: 9.5 / 15.3 / 9.9 / 8.3 %.

- v3a with 4 KB buffers fixes the steady and hidden long-kernel cases: the final slowdown is under 5 %.
- Peaks stay high on alt_long_250 and longmix_s4, and even the ORACLE peaks at 8–23 % on long-kernel programs.
  - Hypothesis: a long kernel launched under a low cap cannot be sped up until it finishes, and early in a run the denominator T is small, so the peak comes from actuation granularity, not from the estimate.
  - To check in week 4: where the peaks occur in time; restrict the low caps until T > a few kernel lengths.
- The characterisation was rerun with pinning (out/char_ newest).
  - launch is still +4.3 % at 2400 and −0.3 % at 2100, so pinning inside the long mixed characterisation run did NOT stabilise it. The launch_test result (0.2 % spread) holds only for isolated launch runs. Still open.
  - ai256 reads −2.9 % at 2100 again (2nd time), so it is reproducible, not noise. It is faster at 2100 than at default; to investigate (memory-contention effect?).

### Week 3 start (15 Dec evening)

**Overlap correction, variant v3b (kest_variants.KEst3b).** When the kernel time summed over a 50 ms bin exceeds the bin's wall time, the bin's accounting is scaled by span/total. Offline MAE, v3a → v3b:

| Program | v3a (pp) | v3b (pp) |
|---|---|---|
| steady_overlap | 6.79 | 1.18 |
| hidden_overlap | 3.42 | 0.62 |
| all 21 short-kernel programs | 1.23 | 0.83 |

There is no effect on the other programs.

**FOUND: controller clock started before benchmark timing (warm-up misalignment).**
- phasebench warms up by running one unit of every phase line before timing starts.
- control.py started its clock (T) as soon as the progress file existed, which is before the warm-up.
- Offset by program (first scheduled cap change against the benchmark's epoch0):

| Program | Offset (s) |
|---|---|
| hidden_ai384_L1000 | −21.2 |
| alt_long_250 | −10.6 |
| longmix_s4 | −10.1 |
| churn_10ms_s5 | −3.8 |
| alt_50ms | −0.7 |
| churn_100ms_s6 | −0.3 |
| steady_ai384_L250 | −0.2 |
| all others | ≤ 0.1 |

- This explains:
  - the "28 % at default clocks" truth artefact at run start;
  - the −15 pp "under-estimates" on churn_10ms;
  - very likely the high ORACLE peaks on the long programs.
- The 6-program comparison of 10–13 Dec is not affected: offsets ≤ 0.1 s.
- Results on the long-kernel programs and churn_10ms from 13–15 Dec (v3live, longlive, sched) are affected and are superseded by the reruns below.
- Fix: control.py ProgressReader.read() returns None until the first progress_put (seq > 0), i.e. until timing starts. Backup control.py.bak_20261215b. Verified: offsets are now +0.05 s.
- control.py: `--kest v2|v3a|v3b` and `--kbuf N` (CUPTI buffer KB) options; results.csv gains kest and kbuf columns.

**Running:** queue_week3a.sh, about 2.2 h, on 9 programs (4 long, 2 churn, 2 overlap, alt_50ms):
1. sched runs with a 4 KB buffer, in out/sched_fix_*;
2. live runs with none, guarded, kguarded v3a/4KB, kguarded v3b/4KB and oracle_guarded, 3 repeats, in out/fixlive_r*.

### Rerun after the alignment fix (15 Dec, out/sched_fix_*, out/fixlive_r1..3)

Offline, 9 sched runs: MAE v2 2.74 → v3a 2.15 → v3b **1.21** pp. The worst under-estimate is −8.1 pp for v2 and −0.4 pp for v3a/v3b.

Live, mean of 3 repeats; final % / peak % / seconds over 5.5 % / energy saved %:

| Program | NVML guarded | kguarded v3a | kguarded v3b | Oracle guarded |
|---|---|---|---|---|
| steady_ai384_L250 | 16.9 / 17.0 / 46.0 / 25.7 | 4.7 / 4.9 / 0 / 10.0 | 4.7 / 5.3 / 0.7 / 9.4 | 5.0 / 7.6 / 1.6 / 6.4 |
| alt_long_250 | 4.1 / 6.9 / 1.0 / 9.3 | 4.1 / 5.5 / 0.9 / 12.3 | 4.2 / 4.3 / 0 / 12.8 | 5.0 / 7.5 / 1.3 / 11.4 |
| hidden_ai384_L1000 | 9.9 / 12.9 / 42.9 / 17.8 | 2.2 / 3.6 / 0 / 8.0 | 2.6 / 5.9 / 3.5 / 7.7 | 5.0 / 10.8 / 8.1 / 6.7 |
| longmix_s4 | 8.3 / 9.6 / 40.4 / 15.3 | **15.1 / 18.2 / 47.0** / 21.0 | **14.6 / 18.3 / 46.8** / 20.7 | 5.0 / 8.1 / 2.4 / 9.6 |
| churn_10ms_s5 | 8.8 / 8.9 / 42.8 / 24.2 | 3.7 / 4.5 / 0 / 12.5 | 3.4 / 4.6 / 0 / 11.4 | 5.0 / 5.0 / 0 / 18.5 |
| churn_100ms_s6 | 8.2 / 9.8 / 42.4 / 23.2 | 2.7 / 6.0 / 0.3 / 8.9 | 3.4 / 5.3 / 0 / 9.8 | 5.0 / 5.9 / 0.3 / 16.7 |
| steady_overlap | 5.0 / 6.1 / 1.7 / 17.1 | 2.4 / 2.7 / 0 / 5.9 | 3.6 / 3.6 / 0 / 16.3 | 5.0 / 5.0 / 0 / 20.0 |
| hidden_overlap | 4.2 / 5.8 / 0.3 / 17.9 | 2.6 / 3.1 / 0 / 11.8 | 3.8 / 4.2 / 0 / 16.8 | 4.9 / 5.0 / 0 / 22.9 |
| alt_50ms | 4.5 / 5.9 / 0.6 / 17.3 | 4.4 / 4.5 / 0 / 19.6 | 4.7 / 4.7 / 0 / 19.8 | 5.0 / 5.0 / 0 / 21.2 |

- The overlap correction (v3b) recovers energy on the overlap programs (5.9 → 16.3 %, 11.8 → 16.8 %) while staying under 5 %.
- Oracle peaks on long programs are now lower (7.5–10.8 %) but still above 5 %: long-kernel actuation granularity, to study in week 4.
- **longmix_s4 FAILED live**, with the estimate going down to −105 pp.
  - Cause: bins during a clock change were charged to the kernel's current mode without checking per-call time. 5 ms calls were charged against an 83 ms mode, giving A = −4.6 s.
  - Fix v3c (kest_variants.KEst3c):
    - non-stable bins go to the matching known mode, else to a no-reference mode (counted as fully clock-bound);
    - added time per (mode, level) is clipped at ≥ 0.
  - Offline on the 6 longmix live runs, min error: v3b −74 to −105 pp → v3c −1.7 to −10.6 pp.
  - v3c over-estimates longmix by 12–15 pp (safe). It costs a little elsewhere: MAE 0.83 → 1.07 pp on 21 short-kernel programs, 1.21 → 1.35 on the 9 sched_fix programs.
- Running: queue_v3c.sh, live kguarded v3c with 4 KB buffers on 15 programs (the 6 originals and 9 new), 3 repeats, in out/v3clive_r*, ~45 min.

### Live check of v3c with 4 KB buffers on 15 programs, 3 repeats (15 Dec, out/v3clive_r1..3; LATEST_V3CLIVE)
Energy saved is relative to the untraced no-cap runs: fixlive for the new programs, kernel2* for the 6 originals. "Old" = kguarded v2 from the 10–13 Dec repeats.

| Program | Final % | Peak % | s > 5.5 % | Saved % | MAE pp | Old v2: final / peak / s > 5.5 / saved |
|---|---|---|---|---|---|---|
| alt_1000ms | 4.62 | 5.63 | 0.35 | 14.5 | 0.24 | 4.39 / 5.41 / 0.07 / 11.1 |
| alt_200ms | 4.55 | 4.59 | 0 | 18.0 | 0.13 | 4.52 / 5.95 / 0.14 / 12.9 |
| hidden_ai384 | 1.43 | 3.22 | 0 | **6.2** | 2.70 | 4.10 / 5.30 / 0.06 / 9.7 |
| late_trap | 4.40 | 4.47 | 0 | 26.1 | 0.67 | 4.48 / 4.53 / 0 / 26.3 |
| markov_1000ms_s2 | 4.05 | 4.38 | 0 | 15.1 | 1.07 | 4.25 / 4.77 / 0 / 12.1 |
| markov_300ms_s1 | 4.03 | 5.36 | 0.65 | 14.1 | 0.47 | 3.94 / 6.08 / 0.70 / 12.0 |
| steady_ai384_L250 | 4.52 | 4.57 | 0 | 10.0 | 0.42 | – |
| alt_long_250 | 4.08 | 4.31 | 0 | 11.9 | 0.66 | – |
| hidden_ai384_L1000 | 3.65 | 4.53 | 1.44 | 9.2 | 2.21 | – |
| longmix_s4 | 1.72 | 4.41 | 0 | 4.2 | 4.46 | – |
| churn_10ms_s5 | 4.83 | 5.30 | 2.30 | 15.4 | 0.57 | – |
| alt_50ms | 4.49 | 4.58 | 0 | 19.3 | 0.04 | – |
| steady_overlap | 3.72 | 3.73 | 0 | 17.0 | 0.91 | – |
| hidden_overlap | 3.72 | 3.89 | 0 | 16.7 | 1.08 | – |
| churn_100ms_s6 | 3.52 | 4.38 | 0 | 12.6 | 0.97 | – |

- All 15 programs end under 5 %; peaks are ≤ 5.63 %; at most 2.3 s over 5.5 % (churn_10ms).
- **v3c is the first estimator that is safe on all 15 programs.**
- Costs:
  - hidden_ai384 saves less (9.7 → 6.2 %; it over-estimates by 2.7 pp);
  - longmix saves only 4.2 % (over-estimates by 4.5 pp).
- Next (week 3–4): reduce the over-estimation, i.e. the share of no-reference modes; then real programs with v3c.

### 15–16 Dec late: clip check and the false-idle bug
- Clip variants (offline, all live and sched runs):
  - v3c without the ≥ 0 clip falls back to −104 pp on longmix, so the clip is essential;
  - v3d (clip per mode instead of per level) ≈ v3c.
  - Keep v3c.
- Remaining v3c under-estimate (−10.6 pp, hidden_ai384_L1000 run of fixlive r2): the estimate stayed at 0.00 for T = 2.4–6.6 s at 2100 MHz, while the truth rose to 10.6 %.
  - Cause: the controller marked "idle" from driver utilisation samples reading 0 % at each step, although 1 s kernels were running. That cancels the uncovered tail.
  - Checked and rejected: util and memory samples have identical timestamps, so the missing-key default of 0 is not the cause.
  - Why the driver reads 0 is not known yet.
  - Fix: control.py and real_control.py accept an idle mark only if board power < IDLE_W = 58 W. On the 4070 Ti, idle and host phases draw 46–48 W; the lightest kernel kinds (launch, lowocc) draw 55–65 W. Backups *.bak_20261215c.
  - Not yet tested on GPU: the next live runs will show it.

### Real programs with v3c and 4 KB buffers, 2 repeats (15 Dec, out/realv3c_20261215_203620)
Slowdown and energy saved are against untraced no-cap runs in the same session. "Prev" = kguarded v2 with 32 KB buffers (out/real_20261210_162431, 3 repeats).

| Program | Slowdown % | Saved % | Estimate % | Prev: slowdown / saved |
|---|---|---|---|---|
| miniFE | 2.00 | 19.3 | 2.93 | 1.99 / 15.7 |
| miniBUDE | **4.55** | 11.3 | 4.51 | **15.36** / 20.4 |
| CoMD | 4.01 | 7.4 | 4.56 | 7.18 / −1.8 |
| VGG16 | 2.43 | 27.1 | 2.72 | −0.24 / 17.6 |
| TeaLeaf | 0.13 | 28.8 | 0.37 | 0.32 / 27.5 |
| GROMACS | 3.88 | 11.0 | 4.50 | 4.24 / 3.0 |
| GoogLeNet | 3.70 | 26.4 | 4.47 | 3.65 / 15.5 |
| LULESH | 5.63 | 13.0 | 4.51 | 7.83 / 7.3 |
| CloverLeaf | 4.92 | 17.5 | 4.50 | 6.41 / 2.1 |
| QE | **7.73** | 26.4 | 4.50 | (no run) |

- 8 of 10 programs are within 5 % (LULESH 5.6 % is just over), and energy savings rise on almost every program.
- miniBUDE (1.5 s kernels) goes from 15.4 % to 4.6 %: the long-kernel fix works on a real program.
- QE is 7.7 % while its estimate is 4.5 %. About 3.7 pp of this is the tracer's own overhead with 4 KB buffers (measured on 15 Dec), which the estimator cannot see.
- Options for QE:
  - 8 KB buffers;
  - subtract a measured tracer allowance from the budget (e.g. aim at 5 % − overhead);
  - stop tracing once kernel references are learned.
- These runs did NOT have the power-gated idle fix (it was added after they started).

### Idle gate checked live; QE with 8 KB buffers (16 Dec 00:20; out/v3cgate_r1,r2 and out/qebuf8_*)
v3c with the power-gated idle mark, 15 programs, 2 repeats, compared with v3c without the gate (out/v3clive, 3 repeats):

| Program | Gate: final / peak / s > 5.5 % | No gate: final / peak / s > 5.5 % |
|---|---|---|
| hidden_ai384_L1000 | 2.41 / 3.74 / **0** | 3.65 / 4.53 / 1.44 |
| churn_10ms_s5 | 3.61 / 4.68 / **0** | 4.83 / 5.30 / 2.30 |
| markov_300ms_s1 | 4.12 / 4.69 / 0.55 | 4.03 / 5.36 / 0.65 |
| alt_1000ms | 4.57 / 5.77 / 0.59 | 4.62 / 5.63 / 0.35 |

- The other 11 programs are within ±0.3 pp of the no-gate runs; none goes over 5.5 %.
- Totals: 14 of 15 programs peak ≤ 4.8 %, and the worst peak is 5.77 % (alt_1000ms).
- The total time over 5.5 % across all 15 programs falls from 4.7 s to 1.1 s.
- QE tracer overhead with 8 KB buffers is 2.9 % (757.2 vs 735.8 s, 2 repeats). With 4 KB it was 3.7 %, with 32 KB 2.5 %.
- The buffer size alone cannot remove QE's overhead. Week-4 option: a tracer allowance in the budget, or stop tracing once references are learned.

**Current method (as of 16 Dec):**
- estimator kest_variants.KEst3c (v3c);
- CUPTI buffer 4 KB;
- idle marks gated by power < 58 W;
- controller started at benchmark timing (warm-up fix).

### Tracer allowance, v3e (16 Dec 00:30)
- Tracer overhead per kernel launch (realbuf4 / realoverhead): VGG16 1.6–3.0 µs, GROMACS 2.0–2.4, GoogLeNet 2.3–2.6, CloverLeaf 0.8, QE 1.0 (32 KB) / 1.5 (4 KB). Low-rate programs are within noise.
- v3e = v3c + launches × TRACER_US (1.5 µs) added to the added time (kest_variants.KEst3e).
- Offline replay of the realv3c runs (final estimate vs true final slowdown):

| Program | v3c (%) | v3e at 2 µs (%) | True (%) |
|---|---|---|---|
| QE | 4.5 | 9.9 | 7.7 |
| GROMACS | 4.5 | 5.15 | 2.8–4.9 |
| GoogLeNet | 4.5 | 5.15 | 3.5–3.9 |

  - With 1.5 µs, QE ≈ 8.6 %, which is still safe.
- Remaining real-program under-estimate: LULESH repeat 1, true 6.35 vs estimate 4.46. The untraced spread of LULESH is 0.95 %, so this is partly noise. To check.
- Running: real programs with v3e and 4 KB buffers, power-gated idle, 2 repeats, in out/realv3e_20261216_002931 (~1.8 h).

### Real programs with v3e (16 Dec, out/realv3e_20261216_002931, 2 repeats)
Per program: slowdown % (per repeat) / energy saved %, compared with v3c.

| Program | v3e slowdown % (repeats) | v3e saved % | v3c slowdown % | v3c saved % |
|---|---|---|---|---|
| miniFE | 0.89 | 20.7 | 2.00 | 19.3 |
| miniBUDE | 3.42 | 11.3 | 4.55 | 11.3 |
| CoMD | 3.84 | 7.2 | 4.01 | 7.4 |
| VGG16 | 2.90 | 24.8 | 2.43 | 27.1 |
| TeaLeaf | 0.14 | 28.6 | 0.13 | 28.8 |
| GROMACS | −0.36 | 13.0 | 3.88 | 11.0 |
| GoogLeNet | 4.62 | 23.3 | 3.70 | 26.4 |
| LULESH | **6.01 (6.12, 5.90)** | 15.0 | 5.63 | 13.0 |
| CloverLeaf | 4.08 | 15.7 | 4.92 | 17.5 |
| QE | **4.17** | **2.9** | 7.73 | 26.4 |

Mean energy saved: v3e 16.2 %, v3c 18.8 %.

- QE is now within budget, but saves almost nothing. The tracer's own cost (~3–4 %) uses most of the 5 % budget.
  - Conclusion: for programs with very high kernel rates (QE: 25 k launches/s), per-kernel tracing is too expensive under a 5 % budget.
  - Options: detach the tracer once kernel references are learned; or fall back to NVML for such programs.
- LULESH is over in all 4 runs (v3c 5.63, v3e 6.12 / 5.90) while its estimate reads 4.5. This is a real under-estimate of ~1.5 pp, not tracer overhead (LULESH overhead ≈ 0). **Next to investigate.**
- GROMACS reads −0.4 % true slowdown while the estimate is 4.5 %. GPU time is apparently not on its critical path (CPU–GPU overlap), so the estimate is safe but conservative.

### LULESH under-estimate found: reference taken below the default clock; v3f (16 Dec 02:00)
- LULESH kernel time is 98 % of run time, so gaps are not the cause.
- Per-call times of its main kernels are constant over the run, so drift is not the cause.
- Estimated vs measured added time per kernel (capped run against a traced uncapped run): the estimate saw only 71 %. Sum: 6.83 s estimated vs 9.57 s measured.
- Cause: ref() averages all levels ≥ REF_CLOCK (2670 MHz) as "default". But the uncapped GPU runs at ~2730 MHz, and LULESH's main kernel reference came only from 2670 MHz bins: 11.54 ms vs 11.29 ms truly at default.
- Fix v3f (kest_variants.KEst3f): a per-call time at level l < F0 is scaled by l/F0 (fully clock-bound, i.e. the smallest possible default time). This is safe by construction.
- Offline replay of final estimates on the real runs:
  - LULESH: 6.34 / 5.78 / 4.99 / 6.39 vs true 6.12 / 5.90 / 4.92 / 6.35 (v3e read ~4.5);
  - CloverLeaf repeat: 6.23 vs true 5.39;
  - remaining under-estimates ≤ 0.4 pp (GoogLeNet 4.50 vs 4.88).
- Cost on phasebench (offline MAE): +0.15–0.2 pp (1.05 → 1.24; 1.28 → 1.42).
- Running: queue_v3f.sh. Live v3f on the 15 phasebench programs, 2 repeats, out/v3flive_r*. Then the real programs, 2 repeats, out/realv3f_* (~2.3 h).

### Live check of v3f (16 Dec 02:20–04:20; out/v3flive_r1,r2 and out/realv3f_20261216_024123)

**Phasebench, 15 programs, 2 repeats:**
- All final slowdowns are 2.2–4.3 %; the max peak is 5.37 %; total time over 5.5 % is 1.36 s (0.09–1.27 s on 2 programs).
- MAE is 0.2–3.2 pp; the largest values are longmix 3.2 and hidden_ai384 2.1, both over-estimates.

**Real programs, 2 repeats.** Slowdown % (repeats) and energy saved %:

| Program | Slowdown % (repeats) | Saved % |
|---|---|---|
| miniFE | 1.79 (2.02, 1.56) | 18.1 |
| miniBUDE | 3.86 (3.72, 4.00) | 12.3 |
| CoMD | 4.37 (3.55, 5.20) | 7.6 |
| VGG16 | 3.71 (3.64, 3.77) | 24.0 |
| TeaLeaf | 0.16 | 28.2 |
| GROMACS | 5.05 (**8.27**, 1.82) | 9.2 |
| GoogLeNet | 2.78 | 23.9 |
| LULESH | 4.62 (4.74, 4.50) | 11.7 |
| CloverLeaf | 3.64 | 15.3 |
| QE | 4.34 | 2.4 |

- LULESH is now within budget (it was 6.0 % with v3e). CoMD repeat 1 is 5.2 %, which is within its 0.3 % noise of the guard band.
- **GROMACS repeat 0: 91.18 s vs untraced 83.20 / 85.24 s, i.e. 8.3–9.6 %**, while the estimate read 4.50 %. Repeat 1 was 1.8 %.
  - GROMACS untraced times over all sessions range from 83.0 to 87.9 s (outliers 87.9, 85.2, 84.1), so this program is noisy.
  - CPU load (load1) was not higher during the slow run: 5.0 mean vs 6.8–6.9 in the none runs.
  - Hypotheses, unverified:
    - (a) GROMACS's start-up PME load-balancing tunes its CPU/GPU split from timings measured under the cap, so it can pick a slower setup. A kernel-time estimate cannot see a changed algorithm choice.
    - (b) 16 OpenMP threads on a shared server.
  - md.log is overwritten per run, so (a) cannot be checked from these runs.
  - Week-4 test: a repeat with `-notunepme`, via an override in real_control.py (drlcap_faithful/workloads.py must not be modified).
- QE: within budget but saves only 2.4 % (tracer cost); see 16 Dec 02:20.

**Method as of 16 Dec:** v3f (kest_variants.KEst3f), CUPTI buffer 4 KB, power-gated idle, controller aligned with benchmark timing.

### GROMACS variability test (16 Dec 04:20–04:45; out/gmx_tune_*, out/gmx_notune_*; v3f, 4 KB, 4 repeats each)

| Setting | Untraced, uncapped (s) | kguarded (s) | Slowdown (%) |
|---|---|---|---|
| Default PME tuning | 82.98–83.20 | 85.43, 85.61, 86.36, 86.99 | 2.9, 3.0, 4.0, 4.7 |
| `-notunepme` | 78.93–79.15 | 81.11–81.41 | 2.8–2.9 |

- With default tuning, kguarded repeat 2 chose a different PME grid (192×192×96, cutoff 1.038) from all 7 other runs (200×200×100, cutoff 1.000). That repeat is one of the two slower ones.
- With `-notunepme`, capped runs are very consistent (spread 0.3 s).
- The tuning itself costs GROMACS ~4 s (83 vs 79 s), even uncapped.
- The 8.3 % run of 16 Dec 02:55 was not reproduced (0 of 4).
- Conclusion: PME tuning under a cap adds variability (a different grid in 1 of 4 runs). Whether it explains the 8.3 % run is still a hypothesis: that run's md.log was not saved.
- For final runs, GROMACS's tuning can be kept (faithful to the paper's setup; more variability) or switched off (`-notunepme`; stable). Decision for the user.

### 16 Dec (day)
- **Correction to the 14 Dec buffer test:** kernel_stream2 ignores KSTREAM_BUF_KB below 4 (`if (kb && atol(kb) >= 4)`). The "1 KB" runs (out/sched_buf1_*) therefore used the default 32 KB, which explains why "1 KB" looked worse than 4 KB. The 1 KB column of that table is really a second 32 KB run.
- GROMACS: the user said "go ahead" without choosing, so final runs keep GROMACS's default PME tuning (as in the paper). `-notunepme` is reported only as a side check (env GMX_NOTUNEPME in real_control.py). real_control.py now saves md_<tag>.log for GROMACS (backup real_control.py.bak_20261216).
- **Duty-cycled tracing for high kernel rates (QE):**
  - cupti/kernel_stream3.c → libkernel_stream3.so. KSTREAM_DUTY="on_ms,period_ms" turns kernel recording on for on_ms of every period and writes "W,<ms>,<1|0>" switch records. Without KSTREAM_DUTY it is identical to v2. build.sh now builds stream2 and stream3 (backup .bak_20261216).
  - Both runners take KSTREAM_LIB (library file) and pass KSTREAM_DUTY through.
  - Estimator v3g (kest_variants.KEst3g; Stream3 reads W records): untraced time adds k × P.
    - P = ∫(1 − f/F0) dt is what a fully clock-bound program would add.
    - k = measured added time / P over traced time: the maximum of the whole-run and last-window values, and 1 until measured.
    - Offline without duty, v3g = v3f exactly (MAE 1.08 on v3flive r1).
  - Checked: switch records appear as intended (1 s on, 4 s off).
  - Running: queue_duty.sh (~80 min):
    1. sched runs with duty 1000,5000 and 1000,3000 on 6 programs (out/sched_duty*);
    2. QE overhead with duty 1000,5000 (out/qeduty_ovh_*);
    3. QE kguarded v3g (out/qeduty_kg_*).
- Duty-cycled phasebench (sched, 6 programs), offline MAE / worst error, v3f (ignores the gaps) vs v3g:
  - duty 1000,5000: v3f 4.57 / −10.9; **v3g 1.95 / −3.9**;
  - duty 1000,3000: v3f 3.10 / −9.8; **v3g 2.39 / −4.1**.
  - v3g is accurate on steady programs (steady_ai384 0.70). It under-estimates by up to ~4 pp when phases change inside untraced gaps (alt_long_250, hidden_ai384).
  - Rule: use duty-cycled tracing only for programs with very high kernel rates (QE-like), not by default.
  - kest_variants: v3a/b/c now drop switch records ("__W__") so older variants replay duty runs.
- QE with duty 1000,5000 and 4 KB buffers (out/qeduty_ovh_*, out/qeduty_kg_*, 2 repeats each):
  - Tracer overhead: 748.0 vs 734.3 s = **1.9 %**. Always-on 4 KB was 3.7 %, so duty cycling halves it but does not cut it 5×. Hypothesis: CUPTI keeps a per-launch cost even while kernel recording is disabled.
  - kguarded v3g: 753.9 / 755.3 s, slowdown **2.8 %**, energy saved **6.8 %** (always-on v3f: 4.3 % slowdown, 2.4 % saved). The estimate reads 4.5 %, so it is conservative by ~1.7 pp.
  - QE remains a weak case for per-kernel tracing: the best so far is 6.8 % saved, against 26 % when the overrun is ignored (v3c).

### Slowdown-rate accuracy (16 Dec; eval_replay.py now reports rMAE / rbias)
Rate = dσ/dt over 2 s windows, in pp/s, estimate vs ticks truth.

| Dataset | Variant | Rate MAE (pp/s) | Rate bias (pp/s) |
|---|---|---|---|
| sched_fix, 9 new programs | v2 | 0.67 | +0.06 |
| sched_fix, 9 new programs | v3f | **0.22** | +0.01 |
| original sched, 21 programs | v2 | 0.19 | +0.05 |
| original sched, 21 programs | v3f | 0.18 | 0.00 |
| live v3f runs (capped by the estimate itself), 15 programs, 2 repeats | v3f | **0.09–0.11** | −0.01 |
| duty-cycled, 1000/5000 | v3f | 0.79 | – |
| duty-cycled, 1000/5000 | v3g | 0.58 | – |
| duty-cycled, 1000/3000 | v3f | 0.48 | – |
| duty-cycled, 1000/3000 | v3g | 0.60 | – |

- The worst rate error is on long kernels: hidden_ai384_L1000 3.36 → 0.51 pp/s, alt_long_250 0.75 → 0.54. Records arrive in lumps there (one per kernel end).
- The duty cycle costs rate accuracy (0.5–0.6 pp/s): the rate in untraced gaps is extrapolated.
- Note: the old sched set still contains the misaligned churn_10ms run (min −15), so use sched_fix for churn.

### Commit 53b576b (16 Dec), pushed to origin/main
- Committed: synth/ code, PROGRESS.md, deck/explainer sources, per-run results tables and logs, cupti/kernel_stream2.c and 3.c, build.sh, safe_clock.py, thermal_guard.py.
- NOT committed (synth/.gitignore): raw data in out/ (kin_*.jsonl 1.4 GB, ktrace_* 481 MB, ticks_* 174 MB, kest_*.json, progress_*.bin), phasebench binaries, *.bak_* backups. The raw data stays on the server under budget_study/synth/out/. eval_replay.py needs kin_* and ticks_*, so it can only be run on the server.
- Left untouched: report/ (untracked, contains the DRLCap bibitem fix), earlier-phase untracked results (smooth/thermal/v2budget), and modified tracked files from before this session (analyze_budget.py, plot_budget.py, run_budget.py, shield.py).
