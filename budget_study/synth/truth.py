"""Ground truth vs online estimates of slowdown and its rate (no GPU).

  python synth/truth.py [record_dir]        (default: the directory in out/LATEST_RECORD)

For every scenario and fixed cap recorded by record.py:

TRUTH  The reference timeline is the mean over the default-clock runs, tick by tick
       (phasebench ticks are deterministic). True running slowdown at tick i:
       sigma(i) = T_cap(i) / T_ref(i) - 1; true rate = its slope over 100 ms.

ONLINE The controller's view is replayed from the recorded telemetry, causally,
       at monitoring interval D in {0.1, 0.2, 0.3, 0.6, 1, 2} s:
         snap  NVML 1 s-snapshot util / mem util (what DRLCap and our shield read)
         drv   mean of the driver's 200 ms samples since the last reading
         kind  the true kind sensitivity from the characterisation (an oracle on b)
       speed s = 1 / (b f0/f + 1 - b), b = util (1 - 0.9 mem), f = measured SM clock;
       work W += D s (held over the interval, as the shield does); sigma_est = T/W - 1;
       rate_est = (1 - s (1 + sigma_est)) / W.

METRICS per (scenario, cap, source, D), from 2 s into the run:
  under_max     largest sigma_true(t) - sigma_est(t_k) for t in (t_k, t_k + D]:
                the margin a shield at interval D would have needed (pp)
  under_p95     95th percentile of the same
  abs_err       mean |sigma_est - sigma_true| at the readings (pp)
  rate_err      mean |rate_est - rate_true| at the readings (pp/s)
  final_err     sigma_est - sigma_true at the end (pp)

Writes <record_dir>/truth_metrics.csv, truth_summary.csv and figures in <record_dir>/fig/.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
F0 = 2720.0
G = 0.9
DS = [0.1, 0.2, 0.3, 0.6, 1.0, 2.0]
SOURCES = ["snap", "drv", "kind"]
SKIP = 2.0


def read_ticks(path):
    lines = open(path).read().splitlines()
    epoch0 = float(lines[0].split()[2])
    rows = list(csv.DictReader(lines[1:]))
    return epoch0, np.array([float(r["t_s"]) for r in rows]), [r["kind"] for r in rows], \
        np.array([int(r["line"]) for r in rows])


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    return rows


def kind_b():
    """Oracle b per phase name from the newest characterisation at 2100 MHz."""
    paths = sorted(glob.glob(os.path.join(HERE, "out", "char_*", "sensitivity.csv")))
    if not paths:
        return {}
    b = {}
    for r in csv.DictReader(open(paths[-1])):
        sl = float(r["slowdown_pct_2100"]) / 100
        b[r["kind"]] = min(max(sl / (F0 / 2100 - 1), 0.0), 1.0)   # slowdown = b (f0/f - 1)
    b["idle"] = 0.0
    return b


def line_names(scen):
    names = {}
    for i, ln in enumerate(open(os.path.join(HERE, "scenarios", scen + ".phases")), 1):
        if "#" in ln and not ln.lstrip().startswith("#"):
            names[i] = ln.split("#")[1].strip()
        elif ln.startswith("idle"):
            names[i] = "idle"
    return names


def replay(src, D, t_end, tel, drv, kb, kind_at):
    """Causal online estimate at readings t_k = D, 2D, ... (seconds from start)."""
    tt, util, mem, clk = tel
    dt_, dk, dv = drv
    tk = np.arange(D, t_end, D)
    W, T = 0.0, 0.0
    out = []
    prev = 0.0
    for t in tk:
        j = np.searchsorted(tt, t, side="right") - 1
        if j < 0:
            continue
        f = max(clk[j], 1.0)
        if src == "snap":
            u, m = util[j] / 100, mem[j] / 100
        elif src == "drv":
            su = dv[(dk == 0) & (dt_ > prev) & (dt_ <= t)]
            sm = dv[(dk == 1) & (dt_ > prev) & (dt_ <= t)]
            if su.size == 0:
                su = dv[(dk == 0) & (dt_ <= t)][-1:]
            if sm.size == 0:
                sm = dv[(dk == 1) & (dt_ <= t)][-1:]
            u = (su.mean() if su.size else 0) / 100
            m = (sm.mean() if sm.size else 0) / 100
        if src == "kind":                      # oracle: true mean sensitivity over the interval just ended
            grid = np.linspace(prev, t, 21)[1:]
            b = float(np.mean([kb.get(kind_at(x), 0.0) for x in grid]))
        else:
            b = min(max(u * (1 - G * m), 0.0), 1.0)
        s = 1.0 / (b * F0 / f + 1 - b)
        W += D * s
        T = t
        sig = 100 * (T / W - 1)
        rate = 100 * (1 - s * (1 + sig / 100)) / W
        out.append((t, sig, rate))
        prev = t
    return np.array(out)


def main():
    rec = sys.argv[1] if len(sys.argv) > 1 else open(os.path.join(HERE, "out", "LATEST_RECORD")).read().strip()
    if not os.path.isabs(rec):
        rec = os.path.join(HERE, "..", rec)
    plan = json.load(open(os.path.join(rec, "plan.json")))
    kb = kind_b()
    figdir = os.path.join(rec, "fig")
    os.makedirs(figdir, exist_ok=True)
    rows, examples = [], {}
    for scen in plan["scenarios"]:
        refs = [p for p in sorted(glob.glob(os.path.join(rec, f"ticks_{scen}_r*.csv")))]
        if not refs:
            continue
        rt = [read_ticks(p)[1] for p in refs]
        n = min(len(x) for x in rt)
        if any(len(x) != n for x in rt):
            print("warning: tick count differs across references for", scen)
        tref = np.mean([x[:n] for x in rt], axis=0)
        ref_noise = 100 * np.std([x[n - 1] for x in rt]) / tref[-1]
        names = line_names(scen)
        for cond in ("c2400", "c2100"):
            p = os.path.join(rec, f"ticks_{scen}_{cond}.csv")
            if not os.path.exists(p):
                continue
            e0, tc, kinds, lines = read_ticks(p)
            m = min(n, len(tc))
            tc, lines = tc[:m], lines[:m]
            ok = tref[:m] > 0.2
            sig_true = np.full(m, np.nan)
            sig_true[ok] = 100 * (tc[ok] / tref[:m][ok] - 1)
            # true rate: slope of sigma over 100 ms of the cap run
            rate_true = np.full(m, np.nan)
            for i in range(m):
                j = np.searchsorted(tc, tc[i] - 0.1)
                if j < i and ok[j]:
                    rate_true[i] = (sig_true[i] - sig_true[j]) / (tc[i] - tc[j])
            tel_r = read_csv(os.path.join(rec, f"tel_{scen}_{cond}.csv"))
            tel = tuple(np.array([float(r[k]) for r in tel_r]) for k in ("t", "util", "mem_util", "clock"))
            tel = (tel[0] - e0,) + tel[1:]
            drv_r = read_csv(os.path.join(rec, f"drv_{scen}_{cond}.csv"))
            drv = (np.array([float(r["t"]) for r in drv_r]) - e0,
                   np.array([0 if r["kind"] == "util" else 1 for r in drv_r]),
                   np.array([float(r["value"]) for r in drv_r]))

            def kind_at(t, tc=tc, lines=lines):
                i = min(np.searchsorted(tc, t), len(lines) - 1)
                return names.get(int(lines[i]), "idle")

            for src in SOURCES:
                if src == "kind" and not kb:
                    continue
                for D in DS:
                    est = replay(src, D, tc[-1], tel, drv, kb, kind_at)
                    if est.size == 0:
                        continue
                    under, aerr, rerr = [], [], []
                    for k in range(len(est)):
                        t, s_e, r_e = est[k]
                        if t < SKIP:
                            continue
                        win = (tc > t) & (tc <= t + D) & ok
                        if win.any():
                            under.append(np.nanmax(sig_true[win]) - s_e)
                        i = min(np.searchsorted(tc, t), m - 1)
                        if ok[i]:
                            aerr.append(abs(s_e - sig_true[i]))
                            if not np.isnan(rate_true[i]):
                                rerr.append(abs(r_e - rate_true[i]))
                    rows.append({"scenario": scen, "cap": cond[1:], "source": src, "interval_s": D,
                                 "under_max": max(under) if under else np.nan,
                                 "under_p95": float(np.percentile(under, 95)) if under else np.nan,
                                 "abs_err": float(np.mean(aerr)) if aerr else np.nan,
                                 "rate_err": float(np.mean(rerr)) if rerr else np.nan,
                                 "final_err": est[-1, 1] - sig_true[m - 1],
                                 "true_final": sig_true[m - 1], "ref_noise_pct": ref_noise})
                    if D == 0.3 and cond == "c2100" and scen in ("alt_1000ms", "hidden_ai384", "late_trap",
                                                                  "hidden_pcie_h2d", "markov_1000ms_s2", "alias_1s"):
                        examples.setdefault(scen, {"t": tc, "true": sig_true})[src] = est
            print(f"{scen:22s} {cond}: true final {sig_true[m - 1]:6.2f} %  ref noise {ref_noise:.2f} %", flush=True)
    keys = ["scenario", "cap", "source", "interval_s", "under_max", "under_p95", "abs_err", "rate_err",
            "final_err", "true_final", "ref_noise_pct"]
    with open(os.path.join(rec, "truth_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    # summary over scenarios
    agg = defaultdict(list)
    for r in rows:
        agg[(r["source"], r["interval_s"])].append(r)
    with open(os.path.join(rec, "truth_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "interval_s", "runs", "needed_margin_max_pp", "needed_margin_median_pp",
                    "mean_abs_err_pp", "mean_rate_err_pp_per_s", "mean_final_err_pp"])
        for (src, D), rs in sorted(agg.items()):
            w.writerow([src, D, len(rs), f"{np.nanmax([r['under_max'] for r in rs]):.3f}",
                        f"{np.nanmedian([r['under_max'] for r in rs]):.3f}",
                        f"{np.nanmean([r['abs_err'] for r in rs]):.3f}",
                        f"{np.nanmean([r['rate_err'] for r in rs]):.3f}",
                        f"{np.nanmean([r['final_err'] for r in rs]):.3f}"])
    print(open(os.path.join(rec, "truth_summary.csv")).read())

    # figure: needed margin vs monitoring interval
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    col = {"snap": "#C0392B", "drv": "#2E86C1", "kind": "#27AE60"}
    lab = {"snap": "NVML 1 s snapshot (current)", "drv": "driver 200 ms samples", "kind": "true kind sensitivity (oracle)"}
    for ax, stat, title in ((axes[0], "under_max", "worst case over all scenarios"),
                            (axes[1], "under_p95", "median scenario, 95th percentile")):
        for src in SOURCES:
            ys = []
            for D in DS:
                v = [r[stat] for r in rows if r["source"] == src and r["interval_s"] == D]
                if v:
                    ys.append(np.nanmax(v) if stat == "under_max" else np.nanmedian(v))
            if len(ys) == len(DS):
                ax.plot(DS, ys, "o-", color=col[src], label=lab[src], lw=2)
        ax.axhline(1.0, color="k", ls=":", lw=1)
        ax.text(DS[0], 1.05, "current 1 pp margin", fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(DS)
        ax.set_xticklabels([f"{d:g}" for d in DS])
        ax.set_xlabel("monitoring interval (s)")
        ax.set_ylabel("margin needed to never exceed the budget (pp)")
        ax.set_title(title)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "needed_margin_vs_interval.png"), dpi=150)
    # figure: example timelines
    if examples:
        k = len(examples)
        fig, axes = plt.subplots((k + 1) // 2, 2, figsize=(13, 3.2 * ((k + 1) // 2)), squeeze=False)
        for ax, (scen, ex) in zip(axes.flat, examples.items()):
            ax.plot(ex["t"], ex["true"], color="k", lw=1.5, label="true (phasebench)")
            for src in SOURCES:
                if src in ex:
                    ax.plot(ex[src][:, 0], ex[src][:, 1], color=col[src], lw=1.2, label=lab[src])
            ax.set_title(f"{scen}, cap 2100 MHz, reading every 0.3 s", fontsize=10)
            ax.set_ylim(-2, 35)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("slowdown so far (%)")
        axes.flat[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "timelines_2100.png"), dpi=150)
    print("figures in", figdir)


if __name__ == "__main__":
    main()
