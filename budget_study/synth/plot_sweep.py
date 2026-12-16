"""Plots and summary for a sweep_control.py run (no GPU).

  python synth/plot_sweep.py [sweep_dir]     (default: directory in out/LATEST_SWEEP)

Energy saved is relative to the same scenario's 'none' run (NVIDIA default
clocks) in the same sweep. Writes summary.csv and fig/*.png into sweep_dir.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else open(os.path.join(HERE, "out", "LATEST_SWEEP")).read().strip()
    if not os.path.isabs(d):
        d = os.path.join(HERE, "..", d)
    rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
    base = {r["scenario"]: float(r["energy_j"]) for r in rows if r["policy"] == "none"}
    for r in rows:
        r["saved"] = 100 * (1 - float(r["energy_j"]) / base[r["scenario"]]) if r["scenario"] in base else np.nan
        r["key"] = (r["policy"], r["interval"], r["margin"])
    scens = sorted({r["scenario"] for r in rows})
    agg = defaultdict(list)
    for r in rows:
        if r["policy"] != "none":
            agg[r["key"]].append(r)
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "interval", "margin", "runs", "energy_saved_pct_mean", "final_slowdown_pct_mean",
                    "max_true_slowdown_pct_worst", "time_over_budget_s_total", "runs_over_budget_at_end",
                    "readings_mean", "mean_interval_s", "clock_cmds_mean"])
        for k in sorted(agg, key=lambda k: (k[0], str(k[1]), str(k[2]))):
            rs = agg[k]
            w.writerow([*k, len(rs), f"{np.nanmean([r['saved'] for r in rs]):.2f}",
                        f"{np.mean([float(r['final_slowdown_pct']) for r in rs]):.2f}",
                        f"{max(float(r['max_true_slowdown_pct']) for r in rs):.2f}",
                        f"{sum(float(r['time_over_budget_s']) for r in rs):.2f}",
                        sum(float(r["final_slowdown_pct"]) > 5.0 for r in rs),
                        f"{np.mean([float(r['readings']) for r in rs]):.0f}",
                        f"{np.mean([float(r['mean_interval_s']) for r in rs]):.3f}",
                        f"{np.mean([float(r['clock_cmds']) for r in rs]):.0f}"])
    print(open(os.path.join(d, "summary.csv")).read())

    fig_dir = os.path.join(d, "fig")
    os.makedirs(fig_dir, exist_ok=True)
    intervals = sorted({float(r["interval"]) for r in rows if r["policy"] == "fixed"})
    margins = sorted({float(r["margin"]) for r in rows if r["policy"] == "fixed"})
    col = {0.0: "#C0392B", 0.5: "#E67E22", 1.0: "#2E86C1"}

    def fixed(i, m):
        return [r for r in rows if r["policy"] == "fixed" and float(r["interval"]) == i and float(r["margin"]) == m]

    special = {"adaptive": ("#27AE60", "adaptive (rate-aware)"), "oracle": ("#555555", "oracle (true slowdown)")}
    panels = [("time_over_budget_s", "time above 5 % budget, total over scenarios (s)", sum),
              ("max_true_slowdown_pct", "worst true slowdown during run (%)", max),
              ("saved", "energy saved vs default, mean (%)", np.nanmean)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (field, label, fn) in zip(axes, panels):
        for m in margins:
            ys = [fn([float(r[field]) for r in fixed(i, m)]) for i in intervals]
            ax.plot(intervals, ys, "o-", color=col.get(m, "k"), lw=2, label=f"fixed interval, margin {m:g} pp")
        for pol, (c, lab) in special.items():
            rs = [r for r in rows if r["policy"] == pol]
            if rs:
                x = np.mean([float(r["mean_interval_s"]) for r in rs])
                ax.plot([x], [fn([float(r[field]) for r in rs])], "*", ms=16, color=c, label=lab)
        if field == "max_true_slowdown_pct":
            ax.axhline(5, color="k", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(intervals)
        ax.set_xticklabels([f"{i:g}" for i in intervals])
        ax.set_xlabel("monitoring interval (s)")
        ax.set_title(label, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "sweep_interval_margin.png"), dpi=150)

    # per-scenario: worst true slowdown for each setting
    keys = [("fixed", i, m) for i in intervals for m in margins] + [("adaptive",), ("oracle",)]
    labels = [f"{k[1]:g}s/{k[2]:g}pp" if k[0] == "fixed" else k[0] for k in keys]
    M = np.full((len(scens), len(keys)), np.nan)
    for a, s in enumerate(scens):
        for b, k in enumerate(keys):
            rs = [r for r in rows if r["scenario"] == s and r["policy"] == k[0]
                  and (k[0] != "fixed" or (float(r["interval"]) == k[1] and float(r["margin"]) == k[2]))]
            if rs:
                M[a, b] = float(rs[0]["max_true_slowdown_pct"])
    fig, ax = plt.subplots(figsize=(15, 0.5 * len(scens) + 2))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=max(10, np.nanmax(M)), aspect="auto")
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            if not np.isnan(M[a, b]):
                ax.text(b, a, f"{M[a, b]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if M[a, b] > 8 else "black")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(scens)))
    ax.set_yticklabels(scens, fontsize=9)
    ax.set_title("worst true slowdown during the run (%), budget 5 %")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "sweep_per_scenario.png"), dpi=150)
    print("figures in", fig_dir)


if __name__ == "__main__":
    main()
