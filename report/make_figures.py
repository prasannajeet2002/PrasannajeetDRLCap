"""Block diagrams for the report and copies of the result charts.

  python make_figures.py      (writes figures/*.pdf and figures/*.png)
"""
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
ROOT = os.path.join(HERE, "..")
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif"]

BLUE, ORANGE, GREEN, GREY = "#E8EEF7", "#FBEDE6", "#E9F3EC", "#F2F2F2"
EDGE = "#3A4458"


def box(ax, x, y, w, h, text, fc=BLUE, fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=EDGE, lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#111",
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p, q, text=None, rad=0.0, off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.1, color=EDGE,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="center",
                fontsize=9.5, color="#333", style="italic")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def drlcap_loop():
    fig, ax = canvas(9.6, 3.6)
    box(ax, 1.7, 2.7, 2.6, 1.0, "NVML sample (300 ms)\nutil, mem util, power,\nclock, temperature", BLUE, fs=10)
    box(ax, 5.0, 2.7, 2.2, 1.0, "DDQN agent\nQ-value per cap", ORANGE)
    box(ax, 8.3, 2.7, 2.2, 1.0, "Reward (Alg. 1)\nprioritised replay\nnetwork update", ORANGE, fs=10)
    box(ax, 5.0, 0.7, 2.2, 0.9, "Apply cap\n(nvidia-smi -lgc)", GREEN)
    box(ax, 1.7, 0.7, 2.6, 0.9, "GPU running\nthe program", GREY)
    arrow(ax, (3.0, 2.7), (3.9, 2.7), "state s")
    arrow(ax, (5.0, 2.2), (5.0, 1.15), "action a", off=(0.5, 0))
    arrow(ax, (3.9, 0.7), (3.0, 0.7), "new cap", off=(0, 0.15))
    arrow(ax, (1.7, 1.15), (1.7, 2.2), "observe", off=(0.45, 0))
    arrow(ax, (6.1, 2.9), (7.2, 2.9), "(s, a, s')", off=(0, 0.15))
    arrow(ax, (7.2, 2.5), (6.1, 2.5), "update", off=(0, -0.15))
    save(fig, "drlcap_loop")


def proposed():
    fig, ax = canvas(10, 4.6)
    box(ax, 1.3, 3.6, 2.1, 0.9, "Trained DRLCap\nagent (unchanged)", ORANGE)
    box(ax, 1.3, 1.2, 2.1, 0.9, "Raw NVML sample\n(every 300 ms)", BLUE)
    box(ax, 4.3, 2.0, 2.3, 0.9, "Speed model\nslowdown so far", GREEN)
    box(ax, 4.3, 0.6, 2.3, 0.9, "Thermal model\nT in 10 s per cap", GREEN)
    box(ax, 6.0, 3.6, 2.6, 1.2, "Budget shield\nremove caps with\npredicted slowdown > δ−m\nor temperature > T_max−1", "#FFF6DA", fs=10, bold=False)
    box(ax, 8.7, 3.6, 2.0, 0.9, "Movement limiter\n≤ 4 levels / step", GREY)
    box(ax, 8.7, 1.4, 2.0, 0.9, "GPU\n(frequency cap)", GREY)
    arrow(ax, (2.35, 3.6), (4.7, 3.6), "Q-values / choice")
    arrow(ax, (2.35, 1.35), (3.15, 1.9))
    arrow(ax, (2.35, 1.05), (3.15, 0.7))
    arrow(ax, (4.6, 2.45), (5.5, 3.0))
    arrow(ax, (5.45, 0.75), (6.8, 3.0))
    arrow(ax, (7.3, 3.6), (7.7, 3.6))
    arrow(ax, (8.7, 3.15), (8.7, 1.85), "allowed cap", off=(0.6, 0))
    arrow(ax, (7.7, 1.25), (2.35, 1.25), None)
    ax.text(5.0, 1.38, "", fontsize=9)
    save(fig, "proposed_architecture")


def workflow():
    fig, ax = canvas(12.4, 2.0)
    steps = [("Implement\nDRLCap", ORANGE), ("Evaluate on\n10 unseen programs", BLUE),
             ("Observe slowdown\n& thermal effects", BLUE), ("Problem\nstatement", "#FFF6DA"),
             ("Estimator +\nbudget shield", GREEN), ("Limiter +\ntemperature limit", GREEN)]
    for i, (t, c) in enumerate(steps):
        x = 1.0 + i * 2.06
        box(ax, x, 1.0, 1.8, 0.95, t, c, fs=9)
        if i:
            arrow(ax, (x - 2.06 + 0.9, 1.0), (x - 0.9, 1.0))
    save(fig, "workflow")


def speed_model():
    fig, ax = canvas(9, 2.6)
    box(ax, 1.4, 1.3, 2.4, 1.0, "One 300 ms interval\nat clock f", GREY)
    box(ax, 4.6, 1.9, 2.8, 0.75, "clock-bound share b\n= util·(1 − 0.9·mem)", ORANGE, fs=10)
    box(ax, 4.6, 0.7, 2.8, 0.75, "rest (1 − b): memory,\nidle, host — not slowed", BLUE, fs=10)
    box(ax, 7.8, 1.3, 2.2, 1.0, "speed s =\n1 / (b·f₀/f + 1 − b)", GREEN, fs=11)
    arrow(ax, (2.6, 1.5), (3.2, 1.9))
    arrow(ax, (2.6, 1.1), (3.2, 0.7))
    arrow(ax, (6.0, 1.9), (6.7, 1.45))
    arrow(ax, (6.0, 0.7), (6.7, 1.15))
    save(fig, "speed_model")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    drlcap_loop()
    proposed()
    workflow()
    speed_model()
    copies = {
        "summary.png": "thermal_study/figures_final/nocoord/summary.png",
        "edp_per_program.png": "thermal_study/figures_final/nocoord/edp_per_program.png",
        "slowdown_per_program.png": "thermal_study/figures_final/nocoord/slowdown_per_program.png",
        "wear_ratio.png": "thermal_study/figures_final/nocoord/wear_ratio.png",
        "thermal_limit.png": "thermal_study/figures_final/nocoord/thermal_limit.png",
        "leak_power_temp.png": "thermal_study/results/both_20261121_112214/leak_power_temp.png",
        "estimator_scatter.png": "budget_study/figures/estimator_scatter.png",
        "shield_slowdown.png": "budget_study/figures/shield2_slowdown.png",
    }
    for dst, src in copies.items():
        shutil.copy(os.path.join(ROOT, src), os.path.join(FIG, dst))
    print(sorted(os.listdir(FIG)))
