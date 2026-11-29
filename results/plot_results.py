"""Ablation figures for the report / slides, from results/results.csv.

Writes results/ablation_latency.png and results/ablation_resources.png.
Usage: python results/plot_results.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ORDER = ["s0_fp32", "s1_int8", "s2_opt", "s2b_par", "s2c_par", "s2d_dse", "s3_pack", "s4_flow", "s4b_flow"]
LABEL = {
    "s0_fp32": "S0  FP32 naive",
    "s1_int8": "S1  INT8 naive",
    "s2_opt": "S2  line buffer + II=1",
    "s2b_par": "S2b  + PO 4/2/1",
    "s2c_par": "S2c  + PO 8/4/2",
    "s2d_dse": "S2d  + PO 16/4/2 (S5 pick)",
    "s3_pack": "S3  S2d + DSP packing",
    "s4_flow": "S4  S2d + dataflow",
    "s4b_flow": "S4b  dataflow, PO 8/4/2",
}

# reference palette (light): one series per panel -> slot 1
BLUE = "#2a78d6"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load():
    rows = {r["stage"]: r for r in csv.DictReader(open(HERE / "results.csv"))}
    return [rows[s] for s in ORDER if s in rows]


def style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def latency(rows, out="ablation_latency.png", figsize=None):
    names = [LABEL[r["stage"]] for r in rows][::-1]
    us = [float(r["latency_us"]) for r in rows][::-1]
    cyc = [float(r.get("cosim_latency_min") or r["latency_cycles_worst"]) for r in rows][::-1]
    base = cyc[-1]  # speedups from unrounded cycle counts
    fig, ax = plt.subplots(figsize=figsize or (7.5, 0.55 * len(rows) + 1.2))
    ax.barh(names, us, color=BLUE, height=0.6)
    ax.set_xscale("log")
    for y, v in enumerate(us):
        txt = f"{v / 1000:.1f} ms" if v >= 1000 else f"{v:.0f} µs"
        ax.text(v * 1.15, y, f"{txt}   ({base / cyc[y]:,.0f}×)", va="center", color=INK, fontsize=9)
    ax.set_xlim(left=10, right=max(us) * 30)
    ax.set_xlabel("Latency per image at 200 MHz (log scale)")
    measured = [bool(r.get("cosim_latency_avg")) for r in rows]
    src = ("C/RTL co-simulation" if all(measured) else
           "C/RTL co-simulation; S0 = synthesis estimate" if all(measured[1:]) else
           "co-simulation where available, else synthesis estimate" if any(measured) else "C synthesis estimate")
    ax.set_title(f"Latency by optimization stage ({src})", loc="left", color=INK, fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(HERE / out, dpi=200)
    print(f"wrote {HERE / out}")


def throughput(rows):
    """Sustained images/s from the steady-state start-to-start interval (only S4 differs from 1/latency)."""
    rows = [r for r in rows if r["stage"].startswith(("s2d", "s3", "s4"))]
    names = [LABEL[r["stage"]] for r in rows][::-1]
    fps = [float(r["fps_target_clock"]) / 1000 for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rows) + 1.2))
    ax.barh(names, fps, color=BLUE, height=0.6)
    for y, v in enumerate(fps):
        ax.text(v + 1, y, f"{v:.1f}k img/s", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, max(fps) * 1.25)
    ax.set_xlabel("Sustained throughput at 200 MHz (thousand images/s, co-simulation interval)")
    ax.set_title("Throughput: dataflow overlaps layers and images", loc="left", color=INK, fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(HERE / "ablation_throughput.png", dpi=200)
    print(f"wrote {HERE / 'ablation_throughput.png'}")


def resources(rows):
    names = [LABEL[r["stage"]] for r in rows][::-1]
    panels = [("DSP", "DSP"), ("LUT", "LUT"), ("BRAM_18K", "BRAM (18K)"), ("FF", "FF")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.5 * len(rows) + 1.4), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        pct = [float(r[f"{key}_pct"]) for r in rows][::-1]
        raw = [int(float(r[key])) for r in rows][::-1]
        ax.barh(names, pct, color=BLUE, height=0.6)
        for y, (p, n) in enumerate(zip(pct, raw)):
            ax.text(p + 1.5, y, f"{n:,}", va="center", color=INK, fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("% of KR260 (K26)")
        style(ax)
    fig.suptitle("Resource usage by stage (C synthesis estimate)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "ablation_resources.png", dpi=200)
    print(f"wrote {HERE / 'ablation_resources.png'}")


if __name__ == "__main__":
    rows = load()
    latency(rows)
    latency(rows, "slide_latency.png", figsize=(10, 6))  # 5:3 frame on the slides
    throughput(rows)
    resources(rows)
