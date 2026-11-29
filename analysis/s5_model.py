"""S5: analytical latency / resource model for the S2-family kernel, and model-guided DSE.

Kernel family (hls/common/cnn_par.h): per conv layer l with output parallelism PO_l,
    cycles_l = (W_l+2)*CI_l             line-buffer init loop
             + (H_l+2)*(W_l+2)*CO_l/PO_l main pipelined loop, II=1
    total    = sum_l cycles_l + FC_IN + C0      (FC: one input per cycle; C0 = pipeline fill etc.)
C0 is the only latency parameter; it is calibrated on S2 alone.

Resources are modeled as linear in the number of parallel 8x8 multipliers
    MACs = sum_l PO_l * CI_l * 9
    R    = a_R * MACs + b_R      for R in DSP, LUT, FF
fit on S2 and S2c only; S2b (and the DSE pick, once synthesized) are held-out predictions.

Outputs (results/):
    s5_model_vs_measured.csv, s5_dse_all.csv
    s5_model_vs_measured.png, s5_dse.png
Usage: python analysis/s5_model.py
"""

import csv
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

LAYERS = [  # (CI, CO, H, W)
    (3, 16, 32, 32),
    (16, 32, 16, 16),
    (32, 32, 8, 8),
]
FC_IN = 512
AVAIL = {"DSP": 1248, "LUT": 117120, "FF": 234240}
BUDGET = 0.80  # use at most 80% of DSP and LUT (leave room for place & route / the rest of a system)

DESIGNS = {  # stage -> PO per layer
    "s2_opt": (1, 1, 1),
    "s2b_par": (4, 2, 1),
    "s2c_par": (8, 4, 2),
    "s2d_dse": None,  # filled in from the DSE pick
}
CALIB = ["s2_opt", "s2c_par"]
SHORT = {"s2_opt": "S2", "s2b_par": "S2b", "s2c_par": "S2c", "s2d_dse": "S2d"}

# reference palette (light)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
})


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def base_cycles(po):
    cyc = FC_IN
    for (ci, co, h, w), p in zip(LAYERS, po):
        cyc += (w + 2) * ci + (h + 2) * (w + 2) * co // p
    return cyc


def macs(po):
    return sum(p * ci * 9 for (ci, co, h, w), p in zip(LAYERS, po))


def load_measured():
    rows = {r["stage"]: r for r in csv.DictReader(open(RES / "results.csv"))}
    out = {}
    for s, r in rows.items():
        if s in DESIGNS:
            cyc = r.get("cosim_latency_avg") or r["latency_cycles_worst"]
            out[s] = {"cycles": int(float(cyc)), "measured_by": "cosim" if r.get("cosim_latency_avg") else "csynth",
                      **{k: int(float(r[k])) for k in AVAIL}}
    return out


def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return a, my - a * mx


class Model:
    def __init__(self, meas):
        s2 = meas["s2_opt"]
        self.c0 = s2["cycles"] - base_cycles(DESIGNS["s2_opt"])
        self.res = {k: fit_line([macs(DESIGNS[s]) for s in CALIB], [meas[s][k] for s in CALIB]) for k in AVAIL}

    def predict(self, po):
        m = macs(po)
        p = {"cycles": base_cycles(po) + self.c0, "MACs": m}
        for k, (a, b) in self.res.items():
            p[k] = a * m + b
        return p

    def feasible(self, p):
        return p["DSP"] <= BUDGET * AVAIL["DSP"] and p["LUT"] <= BUDGET * AVAIL["LUT"]


def dse(model):
    allp = []
    for po in itertools.product(*(divisors(co) for _, co, _, _ in LAYERS)):
        p = model.predict(po)
        p["PO"] = po
        p["feasible"] = model.feasible(p)
        allp.append(p)
    # Pareto front: latency vs DSP
    pareto = []
    for p in sorted(allp, key=lambda q: (q["DSP"], q["cycles"])):
        if not pareto or p["cycles"] < pareto[-1]["cycles"]:
            pareto.append(p)
    best = min((p for p in allp if p["feasible"]), key=lambda q: (q["cycles"], q["DSP"]))
    return allp, pareto, best


def main():
    meas = load_measured()
    model = Model(meas)
    print(f"latency constant C0 = {model.c0} cycles (from S2)")
    for k, (a, b) in model.res.items():
        print(f"{k:>4} = {a:8.3f} * MACs + {b:9.1f}   (fit on {', '.join(CALIB)})")

    allp, pareto, best = dse(model)
    DESIGNS["s2d_dse"] = best["PO"]
    print(f"\nDSE: {len(allp)} configs, {sum(p['feasible'] for p in allp)} within {BUDGET:.0%} DSP/LUT budget, "
          f"{len(pareto)} on the latency/DSP Pareto front")
    print(f"best feasible: PO={best['PO']}  {best['cycles']} cycles ({best['cycles'] * 5 / 1000:.1f} us @200MHz)  "
          f"MACs={best['MACs']}  DSP~{best['DSP']:.0f}  LUT~{best['LUT']:.0f}")

    with open(RES / "s5_dse_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PO1", "PO2", "PO3", "MACs", "cycles", "DSP", "LUT", "FF", "feasible", "pareto"])
        pset = {p["PO"] for p in pareto}
        for p in sorted(allp, key=lambda q: q["cycles"]):
            w.writerow([*p["PO"], p["MACs"], p["cycles"], round(p["DSP"]), round(p["LUT"]), round(p["FF"]),
                        p["feasible"], p["PO"] in pset])

    # model vs measured
    rows = []
    print(f"\n{'stage':<9} {'PO':<10} {'role':<10} " + " ".join(f"{k:>18}" for k in ["cycles", *AVAIL]))
    for s, po in DESIGNS.items():
        if s not in meas:
            continue
        p = model.predict(po)
        role = "calibration" if s in CALIB or s == "s2_opt" else "held-out"
        r = {"stage": s, "PO": "/".join(map(str, po)), "role": role, "MACs": macs(po)}
        cells = []
        for k in ["cycles", *AVAIL]:
            m, q = meas[s][k], p[k]
            err = 100 * (q - m) / m
            r[f"{k}_measured"], r[f"{k}_predicted"], r[f"{k}_err_pct"] = m, round(q), round(err, 2)
            cells.append(f"{m:>7} vs {q:>7.0f} {err:+5.1f}%")
        rows.append(r)
        print(f"{s:<9} {r['PO']:<10} {role:<10} " + " ".join(f"{c:>18}" for c in cells))
    with open(RES / "s5_model_vs_measured.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if "s2d_dse" not in meas:
        print(f"\nnext: synthesize the DSE pick as hls/s2d_dse with PO1={best['PO'][0]} PO2={best['PO'][1]} "
              f"PO3={best['PO'][2]} to validate the prediction")

    dataflow_dse(allp)
    plot_dse(allp, pareto, best, meas)
    plot_model_vs_measured(rows)


def layer_cycles(po):
    return [(w + 2) * ci + (h + 2) * (w + 2) * co // p for (ci, co, h, w), p in zip(LAYERS, po)]


DATAFLOW = {"s4_flow": (16, 4, 2), "s4b_flow": (8, 4, 2)}


def dataflow_dse(allp):
    """S4: with layers in a DATAFLOW pipeline the interval is set by the slowest layer, not the sum.

    Same resource model and budget; objective = min over feasible configs of max(layer cycles),
    ties broken by fewer multipliers.
    """
    for p in allp:
        p["interval"] = max(layer_cycles(p["PO"]))
    best = min((p for p in allp if p["feasible"]), key=lambda q: (q["interval"], q["MACs"]))
    print(f"\nDataflow DSE (objective: interval = slowest layer): best PO={best['PO']}  "
          f"interval {best['interval']} cycles  layers {layer_cycles(best['PO'])}  DSP~{best['DSP']:.0f}")
    rows = {r["stage"]: r for r in csv.DictReader(open(RES / "results.csv"))}
    out = []
    for s, po in DATAFLOW.items():
        if s not in rows:
            continue
        m = int(rows[s].get("cosim_interval_max") or rows[s]["interval_max"])
        q = max(layer_cycles(po))
        out.append({"stage": s, "PO": "/".join(map(str, po)), "interval_measured": m, "interval_predicted": q,
                    "err_pct": round(100 * (q - m) / m, 2), "DSP_measured": rows[s]["DSP"]})
        print(f"  {s:<9} PO={out[-1]['PO']:<7} interval {m} measured vs {q} predicted ({out[-1]['err_pct']:+.2f}%)")
    if out:
        with open(RES / "s5_dataflow.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


def plot_dse(allp, pareto, best, meas):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs = [100 * p["DSP"] / AVAIL["DSP"] for p in allp]
    ys = [p["cycles"] * 5 / 1000 for p in allp]
    ax.scatter(xs, ys, s=10, color=AXIS, label=f"all {len(allp)} PO configs (predicted)", zorder=2)
    ax.plot([100 * p["DSP"] / AVAIL["DSP"] for p in pareto], [p["cycles"] * 5 / 1000 for p in pareto],
            color=BLUE, linewidth=2, marker="o", markersize=4, label="predicted Pareto front", zorder=3)
    ax.axvline(100 * BUDGET, color=MUTED, linestyle="--", linewidth=1)
    ax.text(100 * BUDGET + 2, 12, f"{BUDGET:.0%} DSP budget", color=INK2, fontsize=9)
    for s, po in DESIGNS.items():
        if s in meas:
            x, y = 100 * meas[s]["DSP"] / AVAIL["DSP"], meas[s]["cycles"] * 5 / 1000
            ax.scatter([x], [y], s=70, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=4)
            ax.annotate(f"{SHORT[s]} ({'/'.join(map(str, po))})", (x, y), textcoords="offset points",
                        xytext=(8, 4), fontsize=9, color=INK)
    ax.scatter([], [], s=70, color=ORANGE, label="synthesized + co-simulated (measured)")
    if "s2d_dse" not in meas:
        x, y = 100 * best["DSP"] / AVAIL["DSP"], best["cycles"] * 5 / 1000
        ax.scatter([x], [y], s=90, facecolor="none", edgecolor=ORANGE, linewidth=2, zorder=4)
        ax.annotate(f"DSE pick ({'/'.join(map(str, best['PO']))})", (x, y), textcoords="offset points",
                    xytext=(8, -12), fontsize=9, color=INK)
    ax.set_yscale("log")
    ticks = [10, 20, 40, 80, 160]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    n_off = sum(100 * p["DSP"] / AVAIL["DSP"] > 200 for p in allp)
    ax.set_xlim(0, 200)
    ax.text(198, 10.5, f"{n_off} configs above 200% DSP not shown", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.set_xlabel("DSP utilization (% of KR260)")
    ax.set_ylabel("Latency per image, µs @ 200 MHz (log)")
    ax.set_title("Model-guided design space exploration (output-channel parallelism PO per layer)",
                 loc="left", color=INK, fontsize=11)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(RES / "s5_dse.png", dpi=200)
    print(f"wrote {RES / 's5_dse.png'}")


def plot_model_vs_measured(rows):
    metrics = [("cycles", "Latency (cycles)"), ("DSP", "DSP"), ("LUT", "LUT")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.55 * len(rows) + 1.8), sharey=True)
    names = [f"{SHORT[r['stage']]} ({r['PO']}){'  *' if r['role'] == 'held-out' else ''}"
             for r in rows][::-1]
    h = 0.36
    for ax, (k, title) in zip(axes, metrics):
        mv = [r[f"{k}_measured"] for r in rows][::-1]
        pv = [r[f"{k}_predicted"] for r in rows][::-1]
        ys = range(len(rows))
        ax.barh([y + h / 2 + 0.02 for y in ys], mv, height=h, color=BLUE, label="measured")
        ax.barh([y - h / 2 - 0.02 for y in ys], pv, height=h, color=ORANGE, label="model")
        for y, (m, p) in enumerate(zip(mv, pv)):
            ax.text(max(m, p) * 1.03, y, f"{100 * (p - m) / m:+.1f}%", va="center", fontsize=8, color=INK)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(names)
        ax.set_xlim(0, max(mv + pv) * 1.3)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, colors=INK2)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Analytical model vs synthesis/co-simulation  (* = held-out, not used for fitting)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(RES / "s5_model_vs_measured.png", dpi=200)
    print(f"wrote {RES / 's5_model_vs_measured.png'}")


if __name__ == "__main__":
    main()
