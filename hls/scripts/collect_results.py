"""Collect synthesis / co-simulation numbers of every stage into results/results.csv.

Reads D:/eecs298_build/<stage>/sol/syn/report/csynth.xml (latency, interval, clock, resources)
and, if present, the co-simulation report (measured latency in cycles).

Usage:  python hls/scripts/collect_results.py [build_dir]
"""

import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("D:/eecs298_build")
OUT = ROOT / "results" / "results.csv"

# KR260 / K26 (xck26-sfvc784-2LV-c) available resources, for utilization percentages
AVAIL = {"BRAM_18K": 288, "DSP": 1248, "FF": 234240, "LUT": 117120, "URAM": 64}


def text(node, path, default=""):
    n = node.find(path)
    return n.text.strip() if n is not None and n.text else default


def parse_csynth(xml_path):
    r = ET.parse(xml_path).getroot()
    row = {
        "target_clock_ns": text(r, "UserAssignments/TargetClockPeriod"),
        "est_clock_ns": text(r, "PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"),
        "latency_cycles_best": text(r, "PerformanceEstimates/SummaryOfOverallLatency/Best-caseLatency"),
        "latency_cycles_worst": text(r, "PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"),
        "interval_min": text(r, "PerformanceEstimates/SummaryOfOverallLatency/Interval-min"),
        "interval_max": text(r, "PerformanceEstimates/SummaryOfOverallLatency/Interval-max"),
    }
    for res in AVAIL:
        row[res] = text(r, f"AreaEstimates/Resources/{res}", "0")
    return row


def parse_cosim(stage_dir):
    rpt = next(iter(list(stage_dir.glob("hls/sim/report/*cosim.rpt")) + list(stage_dir.glob("sol/sim/report/*cosim.rpt"))), None)
    if rpt is None:
        return {}
    for line in rpt.read_text(errors="ignore").splitlines():
        # | Verilog| Pass| min| avg| max| ...
        m = re.match(r"\|\s*Verilog\|\s*(\w+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", line)
        if m:
            row = {"cosim_status": m.group(1), "cosim_latency_min": m.group(2),
                   "cosim_latency_avg": m.group(3), "cosim_latency_max": m.group(4)}
            # followed by | interval min| avg| max| (NA with a single transaction)
            iv = re.match(r"\|\s*Verilog\|(?:[^|]*\|){4}\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", line)
            if iv:
                row["cosim_interval_avg"] = iv.group(2)
                # steady state: with dataflow the first images start early into empty FIFOs,
                # so the max start-to-start interval is the sustained one
                row["cosim_interval_max"] = iv.group(3)
            return row
    return {}


def parse_csim_log(stage):
    log = BUILD / f"{stage}.log"
    if not log.exists():
        return {}
    raw = log.read_bytes()
    # Windows PowerShell's Tee-Object writes UTF-16 with a BOM
    t = raw.decode("utf-16", errors="ignore") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="ignore")
    m = re.findall(r"accuracy: dut ([\d.]+)%", t)
    n = re.findall(r"=== .*?: (\d+) images", t)
    res = re.findall(r"RESULT: (PASS|FAIL)", t)
    return {"csim_images": n[0] if n else "", "csim_accuracy_pct": m[0] if m else "",
            "csim_result": res[0] if res else ""}


def main():
    rows = []
    for stage_dir in sorted(p for p in BUILD.iterdir() if p.is_dir()):
        # unified component layout (hls/) or classic solution layout (sol/)
        xml = next((p for p in (stage_dir / "hls" / "syn" / "report" / "csynth.xml",
                                stage_dir / "sol" / "syn" / "report" / "csynth.xml") if p.exists()), None)
        if xml is None:
            continue
        row = {"stage": stage_dir.name}
        row.update(parse_csim_log(stage_dir.name))
        row.update(parse_csynth(xml))
        row.update(parse_cosim(stage_dir))
        try:
            # single-image latency: the min over co-simulated images (equal to avg without dataflow;
            # with dataflow later images also wait behind earlier ones, which inflates avg/max)
            cyc = float(row.get("cosim_latency_min") or row["latency_cycles_worst"])
            # at the target clock (what the design is built for) and at the estimated fmax
            row["latency_us"] = f"{cyc * float(row['target_clock_ns']) / 1000:.2f}"
            row["latency_us_at_est_fmax"] = f"{cyc * float(row['est_clock_ns']) / 1000:.2f}"
            # throughput from the measured start-to-start interval (lower than 1/latency only with dataflow)
            ivl = float(row.get("cosim_interval_max") or row.get("interval_max") or cyc)
            row["fps_target_clock"] = f"{1e9 / (ivl * float(row['target_clock_ns'])):.1f}"
        except (ValueError, KeyError):
            row["latency_us"] = ""
        for res, avail in AVAIL.items():
            row[f"{res}_pct"] = f"{100 * float(row[res] or 0) / avail:.1f}"
        rows.append(row)
    if not rows:
        print(f"no synthesized stages found under {BUILD}")
        return
    OUT.parent.mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")
    for r in rows:
        print(f"  {r['stage']:<10} lat {r.get('latency_cycles_worst', '?'):>9} cyc = {r.get('latency_us', '?'):>9} us  "
              f"est clk {r.get('est_clock_ns', '?')} ns  DSP {r['DSP']:>4}  BRAM {r['BRAM_18K']:>4}  "
              f"LUT {r['LUT']:>6}  FF {r['FF']:>6}  acc {r.get('csim_accuracy_pct', '?')}% {r.get('csim_result', '')}")


if __name__ == "__main__":
    main()
