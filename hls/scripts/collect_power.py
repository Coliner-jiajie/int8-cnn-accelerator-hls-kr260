"""Collect the post-implementation reports written by vivado_power.tcl into results/fpga_impl.csv.

Reads <BUILD>/power/<stage>/{utilization,timing,power}.rpt for every stage that has them.
Usage: python hls/scripts/collect_power.py [BUILD_DIR]   (default D:/eecs298_build)
"""

import csv
import re
import sys
from pathlib import Path

BUILD = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/eecs298_build")
OUT = Path(__file__).resolve().parents[2] / "results" / "fpga_impl.csv"


def table_value(text, label, col=2):
    """Value in column `col` (1-based after the label) of the first '| label | v1 | v2 |' row."""
    m = re.search(r"^\|\s*" + re.escape(label) + r"\s*\|([^\n]*)$", text, re.M)
    if not m:
        return None
    cells = [c.strip() for c in m.group(1).split("|")]
    try:
        return float(cells[col - 1])
    except (ValueError, IndexError):
        return None


def parse(stage_dir):
    util = (stage_dir / "utilization.rpt").read_text(errors="ignore")
    tim = (stage_dir / "timing.rpt").read_text(errors="ignore")
    pwr = (stage_dir / "power.rpt").read_text(errors="ignore")
    row = {
        "lut": table_value(util, "CLB LUTs", 1),
        "ff": table_value(util, "CLB Registers", 1),
        "dsp": table_value(util, "DSPs", 1),
        "bram_tiles": table_value(util, "Block RAM Tile", 1),
        "lut_pct": table_value(util, "CLB LUTs", 5),
        "dsp_pct": table_value(util, "DSPs", 5),
    }
    # first numeric row after the "Design Timing Summary" header: WNS TNS ... WHS ...
    m = re.search(r"Design Timing Summary.*?-{5,}\s+-{5,}[^\n]*\n\s*([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+([-\d.]+)", tim, re.S)
    row["wns_ns"] = float(m.group(1)) if m else None
    row["failing_endpoints"] = int(m.group(3)) if m else None
    row["power_total_w"] = table_value(pwr, "Total On-Chip Power (W)", 1)
    row["power_dynamic_w"] = table_value(pwr, "Dynamic (W)", 1)
    row["power_static_w"] = table_value(pwr, "Device Static (W)", 1)
    return row


rows = []
for d in sorted((BUILD / "power").glob("*")):
    if (d / "power.rpt").exists() and (d / "timing.rpt").exists() and (d / "utilization.rpt").exists():
        r = parse(d)
        r["stage"] = d.name
        rows.append(r)
        print(r)

keys = ["stage", "lut", "lut_pct", "ff", "dsp", "dsp_pct", "bram_tiles", "wns_ns", "failing_endpoints",
        "power_total_w", "power_dynamic_w", "power_static_w"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {OUT}")
