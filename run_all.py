#!/usr/bin/env python3
# Node Zero -- run the full acceptance suite in order.
#
# Runs Milestone 1 (health) and 2 (stress) on any GPU pod, and
# Milestone 3 (NCCL fabric) automatically when 2+ GPUs are present.
# Prints a combined suite summary at the end.
#
#   python3 run_all.py

import subprocess
import sys
import os
import json

SCRIPTS = [
    ("Milestone 1: health", "01_healthcheck.py", "node_zero_report.json"),
    ("Milestone 2: stress", "02_stress.py", "node_zero_m2_report.json"),
    ("Milestone 3: fabric", "03_nccl_fabric.py", "node_zero_m3_report.json"),
]


def gpu_count():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True)
        return len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        return 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    n = gpu_count()
    print(f"Node Zero acceptance suite -- {n} GPU(s) detected\n")

    summary = {}
    for label, script, report in SCRIPTS:
        if script.startswith("03") and n < 2:
            print(f"== SKIP {label}: needs 2+ GPUs ==\n")
            continue
        print(f"== {label} ==")
        subprocess.call([sys.executable, os.path.join(here, script)])
        rpath = os.path.join(os.getcwd(), report)
        if os.path.exists(rpath):
            with open(rpath) as f:
                data = json.load(f)
            summary[label] = data.get("node_verdict") or data.get("verdict")
        print()

    print("=" * 50)
    print(" SUITE SUMMARY")
    for k, v in summary.items():
        print(f"   {k:<24} {v}")
    print("=" * 50)


if __name__ == "__main__":
    main()
