#!/usr/bin/env python3
# Node Zero -- Milestone 1: baseline GPU health check.
# Reads GPU health telemetry, checks it against acceptance thresholds,
# and prints a CERTIFIED / CERTIFIED WITH WARNINGS / QUARANTINED verdict.
# Run with:  python3 node_zero_healthcheck.py

import subprocess
import json
import sys
from datetime import datetime, timezone

# Full set of health fields we want.
FULL_FIELDS = [
    "index", "name", "driver_version",
    "memory.total", "memory.used",
    "temperature.gpu", "power.draw", "power.limit",
    "pcie.link.gen.current", "pcie.link.width.current",
    "ecc.errors.uncorrected.volatile.total",
]

# Minimal set that every GPU/driver supports (used if the full query fails).
MIN_FIELDS = ["index", "name", "driver_version", "memory.total",
              "memory.used", "temperature.gpu"]

NA = ("[N/A]", "[Not Supported]", "N/A", "")


def query(fields):
    cmd = ["nvidia-smi", "--query-gpu=" + ",".join(fields),
           "--format=csv,noheader,nounits"]
    out = subprocess.check_output(cmd, text=True).strip()
    gpus = []
    for line in out.splitlines():
        values = [v.strip() for v in line.split(",")]
        gpus.append(dict(zip(fields, values)))
    return gpus


def get_gpus():
    # Try the full field set; if the driver rejects any field, fall back.
    try:
        return query(FULL_FIELDS)
    except subprocess.CalledProcessError:
        print("(note: full query failed, using minimal field set)")
        return query(MIN_FIELDS)


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def check_gpu(g):
    checks = []

    def add(status, name, detail):
        checks.append({"status": status, "check": name, "detail": detail})

    # Temperature at idle
    temp = num(g.get("temperature.gpu"))
    if temp is None:
        add("WARN", "temperature", "unreadable")
    elif temp >= 70:
        add("FAIL", "temperature", f"{int(temp)}C at idle (too hot)")
    elif temp >= 50:
        add("WARN", "temperature", f"{int(temp)}C at idle")
    else:
        add("OK", "temperature", f"{int(temp)}C")

    # VRAM clean (should be near-empty on a fresh node)
    total = num(g.get("memory.total"))
    used = num(g.get("memory.used"))
    if total and used is not None:
        note = "  <- may not be clean" if used > total * 0.05 else ""
        status = "WARN" if note else "OK"
        add(status, "vram", f"{int(used)}/{int(total)} MiB used{note}")
    else:
        add("WARN", "vram", "unreadable")

    # PCIe link (only if the field was present)
    if "pcie.link.gen.current" in g:
        gen = num(g.get("pcie.link.gen.current"))
        width = num(g.get("pcie.link.width.current"))
        if gen and width:
            degraded = gen < 3 or width < 8
            add("WARN" if degraded else "OK", "pcie_link",
                f"Gen{int(gen)} x{int(width)}")
        else:
            add("WARN", "pcie_link", "unreadable")

    # ECC uncorrected errors (a hard fail if any are present)
    if "ecc.errors.uncorrected.volatile.total" in g:
        ecc = g["ecc.errors.uncorrected.volatile.total"]
        n = num(ecc)
        if ecc in NA:
            add("INFO", "ecc", "not reported (consumer card)")
        elif n and n > 0:
            add("FAIL", "ecc", f"{int(n)} uncorrected errors")
        else:
            add("OK", "ecc", "0 uncorrected errors")

    return checks


def verdict(checks):
    statuses = [c["status"] for c in checks]
    if "FAIL" in statuses:
        return "QUARANTINED"
    if "WARN" in statuses:
        return "CERTIFIED WITH WARNINGS"
    return "CERTIFIED"


def main():
    try:
        gpus = get_gpus()
    except FileNotFoundError:
        print("ERROR: nvidia-smi not found -- this pod has no GPU driver.")
        print("Check you deployed a RunPod PyTorch (GPU) template.")
        sys.exit(1)

    report = {"time": datetime.now(timezone.utc).isoformat(),
              "gpu_count": len(gpus), "gpus": []}
    node = "CERTIFIED"

    print("=" * 56)
    print(" NODE ZERO -- Milestone 1: Baseline Health Check")
    print("=" * 56)
    print(f" Time: {report['time']}")
    print(f" GPUs found: {len(gpus)}")

    for g in gpus:
        checks = check_gpu(g)
        v = verdict(checks)
        print("-" * 56)
        print(f" GPU {g.get('index')}: {g.get('name')}  ->  {v}")
        print(f" Driver: {g.get('driver_version')}")
        for c in checks:
            print(f"   [{c['status']:<4}] {c['check']:<12} {c['detail']}")

        report["gpus"].append(
            {"index": g.get("index"), "name": g.get("name"),
             "verdict": v, "checks": checks, "raw": g})
        if v == "QUARANTINED":
            node = "QUARANTINED"
        elif v == "CERTIFIED WITH WARNINGS" and node != "QUARANTINED":
            node = "CERTIFIED WITH WARNINGS"

    report["node_verdict"] = node
    print("=" * 56)
    print(f" NODE VERDICT: {node}")
    print("=" * 56)

    with open("node_zero_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(" Report saved to node_zero_report.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nSomething went wrong. Copy the two lines below and send them:")
        print(f"  {type(e).__name__}: {e}")
        sys.exit(1)
