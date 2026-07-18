#!/usr/bin/env python3
# Node Zero -- Milestone 2: stress + burn-in with live telemetry.
#
# Pegs the GPU at ~100% with sustained matrix multiplies, samples
# temperature / power / clocks while it runs, checks for thermal
# throttling and compute errors, and prints a verdict.
#
# Run with:  python3 node_zero_stress.py
# Optional:  python3 node_zero_stress.py 180     (stress for 180 seconds)

import subprocess
import json
import sys
import time
from datetime import datetime, timezone

# ---- Settings (safe to edit) ----
DURATION_SECONDS = 120     # how long to stress the GPU
MATRIX_SIZE = 8192         # NxN fp32 matrices multiplied under load (~256 MiB each)

# ---- Thresholds (single GPU, under sustained load) ----
TEMP_WARN_C = 84           # hot but usually fine under load
TEMP_FAIL_C = 90           # thermal danger zone -> quarantine
THROTTLE_CLOCK_DROP = 0.95 # late clocks below 95% of early clocks = throttling
MIN_UTIL = 80              # if we never cross this, we didn't really stress it

SAMPLE_FIELDS = ["temperature.gpu", "power.draw", "power.limit",
                 "clocks.sm", "clocks.max.sm", "utilization.gpu"]


def num(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def fmt(x):
    return "n/a" if x is None else str(int(x))


def sample():
    cmd = ["nvidia-smi", "--query-gpu=" + ",".join(SAMPLE_FIELDS),
           "--format=csv,noheader,nounits", "--id=0"]
    line = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    vals = [v.strip() for v in line.split(",")]
    return {k: num(v) for k, v in zip(SAMPLE_FIELDS, vals)}


def analyze(samples, mismatches, duration):
    """Pure analysis of collected telemetry -> (summary, checks, verdict)."""
    temps = [s["temperature.gpu"] for s in samples if s["temperature.gpu"] is not None]
    powers = [s["power.draw"] for s in samples if s["power.draw"] is not None]
    clocks = [s["clocks.sm"] for s in samples if s["clocks.sm"] is not None]
    utils = [s["utilization.gpu"] for s in samples if s["utilization.gpu"] is not None]
    limit = next((s["power.limit"] for s in samples if s["power.limit"] is not None), None)

    peak_temp = max(temps) if temps else None
    peak_power = max(powers) if powers else None
    peak_util = max(utils) if utils else None

    # Throttle detection: compare early vs late SM clocks under load.
    throttle = None
    if len(clocks) >= 6:
        third = len(clocks) // 3
        early = sorted(clocks[:third])[third // 2]
        late = sorted(clocks[-third:])[third // 2]
        throttle = {"early_mhz": early, "late_mhz": late,
                    "dropped": late < early * THROTTLE_CLOCK_DROP}

    summary = {
        "duration_s": duration,
        "samples": len(samples),
        "peak_temp_c": peak_temp,
        "peak_power_w": peak_power,
        "power_limit_w": limit,
        "peak_util_pct": peak_util,
        "throttle": throttle,
        "compute_mismatches": mismatches,
    }

    checks = []

    def add(status, name, detail):
        checks.append({"status": status, "check": name, "detail": detail})

    # Did we actually stress it?
    if peak_util is None or peak_util < MIN_UTIL:
        add("WARN", "load_reached", f"peak util {fmt(peak_util)}% (expected ~100%)")
    else:
        add("OK", "load_reached", f"peak util {fmt(peak_util)}%")

    # Peak temperature under load
    if peak_temp is None:
        add("WARN", "peak_temp", "unreadable")
    elif peak_temp >= TEMP_FAIL_C:
        add("FAIL", "peak_temp", f"{int(peak_temp)}C (danger zone)")
    elif peak_temp >= TEMP_WARN_C:
        add("WARN", "peak_temp", f"{int(peak_temp)}C (hot)")
    else:
        add("OK", "peak_temp", f"{int(peak_temp)}C")

    # Thermal throttling
    if throttle is None:
        add("INFO", "throttling", "not enough samples to assess")
    elif throttle["dropped"]:
        add("WARN", "throttling",
            f"clocks fell {throttle['early_mhz']:.0f}->{throttle['late_mhz']:.0f} MHz under heat")
    else:
        add("OK", "throttling",
            f"clocks held {throttle['early_mhz']:.0f}->{throttle['late_mhz']:.0f} MHz")

    # Power headroom
    if peak_power is not None and limit:
        add("INFO", "power", f"peaked {int(peak_power)}/{int(limit)} W")

    # Compute correctness canary
    if mismatches > 0:
        add("FAIL", "compute", f"{mismatches} incorrect results under load (possible fault)")
    else:
        add("OK", "compute", "no compute errors detected")

    statuses = [c["status"] for c in checks]
    if "FAIL" in statuses:
        verdict = "QUARANTINED"
    elif "WARN" in statuses:
        verdict = "CERTIFIED WITH WARNINGS"
    else:
        verdict = "CERTIFIED"

    return summary, checks, verdict


def main():
    duration = DURATION_SECONDS
    if len(sys.argv) > 1:
        try:
            duration = int(sys.argv[1])
        except ValueError:
            pass

    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch not found. Use a RunPod PyTorch template,")
        print("or install it with:  pip install torch")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("ERROR: no CUDA GPU visible to PyTorch. Is this a GPU pod?")
        sys.exit(1)

    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)

    print("=" * 60)
    print(" NODE ZERO -- Milestone 2: Stress + Burn-in")
    print("=" * 60)
    print(f" GPU      : {name}")
    print(f" Duration : {duration}s     Load: {MATRIX_SIZE}x{MATRIX_SIZE} fp32 matmul")
    print(" Stressing the GPU -- watch temp climb and clocks respond:")
    print("-" * 60)
    print(f" {'t(s)':>5} {'temp':>5} {'power':>7} {'sm_clk':>7} {'util':>5}")

    a = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=dev)
    b = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=dev)
    c = torch.empty(MATRIX_SIZE, MATRIX_SIZE, device=dev)

    # Fixed reference product for the correctness canary.
    ref = a @ b
    torch.cuda.synchronize()

    # Calibrate how many matmuls make ~2 seconds of work per sample.
    torch.matmul(a, b, out=c)
    torch.cuda.synchronize()
    t0 = time.time()
    torch.matmul(a, b, out=c)
    torch.cuda.synchronize()
    per = max(time.time() - t0, 1e-4)
    iters = max(1, int(2.0 / per))

    samples = []
    mismatches = 0
    start = time.time()
    while time.time() - start < duration:
        for _ in range(iters):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize()

        # correctness canary: compare against the fixed reference
        if not torch.allclose(c, ref, rtol=1e-3, atol=1e-3):
            mismatches += 1

        s = sample()
        s["t"] = round(time.time() - start, 1)
        samples.append(s)
        print(f" {s['t']:>5} {fmt(s['temperature.gpu']):>5} "
              f"{fmt(s['power.draw']):>7} {fmt(s['clocks.sm']):>7} "
              f"{fmt(s['utilization.gpu']):>5}")

    summary, checks, verdict = analyze(samples, mismatches, duration)

    print("-" * 60)
    for ch in checks:
        print(f"   [{ch['status']:<4}] {ch['check']:<14} {ch['detail']}")
    print("=" * 60)
    print(f" NODE VERDICT (under load): {verdict}")
    print("=" * 60)

    report = {
        "harness": "node-zero", "milestone": "2-stress-burnin",
        "time": datetime.now(timezone.utc).isoformat(),
        "gpu": name, "verdict": verdict,
        "summary": summary, "checks": checks, "timeline": samples,
    }
    with open("node_zero_m2_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(" Full report + telemetry timeline saved to node_zero_m2_report.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nSomething went wrong. Copy the two lines below and send them:")
        print(f"  {type(e).__name__}: {e}")
        sys.exit(1)
