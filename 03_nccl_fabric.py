#!/usr/bin/env python3
# Node Zero -- Milestone 3: NCCL fabric validation (all-reduce).
#
# Measures the interconnect between the GPUs on this node by running
# NCCL all-reduce (the collective that sums gradients in distributed
# training) across a range of message sizes. Reports bus bandwidth,
# verifies the collective produces correct results, and emits a verdict.
#
# Needs 2+ GPUs on the node. Run with:
#     python3 node_zero_nccl.py
#
# Uses PyTorch's built-in NCCL, so nothing needs compiling.

import os
import sys
import json
import time
import subprocess
from datetime import datetime, timezone

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

# Message sizes to sweep, in bytes (256 KiB up to 256 MiB).
SIZES_BYTES = [1 << 18, 1 << 20, 1 << 22, 1 << 24, 1 << 26, 1 << 28]
WARMUP = 5
ITERS = 30
RAW_PATH = "/tmp/nz3_raw.json"


def has_nvlink():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "nvlink", "--status"],
            text=True, stderr=subprocess.STDOUT)
        return ("Link" in out) and ("GB/s" in out)
    except Exception:
        return False


def worker(rank, world):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)

    expected = float(sum(range(1, world + 1)))  # sum of (rank+1) across ranks
    results = []

    for nbytes in SIZES_BYTES:
        count = nbytes // 4  # fp32

        # ---- correctness: each rank contributes (rank+1); sum must match ----
        x = torch.full((count,), float(rank + 1), device=rank, dtype=torch.float32)
        dist.all_reduce(x)
        torch.cuda.synchronize()
        correct = bool(torch.all(x == expected).item())

        # ---- warmup ----
        y = torch.ones(count, device=rank, dtype=torch.float32)
        for _ in range(WARMUP):
            dist.all_reduce(y)
        torch.cuda.synchronize()
        dist.barrier()

        # ---- timed ----
        t0 = time.time()
        for _ in range(ITERS):
            dist.all_reduce(y)
        torch.cuda.synchronize()
        dist.barrier()
        dt = (time.time() - t0) / ITERS

        if rank == 0:
            algbw = nbytes / dt / 1e9
            busbw = algbw * 2 * (world - 1) / world  # ring all-reduce factor
            results.append({
                "bytes": nbytes, "time_s": dt,
                "algbw_gbps": algbw, "busbw_gbps": busbw,
                "correct": correct,
            })

    if rank == 0:
        with open(RAW_PATH, "w") as f:
            json.dump(results, f)

    dist.destroy_process_group()


def analyze(results, world, nvlink):
    checks = []

    def add(status, name, detail):
        checks.append({"status": status, "check": name, "detail": detail})

    peak = max((r["busbw_gbps"] for r in results), default=0.0)
    all_correct = all(r["correct"] for r in results) if results else False

    if not results:
        add("WARN", "collective", "no results collected")
    elif all_correct:
        add("OK", "collective_correctness", "all-reduce sums correct on every rank")
    else:
        add("FAIL", "collective_correctness",
            "all-reduce produced wrong values (fabric data integrity)")

    add("INFO", "peak_busbw", f"{peak:.1f} GB/s across {world} GPUs")
    add("INFO", "interconnect", "NVLink detected" if nvlink else "no NVLink (PCIe path)")

    if peak < 2:
        add("WARN", "bandwidth", "very low (<2 GB/s) -- check interconnect/config")
    elif nvlink and peak < 40:
        add("WARN", "bandwidth",
            f"NVLink present but only {peak:.0f} GB/s (expected higher)")
    else:
        add("OK", "bandwidth", "bandwidth in a sane range for this interconnect")

    statuses = [c["status"] for c in checks]
    if "FAIL" in statuses:
        verdict = "QUARANTINED"
    elif "WARN" in statuses:
        verdict = "CERTIFIED WITH WARNINGS"
    else:
        verdict = "CERTIFIED"
    return peak, checks, verdict


def main():
    if not HAVE_TORCH:
        print("ERROR: PyTorch not found. Use a RunPod PyTorch template.")
        sys.exit(1)
    if not torch.cuda.is_available():
        print("ERROR: no CUDA GPU visible. Is this a GPU pod?")
        sys.exit(1)

    world = torch.cuda.device_count()
    print("=" * 62)
    print(" NODE ZERO -- Milestone 3: NCCL Fabric Validation")
    print("=" * 62)
    print(f" GPUs on node: {world}")

    if world < 2:
        print("-" * 62)
        print(" This milestone needs 2+ GPUs -- an all-reduce has no peer to")
        print(" talk to on a single GPU. Deploy a 2-GPU pod and run this again.")
        print("=" * 62)
        sys.exit(0)

    nvlink = has_nvlink()
    print(f" Interconnect: {'NVLink detected' if nvlink else 'no NVLink (PCIe)'}")
    print(" Running all-reduce across message sizes... (a few seconds)")

    if os.path.exists(RAW_PATH):
        os.remove(RAW_PATH)

    mp.spawn(worker, args=(world,), nprocs=world, join=True)

    if not os.path.exists(RAW_PATH):
        print("ERROR: the distributed run did not produce results.")
        print("If you saw 'address already in use', re-run in a moment.")
        sys.exit(1)

    with open(RAW_PATH) as f:
        results = json.load(f)

    print("-" * 62)
    print(f" {'size':>10} {'time(ms)':>10} {'algbw':>10} {'busbw':>10} {'ok':>4}")
    for r in results:
        mib = r["bytes"] / (1 << 20)
        print(f" {mib:>8.0f}MiB {r['time_s']*1e3:>10.2f} "
              f"{r['algbw_gbps']:>9.1f}G {r['busbw_gbps']:>9.1f}G "
              f"{'yes' if r['correct'] else 'NO':>4}")

    peak, checks, verdict = analyze(results, world, nvlink)
    print("-" * 62)
    for c in checks:
        print(f"   [{c['status']:<4}] {c['check']:<22} {c['detail']}")
    print("=" * 62)
    print(f" FABRIC VERDICT: {verdict}  (peak {peak:.1f} GB/s busbw)")
    print("=" * 62)

    report = {
        "harness": "node-zero", "milestone": "3-nccl-fabric",
        "time": datetime.now(timezone.utc).isoformat(),
        "gpus": world, "nvlink": nvlink, "verdict": verdict,
        "peak_busbw_gbps": peak, "checks": checks, "curve": results,
    }
    with open("node_zero_m3_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(" Full report + bandwidth curve saved to node_zero_m3_report.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nSomething went wrong. Copy the two lines below and send them:")
        print(f"  {type(e).__name__}: {e}")
        sys.exit(1)
