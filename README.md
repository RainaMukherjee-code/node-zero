# Node Zero

A single-node GPU acceptance harness. It answers the one question a datacenter operator asks every time a GPU node lands on the dock: **is this node fit to join the fleet, or does it get quarantined?**

Between `nvidia-smi` and a full enterprise validation stack there is a gap. Node Zero fills the small, practical end of it: three scripted acceptance gates that take a freshly provisioned GPU node from "powered on" to a signed verdict, with a machine-readable report at every stage.

Everything here runs on rented cloud GPUs (RunPod, Lambda, and similar), so no local hardware is required. The GPU-bound work uses PyTorch's built-in CUDA and NCCL, so there is nothing to compile.

## The three gates

| # | Gate | What it proves | Script |
|---|------|----------------|--------|
| 1 | Baseline health | Node is present and clean, running cool, on a healthy PCIe link, with no uncorrected ECC errors | `01_healthcheck.py` |
| 2 | Stress and burn-in | Node holds up under sustained ~100% load without overheating, throttling hard, or returning wrong results | `02_stress.py` |
| 3 | Fabric validation | The interconnect between GPUs moves data correctly and at the bandwidth its link should deliver | `03_nccl_fabric.py` |

Each gate ends in one of three verdicts: **CERTIFIED**, **CERTIFIED WITH WARNINGS**, or **QUARANTINED**.

## Why these three

Real cluster commissioning follows the same arc, and each gate maps to a failure mode that actually takes nodes out of service:

- **Health first**, because a node that arrives hot, dirty (VRAM already occupied), on a degraded PCIe link, or reporting uncorrected ECC errors should never reach a workload.
- **Then burn-in**, because a lot of hardware fails early or under thermal load in ways an idle snapshot never reveals. Sustained stress surfaces infant mortality, thermal throttling, and silent compute errors before a training job does.
- **Then the fabric**, because in distributed training a single bad or slow link poisons the whole job. An all-reduce that corrupts a gradient sum, or an interconnect running at a fraction of its rated bandwidth, is a cluster-level problem hiding inside one node.

## Quickstart

1. Rent a GPU pod (a RunPod PyTorch template works out of the box). Milestones 1 and 2 need one GPU; Milestone 3 needs two or more.
2. Upload this folder to the pod (JupyterLab's file browser has an upload button).
3. Open a terminal on the pod and run the whole suite:

```bash
python3 run_all.py
```

Or run a single gate:

```bash
python3 01_healthcheck.py         # baseline health
python3 02_stress.py              # stress + burn-in (default 120s)
python3 02_stress.py 300          # stress for 300s
python3 03_nccl_fabric.py         # NCCL fabric (needs 2+ GPUs)
```

Each run writes a JSON report (`node_zero_report.json`, `node_zero_m2_report.json`, `node_zero_m3_report.json`) alongside the console output. See `examples/` for the report format.

## What the checks mean

**Milestone 1 -- health.** Confirms the GPU is detected, reads its driver, checks that VRAM is near-empty (a dirty node may be shared or leaking), that idle temperature and power are nominal, that the PCIe link is at a healthy generation and width, and that there are zero uncorrected ECC errors. Uncorrected ECC errors are a hard quarantine.

**Milestone 2 -- stress and burn-in.** Pegs the GPU at ~100% with sustained fp32 matrix multiplies while sampling temperature, power, and SM clocks. It flags a peak temperature in the danger zone, detects thermal throttling by comparing early vs. late clocks under heat, and runs a correctness canary that compares results against a fixed reference product. A wrong result under load is a quarantine.

**Milestone 3 -- fabric.** Runs NCCL all-reduce across the node's GPUs over a sweep of message sizes, reports algorithm and bus bandwidth, and verifies the collective returns the correct summed value on every rank. Corrupted collective output is a quarantine; bandwidth far below what the detected interconnect should deliver is a warning.

## Design notes and limitations

- **Single node by design.** Multi-node validation over InfiniBand or RoCE is the natural next step and is out of scope here (see Roadmap).
- **ECC reporting is hardware-dependent.** Datacenter GPUs (A100, H100) expose ECC counters; consumer cards (RTX 40-series) do not. The harness reports this rather than failing a consumer card for it, which is why running Milestone 1 on both an RTX 4090 and an A100 is instructive.
- **The compute-correctness check is a canary, not a memory test.** It compares products against a reference to catch gross faults; it is not a substitute for a full ECC or memory-diagnostic pass.
- **Thresholds are starting points.** The values in each script (idle and load temperatures, PCIe minimums, bandwidth floors) are reasonable defaults, not vendor-certified acceptance criteria. Tune them to your hardware.

## Roadmap

- Multi-node NCCL over InfiniBand / RoCE
- Xid error parsing from the kernel log
- DCGM active diagnostics integration (`dcgmi diag`)
- Prometheus / Grafana export for the stress telemetry timeline
- A single signed acceptance certificate per node

## License

MIT. See `LICENSE`.
