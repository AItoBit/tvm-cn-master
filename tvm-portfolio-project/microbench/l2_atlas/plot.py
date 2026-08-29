#!/usr/bin/env python3
"""Plot the L2 atlas CSVs produced by l2_atlas.

  python plot.py            # reads ./latency.csv ./bandwidth.csv ./persistence.csv
                            # writes latency.png bandwidth.png persistence.png
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MB = 1024.0 * 1024.0


def _read(path):
    if not os.path.exists(path):
        print(f"skip {path} (not found)")
        return None
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def plot_latency(rows):
    if not rows:
        return
    series = {}
    for r in rows:
        series.setdefault(r["mode"], ([], []))
        series[r["mode"]][0].append(float(r["footprint_bytes"]) / 1024.0)
        series[r["mode"]][1].append(float(r["cycles_per_load"]))
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, (x, y) in series.items():
        ax.plot(x, y, marker="o", ms=3, label=mode)
    ax.set_xscale("log")
    ax.set_xlabel("footprint (KiB, log)")
    ax.set_ylabel("latency (SM cycles / dependent load)")
    ax.set_title("Memory-hierarchy latency staircase")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("latency.png", dpi=130)
    print("wrote latency.png")


def plot_bandwidth(rows):
    if not rows:
        return
    x = [float(r["footprint_bytes"]) / MB for r in rows]
    y = [float(r["gbps"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, marker="o", ms=3)
    ax.set_xscale("log")
    ax.set_xlabel("footprint (MiB, log)")
    ax.set_ylabel("achieved read bandwidth (GB/s)")
    ax.set_title("Streaming read BW: L2-resident plateau -> DRAM floor")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("bandwidth.png", dpi=130)
    print("wrote bandwidth.png")


def plot_persistence(rows):
    if not rows:
        return
    names = [r["config"] for r in rows]
    spd = [float(r["speedup_vs_baseline"]) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(names)), spd)
    ax.axhline(1.0, color="k", lw=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("speedup vs baseline (x)")
    ax.set_title("cudaAccessPolicyWindow: full vs oversubscribed vs hitRatio-tuned")
    for b, v in zip(bars, spd):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}x", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig("persistence.png", dpi=130)
    print("wrote persistence.png")


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    plot_latency(_read(os.path.join(d, "latency.csv")))
    plot_bandwidth(_read(os.path.join(d, "bandwidth.csv")))
    plot_persistence(_read(os.path.join(d, "persistence.csv")))


if __name__ == "__main__":
    main()
