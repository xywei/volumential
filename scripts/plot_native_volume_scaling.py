"""Render the 2D native Laplace size ladders from a per-case CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def render(source, output):
    with source.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["q_order"] == "4" and row["fmm_order"] == "12"
                and float(row["target_extent_factor"]) == 0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    fields = [
        ("warm_fmm_s", "Warm solve (s)"), ("peak_rss_mib", "Process peak RSS (MiB)"),
        ("relative_l2", "Weighted relative L2 error"),
    ]
    for ax, (field, label) in zip(axes, fields, strict=True):
        for geom, style in [("uniform", "o-"), ("graded", "s--")]:
            series = sorted((r for r in rows if r["geometry"] == geom),
                            key=lambda r: int(r["nodes"]))
            ax.plot([int(r["nodes"]) for r in series], [float(r[field]) for r in series],
                    style, label=geom)
        ax.set(xscale="log", xlabel="Volume nodes", ylabel=label)
        if field == "relative_l2":
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.csv, args.output)
