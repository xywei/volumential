"""Reproduce the native Laplace size, quadrature, expansion, and target-radius study."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cases(output, device_class):
    output.mkdir(parents=True, exist_ok=True)
    # Start each case in a new child process but reuse the same on-disk caches.
    cache = output / "tables.sqlite"
    environment = dict(os.environ, XDG_CACHE_HOME=str(output.resolve()/"compiler-cache"))
    driver = Path(__file__).with_name("benchmark_laplace_volume.py")
    cases = [(geometry, level, 4, 12, 0) for level in (4, 5, 6)
             for geometry in ("uniform", "graded")]
    cases += [(geometry, 5, q, p, 0) for geometry in ("uniform", "graded")
              for q, p in [(5, 12), (4, 8)]]
    cases += [("graded", 5, 4, 12, factor) for factor in (.5, 1.)]

    for filename in ("priming.csv", "measurements.csv"):
        # Keep a completed pass intact if a case fails during a later rerun.
        temporary = output/(filename+".partial")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for geometry, level, q, p, factor in cases:
                result = subprocess.run(
                    [sys.executable, str(driver), "--geometry", geometry,
                     "--level", str(level), "--q-order", str(q), "--fmm-order", str(p),
                     "--target-extent-factor", str(factor), "--cache", str(cache),
                     "--device-class", device_class], env=environment,
                    stdout=subprocess.PIPE, check=True, text=True)
                row = json.loads(result.stdout)
                if writer is None:
                    writer = csv.DictWriter(stream, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
        temporary.replace(output/filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device-class", choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args()
    run_cases(args.output, args.device_class)
