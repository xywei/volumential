"""Print what macOS crash reports say about the thread that crashed.

usage: python macos_crash_reports.py [SINCE_EPOCH_SECONDS]

faulthandler only sees threads with a Python thread state, so a crash in a
native thread (a PoCL worker running a kernel, an OpenMP or BLAS thread) shows
the main thread's Python stack, labelled "Thread 0x..." rather than "Current
thread 0x...", and nothing of the thread that crashed.  macOS writes a report
of every crashed process to ~/Library/Logs/DiagnosticReports; this prints, for
each report of a Python process newer than SINCE_EPOCH_SECONDS: the exception,
the VM region of the faulting address (a stack guard page means a stack
overflow), and the frames of the crashed thread with their images.

The reports are written a few seconds after the crash, so it waits up to
WAIT_SECONDS for the first one and then for the count to stop growing.

Always exits 0: it is diagnostic output, not a verdict.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


MAX_FRAMES = 40
WAIT_SECONDS = 30
SETTLE_SECONDS = 5


def _load(path: Path) -> tuple[dict, dict]:
    # An .ips file is a one-line JSON header followed by the JSON report.
    header_line, _, body = path.read_text(errors="replace").partition("\n")
    return json.loads(header_line), json.loads(body)


def _print_report(path: Path) -> None:
    header, report = _load(path)
    print(f"=== {path.name} ({header.get('app_name', '?')}, "
          f"{header.get('timestamp', '?')})")
    exc = report.get("exception", {})
    print(f"exception: {exc.get('type')} ({exc.get('signal')}) "
          f"{exc.get('subtype', '')}")
    if report.get("vmRegionInfo"):
        print("VM region info:")
        for line in str(report["vmRegionInfo"]).splitlines():
            print(f"    {line}")

    images = report.get("usedImages", [])
    threads = report.get("threads", [])
    faulting = report.get("faultingThread")
    for index, thread in enumerate(threads):
        if not (thread.get("triggered") or index == faulting):
            continue
        name = thread.get("name") or thread.get("queue") or ""
        print(f"crashed thread {index} {name}".rstrip() + ":")
        frames = thread.get("frames", [])
        if not frames:
            print("    (no frames: its stack was overwritten)")
        for frame in frames[:MAX_FRAMES]:
            image = {}
            if 0 <= frame.get("imageIndex", -1) < len(images):
                image = images[frame["imageIndex"]]
            where = image.get("path") or image.get("name") or "???"
            symbol = frame.get("symbol", "?")
            print(f"    {symbol} + {frame.get('symbolLocation', 0)}"
                  f"    [{where}]")
        if len(frames) > MAX_FRAMES:
            print(f"    ... {len(frames) - MAX_FRAMES} more frames")
    print(flush=True)


def _find(root: Path, since: float) -> list[Path]:
    return sorted(
        (p for p in root.rglob("*.ips")
         if p.stat().st_mtime >= since and "python" in p.name.lower()),
        key=lambda p: p.stat().st_mtime)


def main() -> None:
    since = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    root = Path.home() / "Library" / "Logs" / "DiagnosticReports"
    deadline = time.monotonic() + WAIT_SECONDS
    reports = _find(root, since)
    while not reports and time.monotonic() < deadline:
        time.sleep(1)
        reports = _find(root, since)
    while reports:
        time.sleep(SETTLE_SECONDS)
        settled = _find(root, since)
        if len(settled) == len(reports):
            break
        reports = settled
    if not reports:
        print(f"no Python crash reports in {root} since {since:.0f}")
        return
    for path in reports:
        try:
            _print_report(path)
        except Exception as exc:  # diagnostics only: report and go on
            print(f"=== {path.name}: unreadable ({exc!r})")


if __name__ == "__main__":
    main()
