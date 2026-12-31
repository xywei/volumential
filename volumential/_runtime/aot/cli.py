# SPDX-License-Identifier: MIT
"""Command-line interface for multi-ISA wheel AOT builds and verification."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from volumential._native.registry import list_aot_kernel_groups
from volumential._runtime.aot.dispatch import (
    build_wheel_aot_artifacts,
    resolve_wheel_aot_dir,
    select_runtime_isa,
    verify_wheel_manifest,
)


def _parse_csv(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    return tuple(t.strip() for t in raw.split(",") if t.strip()) or None


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="volumential-aot-wheel",
        description="Build, verify, and inspect multi-ISA wheel AOT bundles.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    avail = ", ".join(list_aot_kernel_groups())
    pb = sub.add_parser("build-wheel", help="Compile multi-ISA wheel AOT libs.")
    pb.add_argument(
        "--bundle", action="append", dest="bundles", default=None,
        help=f"Bundle name (repeatable; default 'core'; available: {avail}).",
    )
    pb.add_argument("--output-dir", type=Path, default=None, help="Output dir.")
    pb.add_argument("--isa", default=None, help="Comma-separated ISA targets.")
    pb.add_argument("--no-openmp", action="store_true", help="Disable OpenMP.")
    pb.add_argument("--opt-level", type=int, default=3, choices=(0, 1, 2, 3))
    pb.add_argument("--strict-isa", action="store_true", help="Fail bad ISA.")
    pb.add_argument("--verify", action="store_true", help="Verify SHA-256.")
    pv = sub.add_parser("verify-wheel", help="Verify manifest.json SHA-256.")
    pv.add_argument("manifest", type=Path, help="Path to manifest or dir.")
    pv.add_argument("--bundle", default=None, help="Verify only this bundle.")
    pv.add_argument("--isa", default=None, help="Verify only this ISA.")
    pi = sub.add_parser("inspect-isa", help="Inspect CPUID-selected ISA.")
    pi.add_argument("manifest", type=Path, help="Path to manifest or dir.")
    pi.add_argument("--bundle", default="core", help="Bundle name.")
    pi.add_argument("--isa-override", default=None, help="Explicit ISA override.")
    pl = sub.add_parser("list-bundles", help="List registered AOT bundles.")
    for sp in (pb, pv, pi, pl):
        sp.add_argument("--json", action="store_true", help="Emit JSON output.")
    return p


def _emit(as_json: bool, payload: dict[str, Any], lines: Sequence[str]) -> int:
    print(json.dumps(payload, indent=2) if as_json else "\n".join(lines))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``volumential._runtime.aot.cli`` tool."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = args.command
    if cmd == "build-wheel":
        out = resolve_wheel_aot_dir(args.output_dir)
        man = build_wheel_aot_artifacts(
            tuple(args.bundles) if args.bundles else ("core",), output_dir=out,
            isa_targets=_parse_csv(args.isa), openmp=not args.no_openmp,
            opt_level=args.opt_level, skip_unsupported_isa=not args.strict_isa,
        )
        ver = verify_wheel_manifest(out) if args.verify else None
        bmap = {b: sorted(man.bundles[b].isa_artifacts) for b in man.bundle_names}
        lines = [
            f"Built {len(man.bundles)} wheel AOT bundle(s) in {out}",
            *(f"  {b}: isas={', '.join(isas)}" for b, isas in bmap.items()),
        ]
        if ver is not None:
            tot = sum(len(m) for m in ver.values())
            lines.append(f"Verified {tot} artifact SHA-256 digest(s).")
        return _emit(args.json, {
            "output_dir": str(out), "manifest": str(out / "manifest.json"),
            "bundles": bmap, "verified": ver,
        }, lines)
    if cmd == "verify-wheel":
        if args.isa is not None and args.bundle is None:
            parser.error("--isa requires --bundle")
        ver = verify_wheel_manifest(args.manifest, bundle=args.bundle, isa=args.isa)
        tot = sum(len(m) for m in ver.values())
        return _emit(args.json, {"verified": ver}, [
            f"OK: verified {tot} wheel AOT artifact(s) in {args.manifest}"
        ])
    if cmd == "inspect-isa":
        sel = select_runtime_isa(
            args.manifest, bundle=args.bundle, isa_override=args.isa_override
        )
        return _emit(args.json, {
            "bundle": args.bundle, "selected_isa": sel,
            "manifest": str(args.manifest),
        }, [f"{args.bundle}: selected_isa={sel}"])
    if cmd == "list-bundles":
        groups = list(list_aot_kernel_groups())
        return _emit(args.json, {"bundles": groups}, groups)
    parser.error(f"Unhandled command: {cmd!r}")
    return 2


__all__ = ["main"]
if __name__ == "__main__":
    raise SystemExit(main())
