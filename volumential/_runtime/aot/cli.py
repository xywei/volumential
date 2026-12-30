# SPDX-License-Identifier: MIT
"""Command-line interface for multi-ISA wheel AOT builds and verification.

Usage::

    python -m volumential._runtime.aot.cli build-wheel --bundle core \\
        --output-dir ./dist/wheel_aot --isa baseline,avx2,avx512 --verify
    python -m volumential._runtime.aot.cli verify-wheel ./dist/wheel_aot
    python -m volumential._runtime.aot.cli inspect-isa ./dist/wheel_aot --bundle core
    python -m volumential._runtime.aot.cli list-bundles
"""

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


def _parse_csv_tokens(raw: str | None) -> tuple[str, ...] | None:
    """Split a comma-separated CLI option into stripped non-empty tokens."""
    if raw is None:
        return None
    tokens = tuple(tok.strip() for tok in raw.split(",") if tok.strip())
    return tokens or None


def _build_parser() -> argparse.ArgumentParser:
    """Construct the ``volumential._runtime.aot.cli`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="volumential-aot-wheel",
        description=(
            "Build, verify, and inspect multi-ISA Loopty wheel AOT bundles "
            "for Volumential."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build-wheel",
        help="Compile multi-ISA wheel AOT shared libraries and manifest.json.",
    )
    p_build.add_argument(
        "--bundle",
        action="append",
        dest="bundles",
        default=None,
        help=(
            "Registered bundle name to build (repeatable; default: 'core'; "
            f"available: {', '.join(list_aot_kernel_groups())})."
        ),
    )
    p_build.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for <bundle>_<isa>.so and manifest.json.",
    )
    p_build.add_argument(
        "--isa",
        default=None,
        help=(
            "Comma-separated ISA targets (e.g. 'baseline,avx2,avx512' or "
            "'generic,x86_64_avx2,x86_64_avx512'; default: host compiler set)."
        ),
    )
    p_build.add_argument(
        "--no-openmp",
        action="store_true",
        help="Disable OpenMP when compiling shared libraries.",
    )
    p_build.add_argument(
        "--opt-level",
        type=int,
        default=3,
        choices=(0, 1, 2, 3),
        help="C compiler optimization level (default: 3).",
    )
    p_build.add_argument(
        "--strict-isa",
        action="store_true",
        help="Fail instead of skipping ISA targets unsupported by local cc.",
    )
    p_build.add_argument(
        "--verify",
        action="store_true",
        help="Run fail-closed SHA-256 manifest verification after building.",
    )
    p_build.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output to stdout.",
    )

    p_verify = sub.add_parser(
        "verify-wheel",
        help="Verify SHA-256 digests in a wheel AOT manifest.json.",
    )
    p_verify.add_argument(
        "manifest",
        type=Path,
        help="Path to manifest.json or directory containing manifest.json.",
    )
    p_verify.add_argument(
        "--bundle",
        default=None,
        help="Verify only this bundle name (default: verify all bundles).",
    )
    p_verify.add_argument(
        "--isa",
        default=None,
        help="Verify only this ISA target (requires --bundle).",
    )
    p_verify.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output to stdout.",
    )

    p_isa = sub.add_parser(
        "inspect-isa",
        help="Inspect the runtime CPUID-selected ISA for a wheel manifest.",
    )
    p_isa.add_argument(
        "manifest",
        type=Path,
        help="Path to manifest.json or directory containing manifest.json.",
    )
    p_isa.add_argument(
        "--bundle",
        default="core",
        help="Bundle name to inspect (default: 'core').",
    )
    p_isa.add_argument(
        "--isa-override",
        default=None,
        help="Explicit ISA override to validate against the manifest.",
    )
    p_isa.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output to stdout.",
    )

    p_list = sub.add_parser(
        "list-bundles",
        help="List registered Volumential AOT bundle names.",
    )
    p_list.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output to stdout.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``volumential._runtime.aot.cli`` tool."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "build-wheel":
        bundles = tuple(args.bundles) if args.bundles else ("core",)
        out_dir = resolve_wheel_aot_dir(args.output_dir)
        manifest = build_wheel_aot_artifacts(
            bundles,
            output_dir=out_dir,
            isa_targets=_parse_csv_tokens(args.isa),
            openmp=not args.no_openmp,
            opt_level=args.opt_level,
            skip_unsupported_isa=not args.strict_isa,
        )
        verified: dict[str, dict[str, str]] | None = None
        if args.verify:
            verified = verify_wheel_manifest(out_dir)
        summary: dict[str, Any] = {
            "output_dir": str(out_dir),
            "manifest": str(out_dir / "manifest.json"),
            "bundles": {
                bname: sorted(manifest.bundles[bname].isa_artifacts)
                for bname in manifest.bundle_names
            },
            "verified": verified,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"Built {len(manifest.bundles)} wheel AOT bundle(s) in {out_dir}"
            )
            for bname, isas in summary["bundles"].items():
                print(f"  {bname}: isas={', '.join(isas)}")
            if verified is not None:
                total = sum(len(m) for m in verified.values())
                print(f"Verified {total} artifact SHA-256 digest(s).")
        return 0

    if args.command == "verify-wheel":
        if args.isa is not None and args.bundle is None:
            parser.error("--isa requires --bundle")
        verified = verify_wheel_manifest(
            args.manifest,
            bundle=args.bundle,
            isa=args.isa,
        )
        if args.json:
            print(json.dumps({"verified": verified}, indent=2))
        else:
            total = sum(len(m) for m in verified.values())
            print(f"OK: verified {total} wheel AOT artifact(s) in {args.manifest}")
        return 0

    if args.command == "inspect-isa":
        selected = select_runtime_isa(
            args.manifest,
            bundle=args.bundle,
            isa_override=args.isa_override,
        )
        payload = {
            "bundle": args.bundle,
            "selected_isa": selected,
            "manifest": str(args.manifest),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"{args.bundle}: selected_isa={selected}")
        return 0

    if args.command == "list-bundles":
        groups = list(list_aot_kernel_groups())
        if args.json:
            print(json.dumps({"bundles": groups}, indent=2))
        else:
            for g in groups:
                print(g)
        return 0

    parser.error(f"Unhandled command: {args.command!r}")
    return 2


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
