# SPDX-License-Identifier: MIT
"""Command-line interface for building and verifying Volumential AOT bundles."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from volumential._native.builder import build_native_bundle, verify_bundle_manifest
from volumential._native.registry import list_aot_kernel_groups


def _build_parser() -> argparse.ArgumentParser:
    """Construct the ``volumential`` CLI argument parser."""
    p = argparse.ArgumentParser(
        prog="volumential", description="Build and verify Volumential AOT bundles."
    )
    sub = p.add_subparsers(dest="command", required=True)
    pb = sub.add_parser("build", help="Build a native (.so) or WASM bundle.")
    pb.add_argument("--target", choices=("native", "wasm"), default="native")
    pb.add_argument("--bundle", default="core",
                    help=f"Bundle ({', '.join(list_aot_kernel_groups())}).")
    pb.add_argument("--output-dir", type=Path, default=None)
    pb.add_argument("--name", default=None)
    for flag in ("--no-openmp", "--no-march-native", "--verify", "--json"):
        pb.add_argument(flag, action="store_true")
    sub.add_parser("verify", help="Verify manifest.json.").add_argument(
        "manifest", type=Path
    )
    return p

def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``volumential`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "build":
        art = build_native_bundle(
            args.bundle, output_dir=args.output_dir, target=args.target,
            name=args.name, openmp=not args.no_openmp,
            march_native=not args.no_march_native,
        )
        mpath = Path(art.manifest_path)
        ver = verify_bundle_manifest(mpath) if args.verify else None
        flds = (("shared_library", "shared_lib_path"), ("wasm_c", "wasm_c_path"),
                ("wasm", "wasm_path"))
        summary: dict[str, Any] = {
            "bundle": args.bundle, "target": args.target,
            "output_dir": str(mpath.parent), "manifest": str(mpath),
            **{k: (str(v) if (v := getattr(art, a, None)) else None)
               for k, a in flds},
            "verified_artifacts": ver,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"Built {args.bundle!r} ({args.target}) -> {mpath.parent}")
            if ver is not None:
                print(f"Verified {len(ver)} artifact SHA-256 digests.")
        return 0
    if args.command == "verify":
        ver = verify_bundle_manifest(args.manifest)
        print(f"OK: verified {len(ver)} artifacts in {args.manifest}")
        return 0
    parser.error(f"Unhandled command: {args.command!r}")
    return 2

__all__ = ["main"]
