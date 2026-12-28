# SPDX-License-Identifier: MIT
"""Command-line interface for building and verifying Volumential AOT bundles.

Usage::

    volumential build --target native --bundle core --output-dir ./dist/native
    volumential build --target wasm --bundle core --output-dir ./dist/wasm
    volumential verify ./dist/native/manifest.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from volumential._native.builder import (
    build_native_bundle,
    verify_bundle_manifest,
)
from volumential._native.registry import list_aot_kernel_groups


def _build_parser() -> argparse.ArgumentParser:
    """Construct the ``volumential`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="volumential",
        description=(
            "Build and verify Volumential Loopty AOT native and WebAssembly bundles."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build",
        help="Build a precompiled native (.so) or WebAssembly (.wasm) bundle.",
    )
    p_build.add_argument(
        "--target",
        choices=("native", "wasm"),
        default="native",
        help="Target artifact format ('native' or 'wasm'; default: 'native').",
    )
    p_build.add_argument(
        "--bundle",
        default="core",
        help=(
            "Registered AOT bundle name "
            f"(available: {', '.join(list_aot_kernel_groups())}; default: 'core')."
        ),
    )
    p_build.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for compiled artifacts and manifest.json.",
    )
    p_build.add_argument(
        "--name",
        default=None,
        help="Override output library basename (default: volumential_<bundle>).",
    )
    p_build.add_argument(
        "--no-openmp",
        action="store_true",
        help="Disable OpenMP when building native shared libraries.",
    )
    p_build.add_argument(
        "--no-march-native",
        action="store_true",
        help="Build portable native code without -march=native.",
    )
    p_build.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA-256 digests in manifest.json immediately after build.",
    )
    p_build.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON build summary to stdout.",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Verify SHA-256 checksums in an AOT manifest.json.",
    )
    p_verify.add_argument(
        "manifest",
        type=Path,
        help="Path to manifest.json produced by 'volumential build'.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``volumential`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "build":
        artifact = build_native_bundle(
            args.bundle,
            output_dir=args.output_dir,
            target=args.target,
            name=args.name,
            openmp=not args.no_openmp,
            march_native=not args.no_march_native,
        )
        manifest_path = Path(artifact.manifest_path)
        verified: dict[str, str] | None = None
        if args.verify:
            verified = verify_bundle_manifest(manifest_path)
        summary: dict[str, Any] = {
            "bundle": args.bundle,
            "target": args.target,
            "output_dir": str(manifest_path.parent),
            "manifest": str(manifest_path),
            "shared_library": (
                str(artifact.shared_lib_path)
                if getattr(artifact, "shared_lib_path", None) is not None
                else None
            ),
            "wasm_c": (
                str(artifact.wasm_c_path)
                if getattr(artifact, "wasm_c_path", None) is not None
                else None
            ),
            "wasm": (
                str(artifact.wasm_path)
                if getattr(artifact, "wasm_path", None) is not None
                else None
            ),
            "verified_artifacts": verified,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"Built Volumential AOT bundle {args.bundle!r} "
                f"(target={args.target}) -> {manifest_path.parent}"
            )
            if verified is not None:
                print(f"Verified {len(verified)} artifact SHA-256 digests.")
        return 0

    if args.command == "verify":
        verified = verify_bundle_manifest(args.manifest)
        print(f"OK: verified {len(verified)} artifacts in {args.manifest}")
        return 0

    parser.error(f"Unhandled command: {args.command!r}")
    return 2


__all__ = ["main"]
