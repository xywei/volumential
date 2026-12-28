# SPDX-License-Identifier: MIT
"""Module entry point enabling ``python -m volumential build --target ...``."""

from __future__ import annotations

from volumential._native.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
