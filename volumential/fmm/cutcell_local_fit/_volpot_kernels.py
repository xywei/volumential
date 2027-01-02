# SPDX-License-Identifier: MIT
"""Compatibility facade for compiled volume-potential near-field Loopty kernels."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import volpot_kernels as _vk


def __getattr__(name: str) -> Any:
    return getattr(_vk, name)
