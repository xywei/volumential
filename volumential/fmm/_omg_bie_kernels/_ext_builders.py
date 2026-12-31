# SPDX-License-Identifier: MIT
"""Retired external-C metadata stub for OMG-BIE (0 raw embedded C99 lines).

All former external C helpers (including ``mg_extract_leaf_curl_csr_f64`` and
``mg_batched_leaf_topo_bfs_i32``) have been retired onto checked Loopty LIR
``@kernel(non_polyhedral=True)`` stages inside the single-``cc``
:class:`~loopty.StageBundle`.
"""

from __future__ import annotations

from typing import Any


EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}
_OMG_EXT_C_SOURCE: str = ""


def _omg_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return an empty tuple; zero external C99 helpers remain in OMG-BIE."""
    return ()
