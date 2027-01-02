# SPDX-License-Identifier: MIT
"""Dataclass plans, device-operator containers, and separable offset LUTs."""

from __future__ import annotations

from dataclasses import dataclass, make_dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla

    type _CLArr = cla.Array
else:
    try:
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cla = None

@dataclass
class DirectConeCSR:
    """Direct per-cone CSR List-2 cousin interaction list for one level."""

    n_pairs: int
    pair_sbox_rows: Rows | None
    pair_cid_rows: Rows | None

class MergeShiftZPlan(SimpleNamespace):
    """CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z``."""
class MergeShiftYPlan(SimpleNamespace):
    """CGR99 1D parent-level merge-and-shift plan for ``+y`` or ``-y``."""
class MonomialLevelDeviceOps(SimpleNamespace):
    """Device-resident compact ``monomial_exp`` tables for one tree level."""
class BesselLevelDeviceOps(SimpleNamespace):
    """Device-resident Spherical Bessel ``legendre`` M2L tables for one level."""
class SVDConePairDeviceOps(SimpleNamespace):
    """Device-resident SVD operators for one axis pair (real or complex)."""
class SVDLevelDeviceOps(SimpleNamespace):
    """Device-resident :math:`2d`-cone SVD operators for one tree level."""

def _dc(name: str, fields: list[Any]) -> type:
    return make_dataclass(name, fields)

class LevelM2LPlan(_dc("_LMP", [
    ("level", int), ("n_src_lev", int), ("n_tgt_lev", int), ("has_work", bool),
    ("monomial_ops", Any), ("svd_ops", Any), ("direct_cones", tuple[Any, ...]),
    ("all_cousins_sbox_rows", Any), ("merge_z", Any), ("merge_y", Any),
    ("bessel_ops", Any, None),
])):
    """Complete per-level :math:`2d`-cone M2L plan."""
class LevelHierarchyPlan(_dc("_LHP", [
    *((n, int) for n in (
        "parent_level", "child_level", "n_parents", "n_active_children",
    )),
    *((n, Any) for n in (
        "child_ids_dev", "child_valid_dev", "parent_local_ids_dev",
        "active_child_parent_dev", "active_child_oct_dev",
        "active_child_dst_dev", "t_m2m_dev", "t_l2l_val_dev", "t_l2l_row_dev",
    )),
    ("par_xor_dev", Any, None), ("use_general_m2m", bool, False),
    ("t_m2m_by_oct_host", Any, None), ("t_l2l_by_oct_host", Any, None),
    ("oct_parent_locs_host", Any, None), ("oct_child_locs_host", Any, None),
    ("use_rsr_m2m", bool, False), ("rsr_ops", Any, None),
])):
    """Cached :math:`2^d` Walsh--Hadamard octant butterfly M2M/L2L plan."""
class List34LevelPlan(_dc("_L34", [
    ("n_tgt_boxes", int), ("n_pairs", int),
    *((n, Any) for n in (
        "case_mats_t_re_dev", "case_mats_t_im_dev", "pair_sbox_rows",
        "pair_case_rows", "pair_scale_rows", "dst_idx_dev",
    )),
    ("box_gidx_dev", Any, None),
])):
    """Canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR plan for one level."""
class List4DevicePlan(_dc("_L4D", [
    ("n_src_boxes", int), ("n_cases", int), ("src_gidx_dev", Any),
    ("case_mats_t_re_dev", Any), ("case_mats_t_im_dev", Any),
    ("level_plans", tuple[tuple[int, Any], ...]),
])):
    """Cached device-CSR plan for 2:1 adaptive List-4 P2L across target levels."""

def _encode_sep_offset_luts(
    queue: cl.CommandQueue, offs: np.ndarray, dt: np.dtype[Any]
) -> tuple[_CLArr, _CLArr, _CLArr, _CLArr, _CLArr]:
    nc, d = int(offs.shape[0]), int(offs.shape[1])
    zi, of = np.zeros(nc, np.int32), np.ones(nc, dt)
    arrs = (
        np.abs(offs[:, 0]).astype(np.int32) if d >= 2 else zi,
        np.where(offs[:, 0] < 0, -1.0, 1.0).astype(dt) if d >= 2 else of,
        np.abs(offs[:, 1]).astype(np.int32) if d == 3 else zi,
        np.where(offs[:, 1] < 0, -1.0, 1.0).astype(dt) if d == 3 else of,
        (offs[:, d - 1] == 3).astype(np.int32),
    )
    a0, a1, a2, a3, a4 = (
        cla.to_device(queue, np.ascontiguousarray(a)) for a in arrs
    )
    return a0, a1, a2, a3, a4
