# SPDX-License-Identifier: MIT
"""Stage 4 hybrid dispatcher and Wave-15 OOC brick-local entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential._runtime.device_traversal._backend import (
    DeviceBackend,
    DeviceTraversalMode,
    _colleague_list1_case_lut,
)
from volumential._runtime.device_traversal._colleague import ColleagueTable
from volumential._runtime.device_traversal._cooperative import (
    CooperativeEvalResult,
    DeviceCooperativeDualTree,
)
from volumential._runtime.device_traversal._tree import (
    DeviceTree,
    build_device_tree,
)
from volumential._runtime.traversal import NativeTreeGeometry


@dataclass(frozen=True)
class BrickLocalTraversal:
    """Brick-local device traversal view compatible with Wave-15 OOC streaming.

    Encapsulates the owned leaf/box slice of one out-of-core brick together
    with its resolved device traversal strategy (``"colleague"`` or
    ``"cooperative_dual_tree"``) and minimal external halo boxes.
    """

    brick_index: int
    owned_boxes: np.ndarray
    owned_leaves: np.ndarray
    list1_halo_boxes: np.ndarray
    list2_halo_boxes: np.ndarray
    resolved_mode: str
    colleague_table: ColleagueTable | None = None
    cooperative_evaluator: DeviceCooperativeDualTree | None = None

    def query_list1_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return List-1 pairs targeting ``owned_leaves`` of this brick."""
        if self.colleague_table is not None:
            return self.colleague_table.query_list1_pairs(
                leaf_ids=self.owned_leaves
            )
        raise RuntimeError(
            "query_list1_pairs on BrickLocalTraversal requires colleague mode; "
            "use evaluate_cooperative() for cooperative_dual_tree bricks"
        )

    def query_list2_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return List-2 pairs targeting ``owned_boxes`` of this brick."""
        if self.colleague_table is not None:
            return self.colleague_table.query_list2_pairs(
                query_boxes=self.owned_boxes
            )
        raise RuntimeError(
            "query_list2_pairs on BrickLocalTraversal requires colleague mode; "
            "use evaluate_cooperative() for cooperative_dual_tree bricks"
        )

    def evaluate_cooperative(
        self, charges: np.ndarray
    ) -> CooperativeEvalResult:
        """Execute Stage-3 cooperative fused walk restricted to this brick."""
        if self.cooperative_evaluator is None:
            raise RuntimeError(
                "BrickLocalTraversal was not configured with a "
                "DeviceCooperativeDualTree evaluator"
            )
        return self.cooperative_evaluator.evaluate(
            charges, target_box_ids=self.owned_leaves
        )

def _check_tree_balance_fast(
    geom: NativeTreeGeometry,
    colleagues: ColleagueTable,
) -> tuple[bool, int]:
    """Detect strict 2:1 balance and exact ``max_level_jump`` via ``colleagues``.

    A tree is strictly 2:1 balanced iff no child of a colleague of any leaf
    box ``t`` is further subdivided (i.e., has children). When any violation
    exists, walks touching descendants to measure the exact ``max_level_jump``.
    """
    assert geom.leaf_box_ids is not None
    min_ll, max_ll = geom._leaf_level_bounds
    if geom.leaf_box_ids.size == 0 or min_ll == max_ll:
        return True, 0
    dim = geom.dim
    leaves = geom.leaf_box_ids
    levs = geom.box_levels
    is_leaf = geom.is_leaf_mask
    children = colleagues.children
    cand = leaves[levs[leaves] < max_ll]
    if cand.size == 0:
        return True, 0

    _, _, _, finer_arr = _colleague_list1_case_lut(dim)
    finer_mask = finer_arr[:, 0] >= 0
    f_cols = finer_arr[finer_mask, 0]
    f_octs = finer_arr[finer_mask, 1]

    nbrs = colleagues.colleagues[cand[:, None], f_cols[None, :]]
    ok = nbrs >= 0
    if not np.any(ok):
        return True, 0
    ri, ci = np.nonzero(ok)
    ch = children[f_octs[ci], nbrs[ri, ci]]
    hit = ch > 0
    if not np.any(hit):
        return True, 0
    hit_t = cand[ri[hit]]
    hit_s = ch[hit]
    max_jump = 1 if np.any(is_leaf[hit_s] == 1) else 0
    nonleaf = is_leaf[hit_s] == 0
    if not np.any(nonleaf):
        return True, max_jump

    packed_ch, ch_counts = geom.ensure_hierarchy()
    coords = geom.box_coords
    stack = list(zip(hit_t[nonleaf].tolist(), hit_s[nonleaf].tolist(), strict=True))
    while stack:
        tb, sb = stack.pop()
        lt, ls = int(levs[tb]), int(levs[sb])
        if is_leaf[sb] == 1:
            max_jump = max(max_jump, ls - lt)
            continue
        ct = coords[tb]
        sh = (ls + 1) - lt
        lo, hi = ct << sh, (ct + 1) << sh
        for k in range(int(ch_counts[sb])):
            c_id = int(packed_ch[sb, k])
            cc = coords[c_id]
            if int(np.max(np.maximum(cc - hi, lo - (cc + 1)))) < 1:
                stack.append((tb, c_id))
    return False, max_jump

def build_device_traversal_plan(
    points_or_tree: np.ndarray | DeviceTree | NativeTreeGeometry,
    *,
    dim: int | None = None,
    max_particles_per_leaf: int = 16,
    traversal_mode: DeviceTraversalMode = "auto",
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    order: int | None = None,
    theta: float | None = None,
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
) -> Any:
    """Build a unified Stage-4 device-resident :class:`TraversalPlan`.

    Accepts raw particle clouds (invoking Stage 1 :func:`build_device_tree`),
    a pre-built :class:`DeviceTree`, or a :class:`NativeTreeGeometry`.

    Under ``traversal_mode="auto"``:
    - Uniform / 2:1-balanced trees resolve to ``"colleague"`` (Stage 2
      ``colleague[3^d]`` direct lookup, zero hash probing).
    - Deeply unbalanced non-2:1 clustered trees (``max_level_jump >= 2``)
      resolve to ``"cooperative_dual_tree"`` (Stage 3 32-lane cooperative
      fused dual-tree walk).
    """
    from volumential._runtime.traversal import build_traversal_plan

    dev_tree: DeviceTree | None = None
    if isinstance(points_or_tree, DeviceTree):
        dev_tree = points_or_tree
        geom = dev_tree.to_native_tree_geometry()
    elif isinstance(points_or_tree, NativeTreeGeometry):
        geom = points_or_tree
    else:
        dev_tree = build_device_tree(
            points_or_tree,
            dim=dim,
            max_particles_per_leaf=max_particles_per_leaf,
            backend=backend,
            queue=queue,
            transform=transform,
        )
        geom = dev_tree.to_native_tree_geometry()

    plan = build_traversal_plan(
        geom,
        mode=traversal_mode,
        queue=queue,
        transform=transform,
        n_rhs_hint=n_rhs_hint,
        max_vram_bytes=max_vram_bytes,
        prefer_device_traversal=True,
        device_backend=backend,
        device_tree=dev_tree,
        cooperative_order=order,
        cooperative_theta=theta,
    )
    return plan

def extract_brick_local_traversal(
    plan: Any,
    brick_box_ids: np.ndarray,
    *,
    brick_index: int = 0,
) -> BrickLocalTraversal:
    """Create a Wave-15 OOC-compatible :class:`BrickLocalTraversal` for one brick.

    Computes the brick's owned leaves and minimal List-1 / List-2 external
    source halos directly from the plan's Stage-2 ``colleague`` table or
    Stage-3 cooperative evaluator.
    """
    geom = plan.geometry
    owned = np.unique(np.ascontiguousarray(brick_box_ids, dtype=np.int32))
    owned_leaves = np.ascontiguousarray(
        owned[geom.is_leaf_mask[owned] == 1], dtype=np.int32
    )
    owned_mask = np.zeros(geom.n_boxes, dtype=bool)
    owned_mask[owned] = True

    col_tbl = getattr(plan, "colleague_table", None)
    coop_eval = getattr(plan, "cooperative_evaluator", None)
    empty_i32 = np.empty(0, dtype=np.int32)

    if col_tbl is not None:
        _, l1_s = col_tbl.query_list1_pairs(leaf_ids=owned_leaves)
        _, l2_s = col_tbl.query_list2_pairs(query_boxes=owned)
        h1 = (
            np.unique(l1_s[~owned_mask[l1_s]]).astype(np.int32, copy=False)
            if l1_s.size > 0
            else empty_i32
        )
        h2 = (
            np.unique(l2_s[~owned_mask[l2_s]]).astype(np.int32, copy=False)
            if l2_s.size > 0
            else empty_i32
        )
    else:
        l1_t, l1_s = plan.query_list1_pairs()
        l2_t, l2_s = plan.query_list2_pairs()
        sel1 = l1_s[owned_mask[l1_t]] if l1_t.size > 0 else empty_i32
        sel2 = l2_s[owned_mask[l2_t]] if l2_t.size > 0 else empty_i32
        h1 = (
            np.unique(sel1[~owned_mask[sel1]]).astype(np.int32, copy=False)
            if sel1.size > 0
            else empty_i32
        )
        h2 = (
            np.unique(sel2[~owned_mask[sel2]]).astype(np.int32, copy=False)
            if sel2.size > 0
            else empty_i32
        )

    return BrickLocalTraversal(
        brick_index=int(brick_index),
        owned_boxes=owned,
        owned_leaves=owned_leaves,
        list1_halo_boxes=h1,
        list2_halo_boxes=h2,
        resolved_mode=str(plan.resolved_mode),
        colleague_table=col_tbl,
        cooperative_evaluator=coop_eval,
    )
