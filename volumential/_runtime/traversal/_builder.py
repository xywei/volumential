# SPDX-License-Identifier: MIT
"""Traversal mode cost model, ``build_traversal_plan``, and halo entry point."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Literal

import numpy as np

from volumential._runtime.traversal._constants import (
    ResolvedTraversalMode,
    TraversalMode,
    list1_case_specs_for_dim,
)
from volumential._runtime.traversal._dtt import (
    ExplicitCSRLists,
    SubtreeHaloSpec,
    TraversalMemoryReport,
)
from volumential._runtime.traversal._geometry import NativeTreeGeometry
from volumential._runtime.traversal._halos import (
    _extract_subtree_halos_for_plan,
    _validate_halo_options,
)
from volumential._runtime.traversal._morton_hash import (
    _check_balance_and_max_jump,
    build_morton_hash_table,
)
from volumential._runtime.traversal._plan import (
    TraversalPlan,
    _build_explicit_csr_from_plan,
)


_EXPLICIT_CSR_SOFT_CAP_BYTES = 64 * 1024 * 1024
_EXPLICIT_CSR_MAX_BOXES = 65_536


def _tree_topology_metrics(geom: NativeTreeGeometry) -> tuple[int, float]:
    """Return ``(leaf_level_span, spatial_occupancy)`` describing adaptivity.

    ``leaf_level_span`` is ``max_leaf_level - min_leaf_level`` (``0`` for a
    uniform tree). ``spatial_occupancy`` is the box-count-weighted mean fill
    fraction ``n_boxes(lev) / 2**(dim * lev)`` over levels ``lev >= 2``
    (``1.0`` for uniform trees, approaching ``0`` for sparse clustered trees).
    """
    min_ll, max_ll = geom._leaf_level_bounds
    leaf_level_span = max(0, int(max_ll) - int(min_ll))
    if geom.n_levels <= 2:
        return leaf_level_span, 1.0
    counts = np.bincount(geom.box_levels, minlength=geom.n_levels)
    total_w = 0.0
    weighted_occ = 0.0
    for lev in range(2, geom.n_levels):
        cnt = int(counts[lev])
        if cnt <= 0:
            continue
        cap_lev = float(1 << (geom.dim * lev))
        occ = min(1.0, float(cnt) / cap_lev)
        weighted_occ += float(cnt) * occ
        total_w += float(cnt)
    spatial_occupancy = (weighted_occ / total_w) if total_w > 0.0 else 1.0
    return leaf_level_span, float(spatial_occupancy)


def _estimate_traversal_mode_costs(
    geom: NativeTreeGeometry,
    *,
    is_balanced: bool,
    leaf_level_span: int,
    spatial_occupancy: float,
    est_total_csr: int,
    n_rhs_hint: int,
    max_vram_bytes: int | None,
) -> tuple[dict[ResolvedTraversalMode, float], bool]:
    """Estimate normalized multi-RHS traversal cost for each native mode.

    Returns ``(costs, csr_blocked_by_vram)`` where lower cost is faster and
    ``math.inf`` denotes an infeasible mode.
    """
    r_hint = max(1, int(n_rhs_hint))
    dim = geom.dim
    n_boxes = max(1, geom.n_boxes)
    n_leaves = max(1, geom.n_leaves)
    _, max_ll = geom._leaf_level_bounds
    same_l1 = 3**dim
    l2_slots = (6**dim) - same_l1
    n_l1_cases = len(list1_case_specs_for_dim(dim))
    dense_grid_max_lev = 9 if dim == 2 else 6

    # 1) implicit_morton (valid only for strictly 2:1-balanced trees)
    if not is_balanced:
        c_morton_per_rhs = math.inf
        cost_morton = math.inf
    elif leaf_level_span == 0:
        # Uniform tree: only 3^d same-level List-1 cases + direct level-grid.
        grid_factor = 0.35 if max_ll <= dense_grid_max_lev else 0.9
        c_morton_per_rhs = (
            float(n_leaves * same_l1) * grid_factor
            + float(n_boxes * l2_slots) * 0.25
        )
        cost_morton = float(r_hint) * c_morton_per_rhs
    else:
        # Adaptive 2:1 tree: probes all 28 (2D) / 109 (3D) List-1 cases plus
        # List 2/3/4 hash slots; sparse/clustered trees incur empty-probe waste.
        hash_penalty = 1.0 if max_ll <= dense_grid_max_lev else 2.2
        sparsity_penalty = 1.0 + 3.5 * max(0.0, 0.55 - spatial_occupancy) * max(
            1, leaf_level_span
        )
        c_morton_per_rhs = (
            hash_penalty
            * sparsity_penalty
            * (
                float(n_leaves * n_l1_cases) * 0.65
                + float(n_boxes * l2_slots) * 0.45
            )
        )
        cost_morton = float(r_hint) * c_morton_per_rhs

    # 2) dual_tree (valid for all trees; skips empty space on sparse/clustered)
    dtt_work_factor = (0.35 + 0.65 * spatial_occupancy) * (
        1.0 + 0.06 * float(leaf_level_span)
    )
    c_dtt_pass = dtt_work_factor * (
        float(n_leaves * same_l1) * 2.4 + float(n_boxes * l2_slots) * 0.85
    )
    # Dual-tree caches its frontier lists on the plan across repeated RHS on
    # the same tree, while paying per-RHS level slicing.
    cost_dtt = c_dtt_pass + float(r_hint - 1) * (0.30 * c_dtt_pass)

    # 3) explicit_csr (amortizes build across multi-RHS when within VRAM cap)
    vram_cap = (
        int(max_vram_bytes)
        if max_vram_bytes is not None
        else _EXPLICIT_CSR_SOFT_CAP_BYTES
    )
    csr_blocked_by_vram = (
        max_vram_bytes is not None and est_total_csr > int(max_vram_bytes)
    )
    csr_eligible = (
        n_boxes <= _EXPLICIT_CSR_MAX_BOXES and est_total_csr <= vram_cap
    )
    if csr_eligible:
        base_build = c_morton_per_rhs if is_balanced else c_dtt_pass
        # Materializing + sorting all 4 CSR lists amortizes over repeated RHS;
        # each subsequent solve then pays near-zero CSR lookup overhead.
        c_csr_build = 2.6 * min(base_build, c_dtt_pass)
        c_csr_apply = 0.06 * (
            float(n_leaves * same_l1) + float(n_boxes * l2_slots) * 0.25
        )
        cost_csr = c_csr_build + float(r_hint) * c_csr_apply
    else:
        cost_csr = math.inf

    return (
        {
            "implicit_morton": float(cost_morton),
            "dual_tree": float(cost_dtt),
            "explicit_csr": float(cost_csr),
        },
        csr_blocked_by_vram,
    )


def build_traversal_plan(
    geom: NativeTreeGeometry,
    *,
    mode: TraversalMode = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
    prefer_device_traversal: bool = False,
    device_backend: Any = "auto",
    device_tree: Any | None = None,
    cooperative_order: int | None = None,
    cooperative_theta: float | None = None,
) -> TraversalPlan:
    """Build a unified ``TraversalPlan`` selecting or honoring *mode*.

    Parameters
    ----------
    geom:
        Raw native tree geometry (no ``boxtree`` dependency).
    mode:
        One of ``"colleague"``, ``"cooperative_dual_tree"``,
        ``"implicit_morton"``, ``"dual_tree"``, ``"explicit_csr"``,
        or ``"auto"``.
    queue:
        Optional PyOpenCL ``CommandQueue``; when given, Loopty OpenCL kernels
        run on the device.
    transform:
        Loopty schedule transform hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    n_rhs_hint:
        Expected number of right-hand sides / matvecs reusing this traversal.
        Used by the ``"auto"`` cost model to amortize ``"explicit_csr"`` setup
        over repeated applies when within *max_vram_bytes*.
    max_vram_bytes:
        Optional VRAM budget in bytes used by ``"auto"`` mode.
    prefer_device_traversal:
        When ``True`` and ``mode="auto"``, selects the Wave-16 device-resident
        strategies: Stage 2 ``"colleague"`` for uniform / 2:1-balanced trees
        and Stage 3 ``"cooperative_dual_tree"`` for deeply unbalanced non-2:1
        trees (``max_level_jump >= 2``).
    device_backend:
        Backend selector (``"auto"``, ``"loopty-c"``, ``"opencl"``, ``"numpy"``)
        used when constructing Stage-2 ``ColleagueTable`` or Stage-3
        ``DeviceCooperativeDualTree`` structures.
    device_tree:
        Optional Stage-1 :class:`~volumential._runtime.device_traversal.DeviceTree`
        carrying sorted particle ranges for Stage-3 cooperative evaluation.
    cooperative_order:
        Optional multipole order override for Stage-3 cooperative evaluation.
    cooperative_theta:
        Optional MAC opening angle override for Stage-3 cooperative evaluation.
    """
    valid_modes = (
        "colleague",
        "cooperative_dual_tree",
        "implicit_morton",
        "dual_tree",
        "explicit_csr",
        "auto",
    )
    if mode not in valid_modes:
        raise ValueError(f"unknown traversal mode={mode!r}")

    if device_tree is not None and (
        int(device_tree.dim) != geom.dim
        or int(device_tree.n_boxes) != geom.n_boxes
        or int(device_tree.n_levels) != geom.n_levels
        or not np.array_equal(device_tree.levels, geom.box_levels)
        or (
            geom.parent_box_ids is not None
            and not np.array_equal(device_tree.parents, geom.parent_box_ids)
        )
    ):
        raise ValueError(
            "Supplied device_tree does not match geom topology/box numbering"
        )

    morton_table = build_morton_hash_table(
        geom, queue=queue, transform=transform
    )
    is_balanced, max_jump = _check_balance_and_max_jump(geom, morton_table)
    leaf_level_span, spatial_occupancy = _tree_topology_metrics(geom)

    est_l1_bytes = 4 * (geom.n_leaves * (3**geom.dim) + geom.n_leaves + 1)
    est_l2_bytes = 4 * (
        geom.n_boxes * ((6**geom.dim) - (3**geom.dim)) + geom.n_boxes + 1
    )
    est_total_csr = est_l1_bytes + est_l2_bytes
    per_case_peak = 12 * geom.n_leaves

    costs, csr_blocked_by_vram = _estimate_traversal_mode_costs(
        geom,
        is_balanced=is_balanced,
        leaf_level_span=leaf_level_span,
        spatial_occupancy=spatial_occupancy,
        est_total_csr=est_total_csr,
        n_rhs_hint=n_rhs_hint,
        max_vram_bytes=max_vram_bytes,
    )

    resolved: ResolvedTraversalMode
    if mode == "colleague":
        if not is_balanced:
            raise ValueError(
                f"mode='colleague' requires a 2:1-balanced tree "
                f"(got max_level_jump={max_jump}); use "
                f"mode='cooperative_dual_tree' or mode='dual_tree' for "
                f"deeply unbalanced trees"
            )
        resolved = "colleague"
        reason = "explicitly requested Stage-2 colleague[3^d] zero-hash mode"
    elif mode == "cooperative_dual_tree":
        resolved = "cooperative_dual_tree"
        reason = (
            "explicitly requested Stage-3 32-lane cooperative_dual_tree mode"
        )
    elif mode == "implicit_morton":
        if not is_balanced:
            raise ValueError(
                f"mode='implicit_morton' requires a 2:1-balanced tree "
                f"(got max_level_jump={max_jump}); use mode='dual_tree' or "
                f"mode='auto' for deeply unbalanced trees"
            )
        resolved = "implicit_morton"
        reason = "explicitly requested implicit_morton zero-CSR mode"
    elif mode == "dual_tree":
        resolved = "dual_tree"
        reason = "explicitly requested zero-CSR dual_tree mode"
    elif mode == "explicit_csr":
        resolved, reason = (
            "explicit_csr",
            "explicitly requested Morton-built explicit_csr mode",
        )
    elif prefer_device_traversal:
        if is_balanced:
            est_colleague_bytes = (
                4 * (3**geom.dim) * geom.n_boxes * (2 if queue is not None else 1)
            )
            if (
                max_vram_bytes is not None
                and est_colleague_bytes > int(max_vram_bytes)
            ):
                resolved = "implicit_morton"
                reason = (
                    f"colleague[3^d] working set ({est_colleague_bytes} B) "
                    f"exceeds max_vram_bytes ({max_vram_bytes} B); falling back "
                    f"to zero-CSR implicit_morton"
                )
            else:
                resolved = "colleague"
                reason = (
                    f"Stage-4 auto dispatcher selected Stage-2 colleague[3^d] "
                    f"for 2:1-balanced tree (leaf_level_span={leaf_level_span}, "
                    f"max_level_jump={max_jump})"
                )
        elif device_tree is not None:
            resolved = "cooperative_dual_tree"
            reason = (
                f"Stage-4 auto dispatcher selected Stage-3 32-lane "
                f"cooperative_dual_tree for deeply unbalanced non-2:1 tree "
                f"(max_level_jump={max_jump} >= 2)"
            )
        else:
            resolved = "dual_tree"
            reason = (
                f"deeply unbalanced non-2:1 tree (max_level_jump={max_jump} >= 2) "
                f"without DeviceTree particle storage; selected list-only dual_tree"
            )
    else:
        # Cost-model-driven auto selection across implicit_morton, dual_tree,
        # and explicit_csr respecting 2:1 balance and max_vram_bytes.
        resolved = min(
            ("implicit_morton", "dual_tree", "explicit_csr"),
            key=lambda m: costs[m],
        )
        if not is_balanced and resolved == "dual_tree":
            reason = (
                f"deeply unbalanced tree (max_level_jump={max_jump} >= 2) "
                f"requires dual_tree traversal"
            )
        elif resolved == "explicit_csr":
            reason = (
                f"cost model selected explicit_csr (n_boxes={geom.n_boxes}, "
                f"n_rhs_hint={n_rhs_hint}, csr={est_total_csr} B)"
            )
        elif resolved == "dual_tree":
            if csr_blocked_by_vram:
                reason = (
                    f"explicit CSR ({est_total_csr} B) exceeds max_vram_bytes "
                    f"({max_vram_bytes} B); cost model selected dual_tree "
                    f"(leaf_level_span={leaf_level_span}, "
                    f"occupancy={spatial_occupancy:.3f})"
                )
            else:
                reason = (
                    f"deeply adaptive/clustered tree "
                    f"(leaf_level_span={leaf_level_span}, "
                    f"occupancy={spatial_occupancy:.3f}); "
                    f"cost model selected dual_tree"
                )
        elif csr_blocked_by_vram:
            reason = (
                f"explicit CSR ({est_total_csr} B) exceeds max_vram_bytes "
                f"({max_vram_bytes} B); using zero-CSR implicit_morton"
            )
        else:
            reason = (
                f"2:1-balanced tree (leaf_level_span={leaf_level_span}, "
                f"occupancy={spatial_occupancy:.3f}) using zero-CSR "
                f"implicit_morton hash + per-case compactor"
            )

    explicit_csr: ExplicitCSRLists | None = None
    colleague_table: Any | None = None
    cooperative_evaluator: Any | None = None
    l1_bytes, l2_bytes, total_csr_bytes = est_l1_bytes, est_l2_bytes, est_total_csr
    if resolved == "explicit_csr":
        explicit_csr = _build_explicit_csr_from_plan(
            geom, morton_table, is_balanced, queue=queue, transform=transform
        )
        l1_bytes = int(
            explicit_csr.list1_targets.nbytes
            + explicit_csr.list1_starts.nbytes
            + explicit_csr.list1_lists.nbytes
        )
        l2_bytes = int(
            explicit_csr.list2_targets.nbytes
            + explicit_csr.list2_starts.nbytes
            + explicit_csr.list2_lists.nbytes
        )
        total_csr_bytes = explicit_csr.nbytes
    elif resolved == "colleague":
        from volumential._runtime.device_traversal import build_colleague_table

        colleague_table = build_colleague_table(
            device_tree if device_tree is not None else geom,
            backend=device_backend,
            queue=queue,
            transform=transform,
        )
    elif resolved == "cooperative_dual_tree" and device_tree is not None:
        from volumential._runtime.device_traversal import (
            DeviceCooperativeDualTree,
        )

        cooperative_evaluator = DeviceCooperativeDualTree(
            device_tree,
            order=cooperative_order,
            theta=cooperative_theta,
            backend=device_backend,
            queue=queue,
            transform=transform,
        )

    denom = max(1, morton_table.nbytes + per_case_peak)
    cost_items = tuple(
        (m, costs[m]) for m in ("implicit_morton", "dual_tree", "explicit_csr")
    )
    report = TraversalMemoryReport(
        geom.n_boxes,
        geom.n_leaves,
        geom.dim,
        is_balanced,
        max_jump,
        resolved,
        reason,
        morton_table.nbytes,
        per_case_peak,
        l1_bytes,
        l2_bytes,
        total_csr_bytes,
        float(total_csr_bytes) / float(denom),
        leaf_level_span=leaf_level_span,
        spatial_occupancy=spatial_occupancy,
        mode_cost_estimates=cost_items,
    )
    return TraversalPlan(
        geom,
        mode,
        resolved,
        morton_table,
        report,
        explicit_csr=explicit_csr,
        queue=queue,
        transform=transform,
        colleague_table=colleague_table,
        cooperative_evaluator=cooperative_evaluator,
        device_tree=device_tree,
    )


def extract_subtree_halos(
    geom: NativeTreeGeometry,
    chunks: Iterable[Any],
    *,
    plan: TraversalPlan | None = None,
    ordering: Literal["morton", "raw"] = "morton",
    queue: Any | None = None,
    scopes: Iterable[str] | None = None,
    precomputed_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[SubtreeHaloSpec]:
    """Compute thin List-1/2/3/4 surface halos for Morton-ordered subtree chunks.

    Each chunk ``[start_box : end_box)`` owns a contiguous slice of the box
    ordering (depth-first spatial Morton order by default). When *plan*
    already carries ``explicit_csr``, halos are sliced directly from CSR in
    linear time; otherwise 2:1-balanced trees query the compact Morton hash
    table directly without materializing whole-tree CSR.

    When *scopes* is specified (a subset of ``{"list1", "list2", "list3",
    "list4"}``), only the requested interaction lists are extracted while
    unrequested halo arrays remain empty, avoiding costly List-2 queries when
    only List-1 halos are needed.
    """
    active_scopes = _validate_halo_options(ordering, scopes)
    active_plan = (
        build_traversal_plan(geom, mode="auto", queue=queue)
        if plan is None
        else plan
    )
    return _extract_subtree_halos_for_plan(
        geom,
        chunks,
        active_plan,
        ordering=ordering,
        queue=queue,
        active_scopes=active_scopes,
        precomputed_pairs=precomputed_pairs,
    )
