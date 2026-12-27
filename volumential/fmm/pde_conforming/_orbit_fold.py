# SPDX-License-Identifier: MIT
"""Folded List 1 apply for orbit-resident PDE-conforming tables.

The orbit plan (:mod:`.kernels`) stores one matrix per canonical orbit and one
axis permutation and reflection per box pair. This module writes the axis
permutation into a copy of the matrix. What is left per pair is a reflection,
and pairs that differ only by a reflection share their products in
:class:`~volumential.fmm.list1_fold.List1FoldPlan`. The same rule serves the
three size relations: equal boxes, finer sources and coarser sources.

The permuted copies need more memory than the canonical orbits, since one
orbit gives up to six orientations.
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from volumential.fmm.list1_fold import (
    FoldPattern,
    List1FoldPlan,
    List1FoldUnsupportedError,
    auto_folds_orbit_tables,
    parity_sign,
)
from volumential.fmm.pde_conforming._native_c import (
    _get_orbit_plan_host,
    _get_orbit_tables_host,
    _maybe_add_disp_mass_native_c,
    _OrbitTablesHostMirror,
    _ParityMatHost,
)
from volumential.fmm.pde_conforming.config import PDEConformingConfig


#: A stream threshold below this many bytes asks for streamed tables in any case.
#: The engine uses the same limit when it chooses orbit-resident tables.
_FORCED_STREAM_BYTES: int = 1024


def wants_orbit_fold(
    config: PDEConformingConfig,
    *,
    dim: int,
    quad_order: int,
    dtype: Any,
    precision_mode: str,
    pure_modes: bool,
) -> bool:
    """Decide ``config.list1_fold`` for one engine; raise if ``True`` cannot be met.

    :arg pure_modes: whether the active source modes are a subset of the
        Chebyshev modes, which orbit-resident tables need.
    """
    choice = config.list1_fold
    if choice is False:
        return False
    if choice == "auto" and config.effective_backend != "loopty-c":
        # Not timed on a GPU yet.
        return False
    if (
        choice == "auto"
        and config.orbit_resident_tables is not True
        and int(config.list1_stream_threshold_bytes) < _FORCED_STREAM_BYTES
    ):
        # The user forces streaming; resident orbit tables would override that.
        return False
    reason = None
    if config.orbit_resident_tables is False:
        reason = "it needs orbit-resident tables"
    elif precision_mode == "fp16":
        reason = "it does not read fp16 tables; use precision='fp32' or 'fp64'"
    elif not pure_modes:
        reason = (
            "the stripped source modes of this kernel are not single Chebyshev "
            "modes; try strip_muted=False"
        )
    if reason is not None:
        if choice is True:
            raise List1FoldUnsupportedError(
                f"the folded List 1 is not available: {reason}"
            )
        return False
    return choice is True or auto_folds_orbit_tables(
        dim=dim, quad_order=quad_order, dtype=dtype
    )


def _dense(mat: _ParityMatHost) -> np.ndarray:
    out = np.zeros((mat.n_out, mat.n_in), dtype=mat.mat_vals.dtype)
    rows = np.repeat(np.arange(mat.n_out), np.diff(mat.row_starts))
    out[rows, mat.col_idx[: rows.size]] = mat.mat_vals[: rows.size]
    return out


def _orbit_matrix(tables: _OrbitTablesHostMirror, oid: int) -> np.ndarray | None:
    """Return the ``(n_src, n_tgt)`` matrix of one orbit, ``None`` if it is zero."""
    if oid in tables.svd_ranks:
        if tables.svd_ranks[oid] <= 0:
            return None
        assert tables.svd_orbs is not None
        u_orb, v_orb = tables.svd_orbs[oid]
        return u_orb @ v_orb
    if tables.T_orbits is not None and oid in tables.T_orbits:
        return tables.T_orbits[oid]
    if tables.T_orbits_packed is not None:
        return tables.T_orbits_packed[oid]
    raise List1FoldUnsupportedError(
        "the folded List 1 does not read fp16 tables; use precision='fp32' or "
        "'fp64', or list1_fold=False"
    )


def _permuted_codes(
    src_par: np.ndarray,
    src_perm: np.ndarray,
    tgt_par: np.ndarray,
    tgt_perm: np.ndarray | None,
) -> list[tuple[int, float]]:
    """Return for every reflection code its image and sign in the permuted frame.

    Before the permutation a pair is ``D(b) T D(b)`` between permuted modes. The
    returned ``(b', c)`` satisfy ``permute(D(b) T D(b)) = c D(b') T' D(b')``.
    """
    codes = np.arange(8)
    s_old = parity_sign(codes[:, None], src_par[None, :])
    s_new = parity_sign(codes[:, None], src_par[src_perm][None, :])
    if tgt_perm is None:
        links = (np.arange(tgt_par.size), np.arange(tgt_par.size))
    else:
        links = np.nonzero(np.abs(tgt_perm) > 1.0e-10 * np.abs(tgt_perm).max())
    t_old = parity_sign(codes[:, None], tgt_par[links[1]][None, :])
    t_new = parity_sign(codes[:, None], tgt_par[links[0]][None, :])
    out: list[tuple[int, float]] = []
    for b in range(8):
        for b_new in range(8):
            s = s_old[b] * s_new[b_new]
            t = t_old[b] * t_new[b_new]
            if np.all(s == s[0]) and np.all(t == t[0]):
                out.append((b_new, float(s[0] * t[0])))
                break
        else:
            raise List1FoldUnsupportedError(
                "a mode permutation of the orbit tables mixes parity classes"
            )
    return out


class OrbitFold:
    """Folded apply of one ``(orbit tables, orbit plan)`` pair."""

    def __init__(
        self, queue: Any, orbit_tables: Any, orbit_plan: Any, dtype: Any
    ) -> None:
        tables = _get_orbit_tables_host(queue, orbit_tables)
        plan = _get_orbit_plan_host(queue, orbit_plan)
        dt = np.dtype(dtype)
        if tables.uses_fp16:
            raise List1FoldUnsupportedError(
                "the folded List 1 does not read fp16 tables; use "
                "precision='fp32' or 'fp64', or list1_fold=False"
            )
        src_par = tables.src_par.astype(np.int64)
        tgt_par = tables.tgt_par.astype(np.int64)
        self.n_tboxes = plan.n_tboxes
        n_sbox = 0
        parts: dict[tuple[int, int], list[Any]] = {}
        for tf_id, steps in plan.steps_by_tgt_tf:
            for step in steps:
                if step.n_pairs <= 0:
                    continue
                n_sbox = max(n_sbox, int(step.sbox_idx[: step.n_pairs].max()) + 1)
                key = (tf_id, int(step.perm_idx))
                parts.setdefault(key, []).append(step)
        patterns: list[FoldPattern] = []
        for (tf_id, perm_idx), steps in parts.items():
            perm = tables.src_perm_rows[perm_idx].astype(np.int64)
            t_mat = tables.tgt_perm_mats[tf_id] if tf_id != 0 else None
            t_perm = None if t_mat is None else _dense(t_mat)
            codes = _permuted_codes(src_par, perm, tgt_par, t_perm)
            by_orbit: dict[int, list[Any]] = {}
            for step in steps:
                by_orbit.setdefault(int(step.orbit_id), []).append(step)
            for oid, group in by_orbit.items():
                mat = _orbit_matrix(tables, oid)
                if mat is None:
                    continue
                turned = np.empty(mat.shape, dtype=dt)
                turned[perm] = mat if t_perm is None else mat @ t_perm.T
                images = [codes[int(s.b_code) & 7] for s in group]
                patterns.append(
                    FoldPattern(
                        matrix=turned,
                        tbox=np.concatenate(
                            [s.tbox_idx[: s.n_pairs] for s in group]
                        ),
                        sbox=np.concatenate(
                            [s.sbox_idx[: s.n_pairs] for s in group]
                        ),
                        code=np.concatenate(
                            [
                                np.full(s.n_pairs, b, dtype=np.int64)
                                for s, (b, _) in zip(group, images, strict=True)
                            ]
                        ),
                        scale=np.concatenate(
                            [
                                np.asarray(s.scale[: s.n_pairs]) * c
                                for s, (_, c) in zip(group, images, strict=True)
                            ]
                        ),
                    )
                )
        self.plan = List1FoldPlan(
            patterns,
            src_par,
            tgt_par,
            n_sbox=n_sbox,
            n_tbox=self.n_tboxes,
            dtype=dt,
        )

    def apply(self, src: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Write the target modes to the first ``n_tboxes`` rows of *out*."""
        self.plan.apply(src[: self.plan.n_sbox], out[: self.n_tboxes])
        return out

    @property
    def nbytes(self) -> int:
        """Host bytes of the packed matrices, index arrays and work arrays."""
        return self.plan.nbytes

    @property
    def device_bytes(self) -> int:
        """Bytes of the copies in OpenCL buffers."""
        return self.plan.device_bytes


def get_orbit_fold(
    queue: Any, orbit_tables: Any, orbit_plan: Any, dtype: Any
) -> OrbitFold:
    """Return the folded apply of *orbit_plan*, built on the first call and kept."""
    cached = getattr(orbit_plan, "_list1_fold", None)
    if cached is not None and cached.plan.dtype == np.dtype(dtype):
        return cached
    fold = OrbitFold(queue, orbit_tables, orbit_plan, dtype)
    with contextlib.suppress(Exception):
        object.__setattr__(orbit_plan, "_list1_fold", fold)
    return fold


def run_folded_orbit_list1_native_c(
    src_l2: np.ndarray,
    orbit_tables: Any,
    orbit_plan: Any,
    u_h: np.ndarray,
    *,
    queue: Any = None,
    box_disp_mass: np.ndarray | None = None,
    csr_starts: np.ndarray | None = None,
    pair_sbox: np.ndarray | None = None,
    n_pairs: int = 0,
) -> np.ndarray:
    """Folded counterpart of :func:`._native_c.run_orbit_resident_list1_native_c`."""
    if u_h.size == 0:
        return u_h
    fold = get_orbit_fold(queue, orbit_tables, orbit_plan, u_h.dtype)
    fold.apply(src_l2, u_h)
    _maybe_add_disp_mass_native_c(
        u_h, fold.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def run_folded_orbit_list1(
    queue: Any,
    src_dev: Any,
    orbit_tables: Any,
    orbit_plan: Any,
    u_dev: Any,
    *,
    backend: str | None = None,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Any = None,
) -> Any:
    """Folded List 1 on device arrays with one or several right-hand sides.

    :arg src_dev: ``(n_box, n_src)`` or ``(n_box, n_rhs, n_src)``.
    :arg u_dev: ``(n_row, n_tgt)`` or ``(n_row, n_rhs, n_tgt)``; the first
        ``orbit_plan.n_tboxes`` rows are overwritten.
    :arg backend: ``"loopty-c"`` runs compiled C on host copies of the arrays,
        anything else runs on *queue*.
    :returns: the last event.
    """
    import pyopencl as cl

    from volumential._runtime.device import collect_events

    fold = get_orbit_fold(queue, orbit_tables, orbit_plan, u_dev.dtype)
    plan = fold.plan
    deps = collect_events(wait_for, src_dev, u_dev)
    n_rhs = 1 if src_dev.ndim == 2 else int(src_dev.shape[1])
    src = src_dev[: plan.n_sbox].reshape(plan.n_sbox, n_rhs, plan.n_src)
    out = u_dev[: plan.n_tbox].reshape(plan.n_tbox, n_rhs, plan.n_tgt)
    if backend == "loopty-c":
        if deps:
            cl.wait_for_events(deps)
        res = plan.apply(np.ascontiguousarray(src.get(queue=queue)))
        evt = cl.enqueue_copy(
            queue, out.base_data, res, dst_offset=int(out.offset), is_blocking=True
        )
    else:
        evt = plan.apply_opencl(
            queue, src, out, transform=transform, allocator=allocator, wait_for=deps
        )
    u_dev.add_event(evt)
    return evt
