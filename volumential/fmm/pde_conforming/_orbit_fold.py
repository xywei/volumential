# SPDX-License-Identifier: MIT
"""Folded List 1 apply for orbit-resident PDE-conforming tables."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from volumential.fmm import list1_fold as _l1f
from volumential.fmm.pde_conforming import _native_c as _nc
from volumential.fmm.pde_conforming.config import PDEConformingConfig


_FORCED_STREAM_BYTES = 1024
_FP16_MSG = (
    "the folded List 1 does not read fp16 tables; use precision='fp32' or "
    "'fp64', or list1_fold=False"
)


def wants_orbit_fold(
    config: PDEConformingConfig, *, dim: int, quad_order: int, dtype: Any,
    precision_mode: str, pure_modes: bool,
) -> bool:
    """Decide ``config.list1_fold`` for one engine; raise if unmet."""
    ch = config.list1_fold
    if ch is False or (ch == "auto" and (
        config.effective_backend != "loopty-c"
        or (config.orbit_resident_tables is not True
            and int(config.list1_stream_threshold_bytes) < _FORCED_STREAM_BYTES)
    )):
        return False
    for bad, msg in (
        (config.orbit_resident_tables is False, "needs orbit-resident tables"),
        (precision_mode == "fp16", "does not read fp16 tables; use fp32/fp64"),
        (not pure_modes, "stripped source modes are not single Chebyshev modes"),
    ):
        if bad:
            if ch is True:
                raise _l1f.List1FoldUnsupportedError(f"folded List 1: {msg}")
            return False
    return ch is True or _l1f.auto_folds_orbit_tables(
        dim=dim, quad_order=quad_order, dtype=dtype
    )


def _permuted_codes(
    src_par: np.ndarray, src_perm: np.ndarray,
    tgt_par: np.ndarray, tgt_perm: np.ndarray | None,
) -> list[tuple[int, float]]:
    """Return image ``(code, sign)`` in the permuted frame per reflection."""
    c = np.arange(8)[:, None]
    s_o = _l1f.parity_sign(c, src_par[None, :])
    s_n = _l1f.parity_sign(c, src_par[src_perm][None, :])
    lk = (
        (np.arange(tgt_par.size),) * 2 if tgt_perm is None
        else np.nonzero(np.abs(tgt_perm) > 1e-10 * np.abs(tgt_perm).max())
    )
    t_o = _l1f.parity_sign(c, tgt_par[lk[1]][None, :])
    t_n = _l1f.parity_sign(c, tgt_par[lk[0]][None, :])
    out: list[tuple[int, float]] = []
    for b in range(8):
        found = next(
            ((bn, float(s_o[b, 0] * s_n[bn, 0] * t_o[b, 0] * t_n[bn, 0]))
             for bn in range(8)
             if np.all(s_o[b] * s_n[bn] == s_o[b, 0] * s_n[bn, 0])
             and np.all(t_o[b] * t_n[bn] == t_o[b, 0] * t_n[bn, 0])),
            None,
        )
        if found is None:
            raise _l1f.List1FoldUnsupportedError("mode perm mixes parity classes")
        out.append(found)
    return out


class OrbitFold:
    """Folded apply of one ``(orbit tables, orbit plan)`` pair."""

    def __init__(
        self, queue: Any, orbit_tables: Any, orbit_plan: Any, dtype: Any
    ) -> None:
        """Build a :class:`List1FoldPlan` from orbit tables and orbit plan."""
        tbl = _nc._get_orbit_tables_host(queue, orbit_tables)
        plan, dt = _nc._get_orbit_plan_host(queue, orbit_plan), np.dtype(dtype)
        if tbl.uses_fp16:
            raise _l1f.List1FoldUnsupportedError(_FP16_MSG)
        src_p, tgt_p = tbl.src_par.astype(np.int64), tbl.tgt_par.astype(np.int64)
        self.n_tboxes, n_sbox = plan.n_tboxes, 0
        parts: dict[tuple[int, int], dict[int, list[Any]]] = {}
        for tf_id, steps in plan.steps_by_tgt_tf:
            for s in steps:
                if s.n_pairs > 0:
                    n_sbox = max(n_sbox, int(s.sbox_idx[: s.n_pairs].max()) + 1)
                    parts.setdefault((tf_id, int(s.perm_idx)), {}).setdefault(
                        int(s.orbit_id), []
                    ).append(s)
        patterns: list[_l1f.FoldPattern] = []
        for (tf_id, p_idx), by_orb in parts.items():
            perm = tbl.src_perm_rows[p_idx].astype(np.int64)
            tm = tbl.tgt_perm_mats[tf_id] if tf_id != 0 else None
            t_perm = None
            if tm is not None:
                t_perm = np.zeros((tm.n_out, tm.n_in), tm.mat_vals.dtype)
                rows = np.repeat(np.arange(tm.n_out), np.diff(tm.row_starts))
                t_perm[rows, tm.col_idx[: rows.size]] = tm.mat_vals[: rows.size]
            codes = _permuted_codes(src_p, perm, tgt_p, t_perm)
            for oid, grp in by_orb.items():
                if oid in tbl.svd_ranks:
                    if tbl.svd_ranks[oid] <= 0:
                        continue
                    assert tbl.svd_orbs is not None
                    mat = tbl.svd_orbs[oid][0] @ tbl.svd_orbs[oid][1]
                elif tbl.T_orbits is not None and oid in tbl.T_orbits:
                    mat = tbl.T_orbits[oid]
                elif tbl.T_orbits_packed is not None:
                    mat = tbl.T_orbits_packed[oid]
                else:
                    raise _l1f.List1FoldUnsupportedError(_FP16_MSG)
                turned = np.empty(mat.shape, dtype=dt)
                turned[perm] = mat if t_perm is None else mat @ t_perm.T
                imgs = [codes[int(s.b_code) & 7] for s in grp]
                patterns.append(_l1f.FoldPattern(
                    matrix=turned,
                    tbox=np.concatenate([s.tbox_idx[: s.n_pairs] for s in grp]),
                    sbox=np.concatenate([s.sbox_idx[: s.n_pairs] for s in grp]),
                    code=np.concatenate([
                        np.full(s.n_pairs, b, np.int64)
                        for s, (b, _) in zip(grp, imgs, strict=True)
                    ]),
                    scale=np.concatenate([
                        np.asarray(s.scale[: s.n_pairs]) * c
                        for s, (_, c) in zip(grp, imgs, strict=True)
                    ]),
                ))
        self.plan = _l1f.List1FoldPlan(
            patterns, src_p, tgt_p, n_sbox=n_sbox, n_tbox=self.n_tboxes, dtype=dt
        )

    def apply(self, src: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Write target modes to the first ``n_tboxes`` rows of *out*."""
        self.plan.apply(src[: self.plan.n_sbox], out[: self.n_tboxes])
        return out

    @property
    def nbytes(self) -> int:
        """Host bytes of packed matrices, index arrays, and work arrays."""
        return self.plan.nbytes

    @property
    def device_bytes(self) -> int:
        """Bytes of the copies in OpenCL buffers."""
        return self.plan.device_bytes


def get_orbit_fold(
    queue: Any, orbit_tables: Any, orbit_plan: Any, dtype: Any
) -> OrbitFold:
    """Return cached folded apply of *orbit_plan* for *dtype*."""
    cached = getattr(orbit_plan, "_list1_fold", None)
    if cached is not None and cached.plan.dtype == np.dtype(dtype):
        return cached
    fold = OrbitFold(queue, orbit_tables, orbit_plan, dtype)
    with contextlib.suppress(Exception):
        object.__setattr__(orbit_plan, "_list1_fold", fold)
    return fold


def run_folded_orbit_list1_native_c(
    src_l2: np.ndarray, orbit_tables: Any, orbit_plan: Any, u_h: np.ndarray, *,
    queue: Any = None, box_disp_mass: np.ndarray | None = None,
    csr_starts: np.ndarray | None = None, pair_sbox: np.ndarray | None = None,
    n_pairs: int = 0,
) -> np.ndarray:
    """Folded counterpart of :func:`._native_c.run_orbit_resident_list1_native_c`."""
    if u_h.size == 0:
        return u_h
    fold = get_orbit_fold(queue, orbit_tables, orbit_plan, u_h.dtype)
    fold.apply(src_l2, u_h)
    _nc._maybe_add_disp_mass_native_c(
        u_h, fold.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def run_folded_orbit_list1(
    queue: Any, src_dev: Any, orbit_tables: Any, orbit_plan: Any, u_dev: Any, *,
    backend: str | None = None, transform: str = "auto",
    allocator: Any = None, wait_for: Any = None,
) -> Any:
    """Folded List 1 on device arrays with one or several right-hand sides."""
    import pyopencl as cl

    from volumential._runtime.device import collect_events

    plan = get_orbit_fold(queue, orbit_tables, orbit_plan, u_dev.dtype).plan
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
