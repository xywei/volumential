# SPDX-License-Identifier: MIT
"""Loopty-compiled dense and hybrid CSR surface BIE near-field evaluators."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm._bie_common.dispatch import (
    as_f64,
    as_i32,
    make_rows as _make_rows,
    rc_pair as _rc_pair,
    split_f64 as _split_f64,
)
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.compressed_bbq import CompressedBBQOperator
from volumential.fmm.fast_surface_bie._backend import (
    LowRankFormat,
    _expand_block_to_dense,
    _is_full_index,
    compiled_backend_available,
)


@dataclass(frozen=True)
class CompiledNearFieldStats:
    """Storage, block-mix, and FLOP counts for a compiled near-field evaluator."""

    mode: str
    is_complex: bool
    n_panels: int
    n_b: int
    n_dense_blocks: int
    n_uv_blocks: int
    n_row_id_blocks: int
    storage_scalars: int
    storage_mb: float
    apply_flops: int
    mean_low_rank: float
    pack_ms: float


def _bind_dense_csr_stage(
    blk_src_rows: Any, blk_id_rows: Any, blocks_t_re: np.ndarray,
    blocks_t_im: np.ndarray, x_re: np.ndarray, x_im: np.ndarray | None,
    y_re: np.ndarray, y_im: np.ndarray | None, *, is_cplx: bool, parallel: bool,
) -> Any:
    """Bind a single real or complex ``dense_csr_apply`` Loopty stage."""
    dt = "<c16" if is_cplx else "<f8"
    return _surface_bie_kernel("dense_csr_apply", dt, parallel=parallel).bind(
        blk_src=blk_src_rows, blk_id=blk_id_rows,
        **_rc_pair("blocks_t", blocks_t_re, blocks_t_im, is_cplx),
        **_rc_pair("x", x_re, x_im, is_cplx),
        **_rc_pair("y", y_re, y_im, is_cplx),
    )


def _bind_uv_csr_stages(
    mode_src: np.ndarray, mode_id_rows: Any, v_re: np.ndarray, v_im: np.ndarray,
    ut_re: np.ndarray, ut_im: np.ndarray, x_re: np.ndarray, x_im: np.ndarray | None,
    y_re: np.ndarray, y_im: np.ndarray | None, *,
    is_cplx: bool, par: bool, par_proj: bool,
) -> list[Any]:
    """Bind ``mode_v_proj`` + ``uv_modes_csr_accum`` stages."""
    dt, n_m = ("<c16" if is_cplx else "<f8"), int(mode_src.size)
    z_re = np.empty(n_m, dtype=np.float64)
    z_im = np.empty(n_m, dtype=np.float64) if is_cplx else None
    return [
        _surface_bie_kernel("mode_v_proj", dt, parallel=par_proj).bind(
            mode_src=mode_src, **_rc_pair("v_modes", v_re, v_im, is_cplx),
            **_rc_pair("x", x_re, x_im, is_cplx),
            **_rc_pair("z", z_re, z_im, is_cplx),
        ),
        _surface_bie_kernel("uv_modes_csr_accum", dt, parallel=par).bind(
            mode_id=mode_id_rows, **_rc_pair("u_t_modes", ut_re, ut_im, is_cplx),
            **_rc_pair("z", z_re, z_im, is_cplx),
            **_rc_pair("y", y_re, y_im, is_cplx),
        ),
    ]


def _pack_uv_mode_csr(
    n_p: int, n_b: int, is_cplx: bool, uv_ptr: np.ndarray, uv_src: np.ndarray,
    uv_rank: np.ndarray, uv_u_off: np.ndarray, uv_u_re: np.ndarray,
    uv_u_im: np.ndarray, *, make_rows_fn: Any = _make_rows,
) -> tuple[int, np.ndarray, Any, np.ndarray, np.ndarray]:
    """Build flat mode-indexed UV CSR views shared by Surface BIE and BBQ."""
    n_m = int(np.sum(uv_rank)) if uv_rank.size > 0 else 0
    if n_m <= 0:
        emp = np.empty((0, n_b), dtype=np.float64)
        return 0, np.empty(0, dtype=np.int32), None, emp, emp
    m_src = as_i32(np.repeat(uv_src, uv_rank))
    m_src.setflags(write=False)
    ut_re = np.empty((n_m, n_b), dtype=np.float64)
    ut_im = np.empty((n_m, n_b), dtype=np.float64) if is_cplx else np.empty((0, n_b))
    m_ptr, pos = np.zeros(n_p + 1, dtype=np.int32), 0
    for i in range(n_p):
        m_ptr[i] = pos
        for k in range(int(uv_ptr[i]), int(uv_ptr[i + 1])):
            r, uo = int(uv_rank[k]), int(uv_u_off[k])
            ut_re[pos : pos + r] = uv_u_re[uo : uo + n_b * r].reshape(n_b, r).T
            if is_cplx:
                ut_im[pos : pos + r] = uv_u_im[uo : uo + n_b * r].reshape(n_b, r).T
            pos += r
    m_ptr[n_p] = pos
    rows = make_rows_fn(m_ptr, np.arange(n_m, dtype=np.int32))
    return n_m, m_src, rows, ut_re, ut_im


def _run_bound_stages(
    vec: np.ndarray, n_p: int, n_b: int, is_cplx: bool, plan: tuple[Any, ...],
    *, zero_y: bool,
) -> np.ndarray:
    """Copy ``vec`` into staged buffers, run compiled stages, return result."""
    x_re, x_im, y_re, y_im, stages = plan
    if is_cplx:
        xc = np.ascontiguousarray(vec, dtype=np.complex128).reshape(n_p, n_b)
        np.copyto(x_re, xc.real)
        np.copyto(x_im, xc.imag)
        if zero_y:
            y_re.fill(0.0)
            y_im.fill(0.0)
        for fn in stages:
            fn()
        return (y_re + 1j * y_im).reshape(n_p * n_b)
    np.copyto(x_re, as_f64(vec).reshape(n_p, n_b))
    if zero_y:
        y_re.fill(0.0)
    for fn in stages:
        fn()
    return y_re.reshape(n_p * n_b).copy()


def _pack_dense_per_target(
    per_target: list[dict[int, np.ndarray]], n_p: int, n_b: int, dt: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-target dict of dense ``(n_b, n_b)`` blocks into CSR."""
    n_d = sum(len(d) for d in per_target)
    row_ptr = np.zeros(n_p + 1, dtype=np.int32)
    src, blks = np.empty(n_d, dtype=np.int32), np.empty((n_d, n_b, n_b), dtype=dt)
    pos = 0
    for i, d in enumerate(per_target):
        row_ptr[i] = pos
        for j in sorted(d):
            src[pos], blks[pos] = j, d[j]
            pos += 1
    row_ptr[n_p] = pos
    return row_ptr, src, blks


def _op_is_complex(op: CompressedBBQOperator) -> bool:
    """Return True if any self or near block in ``op`` has complex dtype."""
    return bool(
        np.iscomplexobj(op.self_blocks)
        or any(
            np.iscomplexobj(b.u_factor)
            or (b.v_factor is not None and np.iscomplexobj(b.v_factor))
            for b in op.near_blocks
        )
    )


def _pack_uv_csr_lists(
    uv_per_tgt: list[list[tuple[int, np.ndarray, np.ndarray]]],
    n_p: int, dt: np.dtype[Any], is_cplx: bool, *, u_first: bool = False,
) -> tuple[np.ndarray, ...]:
    """Pack per-target low-rank ``(j, V, U)`` or ``(j, U, V)`` into UV CSR."""
    n_uv = sum(len(lst) for lst in uv_per_tgt)
    row_ptr = np.zeros(n_p + 1, dtype=np.int32)
    src, rank = np.empty(n_uv, dtype=np.int32), np.empty(n_uv, dtype=np.int32)
    v_off, u_off = np.empty(n_uv, dtype=np.int64), np.empty(n_uv, dtype=np.int64)
    v_buf = np.empty(
        sum((b if u_first else a).size for lst in uv_per_tgt for _, a, b in lst),
        dtype=dt,
    )
    u_buf = np.empty(
        sum((a if u_first else b).size for lst in uv_per_tgt for _, a, b in lst),
        dtype=dt,
    )
    pos = vo = uo = 0
    for i, lst in enumerate(uv_per_tgt):
        row_ptr[i] = pos
        for j, a_arr, b_arr in lst:
            u_arr, v_arr = (a_arr, b_arr) if u_first else (b_arr, a_arr)
            src[pos], rank[pos], v_off[pos], u_off[pos] = (
                j, int(v_arr.shape[0]), vo, uo
            )
            v_buf[vo : vo + v_arr.size] = v_arr.ravel()
            u_buf[uo : uo + u_arr.size] = u_arr.ravel()
            vo += v_arr.size
            uo += u_arr.size
            pos += 1
    row_ptr[n_p] = pos
    vr, vi = _split_f64(v_buf, is_cplx)
    ur, ui = _split_f64(u_buf, is_cplx)
    return row_ptr, src, rank, v_off, u_off, vr, vi, ur, ui


class CompiledHybridNearField:
    """Compiled Loopty Native-C + OpenMP fused dense + low-rank hybrid evaluator."""

    def __init__(
        self, *, n_panels: int, n_b: int, is_complex: bool,
        low_rank_format: LowRankFormat = "row_id", dense_breakeven: float = 0.85,
        d_row_ptr: np.ndarray, d_src: np.ndarray,
        d_blocks_re: np.ndarray, d_blocks_im: np.ndarray,
        uv_row_ptr: np.ndarray | None = None, uv_src: np.ndarray | None = None,
        uv_rank: np.ndarray | None = None, uv_v_off: np.ndarray | None = None,
        uv_u_off: np.ndarray | None = None, uv_v_re: np.ndarray | None = None,
        uv_v_im: np.ndarray | None = None, uv_u_re: np.ndarray | None = None,
        uv_u_im: np.ndarray | None = None, id_row_ptr: np.ndarray | None = None,
        id_src: np.ndarray | None = None, id_rank: np.ndarray | None = None,
        id_v_off: np.ndarray | None = None, id_t_off: np.ndarray | None = None,
        id_idx_off: np.ndarray | None = None, id_v_re: np.ndarray | None = None,
        id_v_im: np.ndarray | None = None, id_t_re: np.ndarray | None = None,
        id_t_im: np.ndarray | None = None, id_idx_data: np.ndarray | None = None,
        pack_ms: float = 0.0, mode_override: str | None = None,
    ) -> None:
        self.n_panels, self.n_b = int(n_panels), int(n_b)
        self.is_complex, self.low_rank_format = bool(is_complex), low_rank_format
        self.dense_breakeven = float(dense_breakeven)
        zp = np.zeros(self.n_panels + 1, dtype=np.int32)
        e32, e64, ef = (
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

        def _a(v: np.ndarray | None, d: np.ndarray, dt: Any) -> np.ndarray:
            return np.ascontiguousarray(d if v is None else v, dtype=dt)

        self.d_row_ptr = _a(d_row_ptr, zp, np.int32)
        self.d_src = _a(d_src, e32, np.int32)
        self.d_blocks_re = _a(d_blocks_re, ef, np.float64)
        self.d_blocks_im = _a(d_blocks_im, ef, np.float64)
        self.uv_row_ptr = _a(uv_row_ptr, zp, np.int32)
        self.uv_src = _a(uv_src, e32, np.int32)
        self.uv_rank = _a(uv_rank, e32, np.int32)
        self.uv_v_off = _a(uv_v_off, e64, np.int64)
        self.uv_u_off = _a(uv_u_off, e64, np.int64)
        self.uv_v_re = _a(uv_v_re, ef, np.float64)
        self.uv_v_im = _a(uv_v_im, ef, np.float64)
        self.uv_u_re = _a(uv_u_re, ef, np.float64)
        self.uv_u_im = _a(uv_u_im, ef, np.float64)
        self.id_row_ptr = _a(id_row_ptr, zp, np.int32)
        self.id_src = _a(id_src, e32, np.int32)
        self.id_rank = _a(id_rank, e32, np.int32)
        self.id_idx_data = _a(id_idx_data, e32, np.int32)
        self.id_v_off = _a(id_v_off, e64, np.int64)
        self.id_t_off = _a(id_t_off, e64, np.int64)
        self.id_idx_off = _a(id_idx_off, e64, np.int64)
        self.id_v_re = _a(id_v_re, ef, np.float64)
        self.id_v_im = _a(id_v_im, ef, np.float64)
        self.id_t_re = _a(id_t_re, ef, np.float64)
        self.id_t_im = _a(id_t_im, ef, np.float64)
        re_ent = int(
            self.d_blocks_re.size + self.uv_v_re.size + self.uv_u_re.size
            + self.id_v_re.size + self.id_t_re.size
        )
        stor = (2 if self.is_complex else 1) * re_ent
        all_lr = np.concatenate([self.uv_rank, self.id_rank])
        self.stats = CompiledNearFieldStats(
            mode_override or f"compiled_hybrid_{low_rank_format}", self.is_complex,
            self.n_panels, self.n_b, int(self.d_src.size), int(self.uv_src.size),
            int(self.id_src.size), int(stor), float(stor * 8 / (1024.0 * 1024.0)),
            int(2 * (4 if self.is_complex else 1) * re_ent),
            float(np.mean(all_lr)) if all_lr.size > 0 else 0.0, float(pack_ms),
        )
        self._build_loopty_tables()

    def apply(
        self, density: np.ndarray, *, n_threads: int = 0, use_compiled: bool = True
    ) -> np.ndarray:
        """Apply the compiled near-field operator to ``density``."""
        vec = np.asarray(density).reshape(self.n_panels * self.n_b)
        if not self.is_complex and bool(np.iscomplexobj(vec)):
            re = self.apply(
                np.real(vec), n_threads=n_threads, use_compiled=use_compiled
            )
            im = self.apply(
                np.imag(vec), n_threads=n_threads, use_compiled=use_compiled
            )
            return re + 1j * im
        if bool(use_compiled) and compiled_backend_available():
            return self._run_compiled(
                vec, is_cplx=self.is_complex, n_threads=n_threads
            )
        return self._apply_numpy(vec, complex_mode=self.is_complex)

    def benchmark_applies(
        self, density: np.ndarray, n_applies: int = 20, *,
        n_threads: int = 0, warmup: int = 2, use_compiled: bool = True,
    ) -> float:
        """Measure wall time in milliseconds for ``n_applies`` near applies."""
        for _ in range(max(0, int(warmup))):
            self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        t0 = time.perf_counter()
        for _ in range(max(1, int(n_applies))):
            self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        return (time.perf_counter() - t0) * 1e3

    def _build_loopty_tables(self) -> None:
        """Build flat mode-indexed CSR views for Loopty Native-C kernels."""
        n_p, n_b, n_d = self.n_panels, self.n_b, int(self.d_src.size)
        self._d_blocks_t_re = (
            as_f64(self.d_blocks_re.transpose(0, 2, 1))
            if n_d > 0 else np.empty((0, n_b, n_b))
        )
        self._d_blocks_t_im = (
            as_f64(self.d_blocks_im.transpose(0, 2, 1))
            if (n_d > 0 and self.is_complex) else np.empty((0, n_b, n_b))
        )
        self._d_src_rows = _make_rows(self.d_row_ptr, self.d_src)
        self._d_id_rows = _make_rows(self.d_row_ptr, np.arange(n_d, dtype=np.int32))
        self._bound_plans: dict[tuple[bool, bool, bool, bool], tuple[Any, ...]] = {}
        (
            self._n_uv_modes, self._uv_mode_src, self._uv_mode_id_rows,
            self._uv_ut_re_2d, self._uv_ut_im_2d,
        ) = _pack_uv_mode_csr(
            n_p, n_b, self.is_complex, self.uv_row_ptr, self.uv_src, self.uv_rank,
            self.uv_u_off, self.uv_u_re, self.uv_u_im,
        )
        self._uv_v_re_2d = (
            as_f64(self.uv_v_re.reshape(self._n_uv_modes, n_b))
            if self._n_uv_modes > 0 else np.empty((0, n_b))
        )
        self._uv_v_im_2d = (
            as_f64(self.uv_v_im.reshape(self._n_uv_modes, n_b))
            if (self._n_uv_modes > 0 and self.is_complex) else np.empty((0, n_b))
        )
        n_idm = int(np.sum(self.id_rank)) if self.id_rank.size > 0 else 0
        self._n_id_modes, self._n_id_rest_entries = n_idm, 0
        self._id_skel_row_rows = self._id_skel_mid_rows = None
        self._id_rest_row_rows = self._id_rest_mid_rows = None
        self._id_t_re_rows = self._id_t_im_rows = None
        self._id_mode_src = np.empty(0, dtype=np.int32)
        if n_idm <= 0:
            return
        n_re = int(self.id_t_re.size)
        id_src = np.empty(n_idm, dtype=np.int32)
        sk_ptr = np.zeros(n_p + 1, dtype=np.int32)
        sk_row = np.empty(n_idm, dtype=np.int32)
        rs_ptr = np.zeros(n_p + 1, dtype=np.int32)
        rs_row = np.empty(n_re, dtype=np.int32)
        rs_mid = np.empty(n_re, dtype=np.int32)
        id_tr = np.empty(n_re, dtype=np.float64)
        id_ti = np.empty(n_re, dtype=np.float64) if self.is_complex else np.empty(0)
        mp = rp = 0
        for i in range(n_p):
            sk_ptr[i], rs_ptr[i] = mp, rp
            for k in range(int(self.id_row_ptr[i]), int(self.id_row_ptr[i + 1])):
                r, io, to = (
                    int(self.id_rank[k]), int(self.id_idx_off[k]),
                    int(self.id_t_off[k]),
                )
                n_rest = n_b - r
                id_src[mp : mp + r] = int(self.id_src[k])
                sk_row[mp : mp + r] = self.id_idx_data[io : io + r]
                if n_rest > 0:
                    cnt = n_rest * r
                    rs_row[rp : rp + cnt] = np.tile(
                        self.id_idx_data[io + r : io + n_b], r
                    )
                    rs_mid[rp : rp + cnt] = np.repeat(
                        np.arange(mp, mp + r, dtype=np.int32), n_rest
                    )
                    id_tr[rp : rp + cnt] = (
                        self.id_t_re[to : to + cnt].reshape(n_rest, r).T.ravel()
                    )
                    if self.is_complex:
                        id_ti[rp : rp + cnt] = (
                            self.id_t_im[to : to + cnt].reshape(n_rest, r).T.ravel()
                        )
                    rp += cnt
                mp += r
        sk_ptr[n_p], rs_ptr[n_p] = mp, rp
        id_src.setflags(write=False)
        self._id_mode_src = id_src
        self._id_v_re_2d = as_f64(self.id_v_re.reshape(n_idm, n_b))
        self._id_v_im_2d = (
            as_f64(self.id_v_im.reshape(n_idm, n_b))
            if self.is_complex else np.empty((0, n_b))
        )
        self._id_skel_row_rows = _make_rows(sk_ptr, sk_row)
        self._id_skel_mid_rows = _make_rows(sk_ptr, np.arange(n_idm, dtype=np.int32))
        self._n_id_rest_entries = n_re
        if n_re > 0:
            self._id_rest_row_rows = _make_rows(rs_ptr, rs_row)
            self._id_rest_mid_rows = _make_rows(rs_ptr, rs_mid)
            self._id_t_re_rows = _make_rows(rs_ptr, id_tr)
            self._id_t_im_rows = (
                _make_rows(rs_ptr, id_ti) if self.is_complex else None
            )

    @classmethod
    def from_operator(
        cls, op: CompressedBBQOperator, *,
        low_rank_format: LowRankFormat = "row_id", dense_breakeven: float = 0.85,
    ) -> CompiledHybridNearField:
        """Pack a scalar ``CompressedBBQOperator`` into fused hybrid CSR."""
        if op.spec.is_stokeslet:
            raise ValueError("CompiledHybridNearField supports scalar kernels only")
        if low_rank_format not in ("row_id", "uv"):
            raise ValueError(
                f"low_rank_format must be 'row_id' or 'uv', got {low_rank_format!r}"
            )
        t0 = time.perf_counter()
        n_p, n_b, is_c = op.surface.n_panels, op.surface.n_b, _op_is_complex(op)
        dt = np.dtype(np.complex128 if is_c else np.float64)
        thresh = float(dense_breakeven) * float(n_b * n_b)
        d_tgt: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)} for i in range(n_p)
        ]
        uv_tgt: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        id_tgt: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = [[] for _ in range(n_p)]
        for blk in op.near_blocks:
            if blk.rank == 0:
                continue
            i, j = int(blk.target_patch), int(blk.source_patch)
            full = _is_full_index(blk.row_idx, n_b) and _is_full_index(
                blk.col_idx, n_b
            )
            if not (blk.is_dense_active or blk.v_factor is None or not full):
                r = int(blk.rank)
                has_id = blk.skel_rows is not None and blk.rest_rows is not None
                if (
                    low_rank_format == "row_id"
                    and has_id and (2 * n_b - r) * r < thresh
                ):
                    assert blk.skel_rows is not None and blk.rest_rows is not None
                    id_tgt[i].append((
                        j, np.ascontiguousarray(blk.v_factor, dtype=dt),
                        np.ascontiguousarray(blk.u_factor, dtype=dt),
                        as_i32(blk.skel_rows), as_i32(blk.rest_rows),
                    ))
                    continue
                if (low_rank_format == "uv" or not has_id) and 2 * n_b * r < thresh:
                    v_arr = np.ascontiguousarray(blk.v_factor, dtype=dt)
                    if has_id:
                        assert (
                            blk.skel_rows is not None and blk.rest_rows is not None
                        )
                        u_arr = np.zeros((n_b, r), dtype=dt)
                        u_arr[blk.skel_rows, np.arange(r)] = 1.0
                        if len(blk.rest_rows) > 0:
                            u_arr[blk.rest_rows, :] = blk.u_factor.astype(
                                dt, copy=False
                            )
                    else:
                        u_arr = np.ascontiguousarray(blk.u_factor, dtype=dt)
                    uv_tgt[i].append((j, v_arr, u_arr))
                    continue
            mat = _expand_block_to_dense(blk, n_b, dt)
            d_tgt[i][j] = d_tgt[i][j] + mat if j in d_tgt[i] else mat

        d_ptr, d_src, d_blks = _pack_dense_per_target(d_tgt, n_p, n_b, dt)
        uv_p = _pack_uv_csr_lists(uv_tgt, n_p, dt, is_c)
        n_id = sum(len(lst) for lst in id_tgt)
        id_ptr = np.zeros(n_p + 1, dtype=np.int32)
        id_src = np.empty(n_id, dtype=np.int32)
        id_rk = np.empty(n_id, dtype=np.int32)
        id_vo, id_to, id_io = (np.empty(n_id, dtype=np.int64) for _ in range(3))
        id_vb = np.empty(
            sum(v.size for lst in id_tgt for _, v, _, _, _ in lst), dtype=dt
        )
        id_tb = np.empty(
            sum(t.size for lst in id_tgt for _, _, t, _, _ in lst), dtype=dt
        )
        id_ib, pos, vo, to, io = np.empty(n_id * n_b, dtype=np.int32), 0, 0, 0, 0
        for i, lst in enumerate(id_tgt):
            id_ptr[i] = pos
            for j, va, ta, sk, rs in lst:
                r = int(va.shape[0])
                id_src[pos], id_rk[pos], id_vo[pos], id_to[pos], id_io[pos] = (
                    j, r, vo, to, io
                )
                id_vb[vo : vo + va.size] = va.ravel()
                if ta.size > 0:
                    id_tb[to : to + ta.size] = ta.ravel()
                id_ib[io : io + r] = sk
                if len(rs) > 0:
                    id_ib[io + r : io + n_b] = rs
                vo, to, io, pos = vo + va.size, to + ta.size, io + n_b, pos + 1
        id_ptr[n_p] = pos
        d_re, d_im = _split_f64(d_blks, is_c)
        id_vr, id_vi = _split_f64(id_vb, is_c)
        id_tr, id_ti = _split_f64(id_tb, is_c)
        return cls(
            n_panels=n_p, n_b=n_b, is_complex=is_c, low_rank_format=low_rank_format,
            dense_breakeven=dense_breakeven, d_row_ptr=d_ptr, d_src=d_src,
            d_blocks_re=d_re, d_blocks_im=d_im, uv_row_ptr=uv_p[0], uv_src=uv_p[1],
            uv_rank=uv_p[2], uv_v_off=uv_p[3], uv_u_off=uv_p[4], uv_v_re=uv_p[5],
            uv_v_im=uv_p[6], uv_u_re=uv_p[7], uv_u_im=uv_p[8], id_row_ptr=id_ptr,
            id_src=id_src, id_rank=id_rk, id_v_off=id_vo, id_t_off=id_to,
            id_idx_off=id_io, id_v_re=id_vr, id_v_im=id_vi, id_t_re=id_tr,
            id_t_im=id_ti, id_idx_data=id_ib,
            pack_ms=(time.perf_counter() - t0) * 1e3,
        )

    def _get_bound_plan(
        self, *, is_cplx: bool, par: bool, par_uv: bool, par_id: bool
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty stages + staging buffers."""
        key = (bool(is_cplx), bool(par), bool(par_uv), bool(par_id))
        if key in self._bound_plans:
            return self._bound_plans[key]
        n_p, n_b, dt = self.n_panels, self.n_b, ("<c16" if is_cplx else "<f8")
        x_re, y_re = np.empty((n_p, n_b)), np.zeros((n_p, n_b))
        x_im = np.empty((n_p, n_b)) if is_cplx else None
        y_im = np.zeros((n_p, n_b)) if is_cplx else None
        stages: list[Any] = []
        if self.d_src.size > 0:
            stages.append(_bind_dense_csr_stage(
                self._d_src_rows, self._d_id_rows, self._d_blocks_t_re,
                self._d_blocks_t_im, x_re, x_im, y_re, y_im,
                is_cplx=is_cplx, parallel=par,
            ))
        if self._n_uv_modes > 0:
            stages.extend(_bind_uv_csr_stages(
                self._uv_mode_src, self._uv_mode_id_rows, self._uv_v_re_2d,
                self._uv_v_im_2d, self._uv_ut_re_2d, self._uv_ut_im_2d,
                x_re, x_im, y_re, y_im, is_cplx=is_cplx, par=par, par_proj=par_uv,
            ))
        if self._n_id_modes > 0:
            z_re = np.empty(self._n_id_modes)
            z_im = np.empty(self._n_id_modes) if is_cplx else None
            v_p = _rc_pair("v_modes", self._id_v_re_2d, self._id_v_im_2d, is_cplx)
            stages.append(
                _surface_bie_kernel("mode_v_proj", dt, parallel=par_id).bind(
                    mode_src=self._id_mode_src, **v_p,
                    **_rc_pair("x", x_re, x_im, is_cplx),
                    **_rc_pair("z", z_re, z_im, is_cplx),
                )
            )
            stages.append(
                _surface_bie_kernel("row_id_skel_csr_add", dt, parallel=par).bind(
                    skel_row=self._id_skel_row_rows, skel_mid=self._id_skel_mid_rows,
                    **_rc_pair("z", z_re, z_im, is_cplx),
                    **_rc_pair("y", y_re, y_im, is_cplx),
                )
            )
            if self._n_id_rest_entries > 0:
                t_p = _rc_pair(
                    "t_val", self._id_t_re_rows, self._id_t_im_rows, is_cplx
                )
                k_rest = _surface_bie_kernel("row_id_rest_csr_add", dt, parallel=par)
                stages.append(k_rest.bind(
                    rest_row=self._id_rest_row_rows,
                    rest_mid=self._id_rest_mid_rows, **t_p,
                    **_rc_pair("z", z_re, z_im, is_cplx),
                    **_rc_pair("y", y_re, y_im, is_cplx),
                ))
        plan = (x_re, x_im, y_re, y_im, tuple(stages))
        self._bound_plans[key] = plan
        return plan

    def _run_compiled(
        self, vec: np.ndarray, *, is_cplx: bool, n_threads: int
    ) -> np.ndarray:
        """Run bound Native-C stages on *vec*."""
        plan = self._get_bound_plan(
            is_cplx=is_cplx, par=(int(n_threads) != 1 and self.n_panels >= 4),
            par_uv=(int(n_threads) != 1 and self._n_uv_modes >= 32),
            par_id=(int(n_threads) != 1 and self._n_id_modes >= 32),
        )
        return _run_bound_stages(
            vec, self.n_panels, self.n_b, is_cplx, plan,
            zero_y=(self.d_src.size == 0),
        )

    def _apply_numpy(self, x: np.ndarray, *, complex_mode: bool) -> np.ndarray:
        """Pure-NumPy fallback matching the compiled hybrid CSR kernel."""
        n_p, n_b = self.n_panels, self.n_b
        dt = np.complex128 if complex_mode else np.float64
        xp = x.reshape(n_p, n_b).astype(dt, copy=False)
        y = np.zeros((n_p, n_b), dtype=dt)

        def _v(re: np.ndarray, im: np.ndarray, s: int, e: int) -> np.ndarray:
            return (re[s:e] + 1j * im[s:e]) if complex_mode else re[s:e]

        for i in range(n_p):
            for b in range(int(self.d_row_ptr[i]), int(self.d_row_ptr[i + 1])):
                blk = (
                    (self.d_blocks_re[b] + 1j * self.d_blocks_im[b])
                    if complex_mode else self.d_blocks_re[b]
                )
                y[i] += blk @ xp[self.d_src[b]]
            for k in range(int(self.uv_row_ptr[i]), int(self.uv_row_ptr[i + 1])):
                r, vo, uo = (
                    int(self.uv_rank[k]), int(self.uv_v_off[k]),
                    int(self.uv_u_off[k]),
                )
                vk = _v(self.uv_v_re, self.uv_v_im, vo, vo + r * n_b).reshape(r, n_b)
                uk = _v(self.uv_u_re, self.uv_u_im, uo, uo + n_b * r).reshape(n_b, r)
                y[i] += uk @ (vk @ xp[self.uv_src[k]])
            for k in range(int(self.id_row_ptr[i]), int(self.id_row_ptr[i + 1])):
                r, vo, to, io = (
                    int(self.id_rank[k]), int(self.id_v_off[k]),
                    int(self.id_t_off[k]), int(self.id_idx_off[k]),
                )
                n_rest = n_b - r
                z = (
                    _v(self.id_v_re, self.id_v_im, vo, vo + r * n_b).reshape(r, n_b)
                    @ xp[self.id_src[k]]
                )
                y[i, self.id_idx_data[io : io + r]] += z
                if n_rest > 0:
                    tm = _v(
                        self.id_t_re, self.id_t_im, to, to + n_rest * r
                    ).reshape(n_rest, r)
                    y[i, self.id_idx_data[io + r : io + n_b]] += tm @ z
        return y.reshape(n_p * n_b)


class CompiledDenseNearField(CompiledHybridNearField):
    """Compiled Loopty Native-C + OpenMP target-grouped dense CSR evaluator."""

    def __init__(
        self, n_panels: int, n_b: int, row_ptr: np.ndarray,
        src_panel: np.ndarray, blocks: np.ndarray, *, pack_ms: float = 0.0,
    ) -> None:
        is_c = bool(np.iscomplexobj(blocks))
        b_re, b_im = _split_f64(blocks, is_c)
        super().__init__(
            n_panels=n_panels, n_b=n_b, is_complex=is_c, d_row_ptr=row_ptr,
            d_src=src_panel, d_blocks_re=b_re, d_blocks_im=b_im, pack_ms=pack_ms,
            mode_override="compiled_dense_csr",
        )
        self.row_ptr, self.src_panel = self.d_row_ptr, self.d_src
        self.blocks_re, self.blocks_im = self.d_blocks_re, self.d_blocks_im
        self.blocks: np.ndarray | None = None if self.is_complex else self.blocks_re

    @classmethod
    def from_operator(cls, op: CompressedBBQOperator) -> CompiledDenseNearField:
        """Pack a scalar ``CompressedBBQOperator`` into dense CSR blocks."""
        if op.spec.is_stokeslet:
            raise ValueError("CompiledDenseNearField supports scalar kernels only")
        t0 = time.perf_counter()
        n_p, n_b = op.surface.n_panels, op.surface.n_b
        dt = np.dtype(np.complex128 if _op_is_complex(op) else np.float64)
        per_t: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)} for i in range(n_p)
        ]
        for blk in op.near_blocks:
            if blk.rank == 0:
                continue
            i, j = int(blk.target_patch), int(blk.source_patch)
            mat = _expand_block_to_dense(blk, n_b, dt)
            per_t[i][j] = per_t[i][j] + mat if j in per_t[i] else mat
        rp, sp, blks = _pack_dense_per_target(per_t, n_p, n_b, dt)
        return cls(n_p, n_b, rp, sp, blks, pack_ms=(time.perf_counter() - t0) * 1e3)
