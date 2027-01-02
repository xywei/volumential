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
    return _surface_bie_kernel(
        "dense_csr_apply", "<c16" if is_cplx else "<f8", parallel=parallel
    ).bind(
        blk_src=blk_src_rows, blk_id=blk_id_rows,
        **_rc_pair("blocks_t", blocks_t_re, blocks_t_im, is_cplx),
        **_rc_pair("x", x_re, x_im, is_cplx), **_rc_pair("y", y_re, y_im, is_cplx),
    )


def _bind_uv_csr_stages(
    mode_src: np.ndarray, mode_id_rows: Any, v_re: np.ndarray, v_im: np.ndarray,
    ut_re: np.ndarray, ut_im: np.ndarray, x_re: np.ndarray, x_im: np.ndarray | None,
    y_re: np.ndarray, y_im: np.ndarray | None, *,
    is_cplx: bool, par: bool, par_proj: bool,
) -> list[Any]:
    """Bind ``mode_v_proj`` + ``uv_modes_csr_accum`` stages."""
    dt, n_m = ("<c16" if is_cplx else "<f8"), int(mode_src.size)
    z_re, z_im = np.empty(n_m), (np.empty(n_m) if is_cplx else None)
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
    ut_re = np.empty((n_m, n_b))
    ut_im = np.empty((n_m, n_b)) if is_cplx else np.empty((0, n_b))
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
            vo, uo, pos = vo + v_arr.size, uo + u_arr.size, pos + 1
    row_ptr[n_p] = pos
    vr, vi = _split_f64(v_buf, is_cplx)
    ur, ui = _split_f64(u_buf, is_cplx)
    return row_ptr, src, rank, v_off, u_off, vr, vi, ur, ui


def _split_opt(
    arr: np.ndarray, is_cplx: bool, empty_shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    if arr.size == 0:
        emp = np.empty(empty_shape, dtype=np.float64)
        return emp, emp
    return _split_f64(arr, is_cplx)


class CompiledHybridNearField:
    """Compiled Loopty Native-C + OpenMP fused dense + low-rank hybrid evaluator."""

    def __init__(
        self, n_p: int, n_b: int, is_c: bool, lr_fmt: LowRankFormat, dbe: float,
        dense: tuple[Any, ...], uv: tuple[Any, ...], rid: tuple[Any, ...],
        stats: CompiledNearFieldStats,
    ) -> None:
        self.n_panels, self.n_b, self.is_complex = int(n_p), int(n_b), bool(is_c)
        self.low_rank_format, self.dense_breakeven = lr_fmt, float(dbe)
        self._dense, self._uv, self._rid, self.stats = dense, uv, rid, stats
        self._bound_plans: dict[tuple[bool, bool, bool, bool], tuple[Any, ...]] = {}

    @classmethod
    def from_operator(
        cls, op: CompressedBBQOperator, *,
        low_rank_format: LowRankFormat = "row_id", dense_breakeven: float = 0.85,
        mode_override: str | None = None,
    ) -> CompiledHybridNearField:
        """Pack a scalar ``CompressedBBQOperator`` directly into mode-indexed CSR."""
        if op.spec.is_stokeslet:
            raise ValueError(f"{cls.__name__} supports scalar kernels only")
        if low_rank_format not in ("row_id", "uv"):
            raise ValueError(
                f"low_rank_format must be 'row_id' or 'uv', got {low_rank_format!r}"
            )
        t0, n_p, n_b = time.perf_counter(), op.surface.n_panels, op.surface.n_b
        is_c = bool(
            np.iscomplexobj(op.self_blocks)
            or any(
                np.iscomplexobj(b.u_factor)
                or (b.v_factor is not None and np.iscomplexobj(b.v_factor))
                for b in op.near_blocks
            )
        )
        dt = np.dtype(np.complex128 if is_c else np.float64)
        thresh = float(dense_breakeven) * float(n_b * n_b)
        d_tgt: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)}
            for i in range(n_p)
        ]
        uv_tgt: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        id_tgt: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = [[] for _ in range(n_p)]
        lr_ranks: list[int] = []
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
                    lr_ranks.append(r)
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
                    lr_ranks.append(r)
                    continue
            mat = _expand_block_to_dense(blk, n_b, dt)
            d_tgt[i][j] = d_tgt[i][j] + mat if j in d_tgt[i] else mat

        n_d = sum(len(d) for d in d_tgt)
        d_ptr = np.zeros(n_p + 1, dtype=np.int32)
        d_src = np.empty(n_d, dtype=np.int32)
        d_blks, pos = np.empty((n_d, n_b, n_b), dtype=dt), 0
        for i, d in enumerate(d_tgt):
            d_ptr[i] = pos
            for j in sorted(d):
                d_src[pos], d_blks[pos] = j, d[j]
                pos += 1
        d_ptr[n_p] = pos
        bt_re, bt_im = _split_opt(d_blks.transpose(0, 2, 1), is_c, (0, n_b, n_b))
        dense = (
            d_ptr, d_src, d_blks, bt_re, bt_im, _make_rows(d_ptr, d_src),
            _make_rows(d_ptr, np.arange(n_d, dtype=np.int32)),
        )

        n_uv_m = sum(v.shape[0] for lst in uv_tgt for _, v, _ in lst)
        uv_ptr = np.zeros(n_p + 1, dtype=np.int32)
        uv_src = np.empty(n_uv_m, dtype=np.int32)
        uv_v = np.empty((n_uv_m, n_b), dtype=dt)
        uv_ut, mp = np.empty((n_uv_m, n_b), dtype=dt), 0
        for i, lst in enumerate(uv_tgt):
            uv_ptr[i] = mp
            for j, va, ua in lst:
                r = int(va.shape[0])
                uv_src[mp : mp + r], uv_v[mp : mp + r], uv_ut[mp : mp + r] = (
                    j, va, ua.T
                )
                mp += r
        uv_ptr[n_p] = mp
        uv_src.setflags(write=False)
        uv = (
            uv_ptr, uv_src, uv_v, uv_ut,
            *_split_opt(uv_v, is_c, (0, n_b)), *_split_opt(uv_ut, is_c, (0, n_b)),
            _make_rows(uv_ptr, np.arange(n_uv_m, dtype=np.int32))
            if n_uv_m > 0 else None,
        )

        n_id_m = sum(v.shape[0] for lst in id_tgt for _, v, _, _, _ in lst)
        n_id_t = sum(t.size for lst in id_tgt for _, _, t, _, _ in lst)
        n_id_e = n_id_m + n_id_t
        id_ptr = np.zeros(n_p + 1, dtype=np.int32)
        id_rows = np.empty(n_id_e, dtype=np.int32)
        id_mids = np.empty(n_id_e, dtype=np.int32)
        id_vals = np.empty(n_id_e, dtype=dt)
        id_src = np.empty(n_id_m, dtype=np.int32)
        id_v, mp, ep = np.empty((n_id_m, n_b), dtype=dt), 0, 0
        for i, lst in enumerate(id_tgt):
            id_ptr[i] = ep
            for j, va, ta, sk, rs in lst:
                r = int(va.shape[0])
                mids = np.arange(mp, mp + r, dtype=np.int32)
                id_src[mp : mp + r], id_v[mp : mp + r] = j, va
                id_rows[ep : ep + r], id_mids[ep : ep + r] = sk, mids
                id_vals[ep : ep + r] = 1.0
                ep += r
                if (nr := len(rs)) > 0:
                    cnt = nr * r
                    id_rows[ep : ep + cnt] = np.tile(rs, r)
                    id_mids[ep : ep + cnt] = np.repeat(mids, nr)
                    id_vals[ep : ep + cnt] = ta.T.ravel()
                    ep += cnt
                mp += r
        id_ptr[n_p] = ep
        id_src.setflags(write=False)
        if n_id_m > 0:
            vr, vi = _split_f64(id_vals, is_c)
            id_r = (
                _make_rows(id_ptr, id_rows), _make_rows(id_ptr, id_mids),
                _make_rows(id_ptr, vr), _make_rows(id_ptr, vi) if is_c else None,
            )
        else:
            id_r = (None, None, None, None)
        rid = (
            id_ptr, id_rows, id_mids, id_vals, id_src, id_v,
            *_split_opt(id_v, is_c, (0, n_b)), *id_r,
        )
        re_ent = int(d_blks.size + uv_v.size + uv_ut.size + id_v.size + n_id_t)
        stor = (2 if is_c else 1) * re_ent
        stats = CompiledNearFieldStats(
            mode_override or f"compiled_hybrid_{low_rank_format}", is_c, n_p, n_b,
            n_d, sum(len(lst) for lst in uv_tgt), sum(len(lst) for lst in id_tgt),
            stor, float(stor * 8 / (1024.0 * 1024.0)),
            int(2 * (4 if is_c else 1) * re_ent),
            float(np.mean(lr_ranks)) if lr_ranks else 0.0,
            (time.perf_counter() - t0) * 1e3,
        )
        return cls(
            n_p, n_b, is_c, low_rank_format, dense_breakeven, dense, uv, rid, stats
        )

    def apply(
        self, density: np.ndarray, *, n_threads: int = 0, use_compiled: bool = True
    ) -> np.ndarray:
        """Apply the compiled near-field operator to ``density``."""
        vec = np.asarray(density).reshape(self.n_panels * self.n_b)
        if not self.is_complex and bool(np.iscomplexobj(vec)):
            kw = {"n_threads": n_threads, "use_compiled": use_compiled}
            return (
                self.apply(np.real(vec), **kw) + 1j * self.apply(np.imag(vec), **kw)
            )
        if bool(use_compiled) and compiled_backend_available():
            return self._run_compiled(
                vec, is_cplx=self.is_complex, n_threads=n_threads
            )
        return self._apply_numpy(vec)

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

    def _get_bound_plan(
        self, *, is_cplx: bool, par: bool, par_uv: bool, par_id: bool
    ) -> tuple[Any, ...]:
        key = (bool(is_cplx), bool(par), bool(par_uv), bool(par_id))
        if key in self._bound_plans:
            return self._bound_plans[key]
        n_p, n_b, dt = self.n_panels, self.n_b, ("<c16" if is_cplx else "<f8")
        x_re, y_re = np.empty((n_p, n_b)), np.zeros((n_p, n_b))
        x_im = np.empty((n_p, n_b)) if is_cplx else None
        y_im = np.zeros((n_p, n_b)) if is_cplx else None
        _, d_src, _, bt_re, bt_im, d_sr, d_ir = self._dense
        _, uv_src, _, _, uv_vr, uv_vi, uv_ur, uv_ui, uv_mr = self._uv
        (
            _, _, _, _, id_src, _, id_vr, id_vi,
            id_rr, id_mr, id_val_re, id_val_im,
        ) = self._rid
        stages: list[Any] = []
        if d_src.size > 0:
            stages.append(_bind_dense_csr_stage(
                d_sr, d_ir, bt_re, bt_im, x_re, x_im, y_re, y_im,
                is_cplx=is_cplx, parallel=par,
            ))
        if uv_src.size > 0:
            stages.extend(_bind_uv_csr_stages(
                uv_src, uv_mr, uv_vr, uv_vi, uv_ur, uv_ui, x_re, x_im, y_re, y_im,
                is_cplx=is_cplx, par=par, par_proj=par_uv,
            ))
        if id_src.size > 0:
            z_re = np.empty(id_src.size)
            z_im = np.empty(id_src.size) if is_cplx else None
            stages.extend([
                _surface_bie_kernel("mode_v_proj", dt, parallel=par_id).bind(
                    mode_src=id_src, **_rc_pair("v_modes", id_vr, id_vi, is_cplx),
                    **_rc_pair("x", x_re, x_im, is_cplx),
                    **_rc_pair("z", z_re, z_im, is_cplx),
                ),
                _surface_bie_kernel("row_id_csr_add", dt, parallel=par).bind(
                    row_idx=id_rr, mid_idx=id_mr,
                    **_rc_pair("val", id_val_re, id_val_im, is_cplx),
                    **_rc_pair("z", z_re, z_im, is_cplx),
                    **_rc_pair("y", y_re, y_im, is_cplx),
                ),
            ])
        plan = (x_re, x_im, y_re, y_im, tuple(stages))
        self._bound_plans[key] = plan
        return plan

    def _run_compiled(
        self, vec: np.ndarray, *, is_cplx: bool, n_threads: int
    ) -> np.ndarray:
        x_re, x_im, y_re, y_im, stages = self._get_bound_plan(
            is_cplx=is_cplx, par=(int(n_threads) != 1 and self.n_panels >= 4),
            par_uv=(int(n_threads) != 1 and int(self._uv[1].size) >= 32),
            par_id=(int(n_threads) != 1 and int(self._rid[4].size) >= 32),
        )
        n_p, n_b, zero_y = self.n_panels, self.n_b, (int(self._dense[1].size) == 0)
        if is_cplx:
            assert x_im is not None and y_im is not None
            xc = np.ascontiguousarray(vec, dtype=np.complex128).reshape(n_p, n_b)
            np.copyto(x_re, xc.real)
            np.copyto(x_im, xc.imag)
        else:
            np.copyto(x_re, as_f64(vec).reshape(n_p, n_b))
        if zero_y:
            y_re.fill(0.0)
            if y_im is not None:
                y_im.fill(0.0)
        for fn in stages:
            fn()
        if is_cplx:
            assert y_im is not None
            return (y_re + 1j * y_im).reshape(n_p * n_b)
        return y_re.reshape(n_p * n_b).copy()

    def _apply_numpy(self, x: np.ndarray) -> np.ndarray:
        n_p, n_b = self.n_panels, self.n_b
        dt = np.complex128 if self.is_complex else np.float64
        xp = x.reshape(n_p, n_b).astype(dt, copy=False)
        y = np.zeros((n_p, n_b), dtype=dt)
        d_ptr, d_src, d_blks = self._dense[:3]
        for i in range(n_p):
            for b in range(int(d_ptr[i]), int(d_ptr[i + 1])):
                y[i] += d_blks[b] @ xp[d_src[b]]
        uv_ptr, uv_src, uv_v, uv_ut = self._uv[:4]
        if uv_src.size > 0:
            z = np.einsum("mc,mc->m", uv_v, xp[uv_src])
            for i in range(n_p):
                s, e = int(uv_ptr[i]), int(uv_ptr[i + 1])
                if e > s:
                    y[i] += z[s:e] @ uv_ut[s:e]
        id_ptr, id_rows, id_mids, id_vals, id_src, id_v = self._rid[:6]
        if id_src.size > 0:
            z = np.einsum("mc,mc->m", id_v, xp[id_src])
            for i in range(n_p):
                s, e = int(id_ptr[i]), int(id_ptr[i + 1])
                if e > s:
                    np.add.at(y[i], id_rows[s:e], id_vals[s:e] * z[id_mids[s:e]])
        return y.reshape(n_p * n_b)


class CompiledDenseNearField(CompiledHybridNearField):
    """Compiled Loopty Native-C + OpenMP target-grouped dense CSR evaluator."""

    @classmethod
    def from_operator(cls, op: CompressedBBQOperator) -> CompiledDenseNearField:
        """Pack a scalar ``CompressedBBQOperator`` into dense CSR blocks."""
        return super().from_operator(
            op, dense_breakeven=0.0, mode_override="compiled_dense_csr"
        )  # type: ignore[return-value]
