# SPDX-License-Identifier: MIT
"""Loopty-compiled dense and hybrid CSR surface BIE near-field evaluators."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm._surface_bie_kernels import (
    make_rows as _make_rows,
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


class CompiledDenseNearField:
    """Compiled C99 + OpenMP evaluator for target-grouped dense CSR blocks.

    Represents all ``n_panels`` self blocks and ``n_near_pairs`` touching/near
    blocks as contiguous ``(n_b, n_b)`` dense blocks grouped by target patch so
    an OpenMP parallel loop over target patches runs with zero write contention.
    """

    def __init__(
        self,
        n_panels: int,
        n_b: int,
        row_ptr: np.ndarray,
        src_panel: np.ndarray,
        blocks: np.ndarray,
        *,
        pack_ms: float = 0.0,
    ) -> None:
        self.n_panels = int(n_panels)
        self.n_b = int(n_b)
        self.row_ptr = np.ascontiguousarray(row_ptr, dtype=np.int32)
        self.src_panel = np.ascontiguousarray(src_panel, dtype=np.int32)
        self.is_complex = bool(np.iscomplexobj(blocks))
        self.blocks_re: np.ndarray
        self.blocks_im: np.ndarray
        self.blocks: np.ndarray | None
        if self.is_complex:
            self.blocks_re = np.ascontiguousarray(np.real(blocks), dtype=np.float64)
            self.blocks_im = np.ascontiguousarray(np.imag(blocks), dtype=np.float64)
            self.blocks = None
        else:
            blocks_f64 = np.ascontiguousarray(blocks, dtype=np.float64)
            self.blocks = blocks_f64
            self.blocks_re = blocks_f64
            self.blocks_im = np.empty(0, dtype=np.float64)

        n_blks = int(self.src_panel.size)
        self._blocks_t_re = np.ascontiguousarray(
            self.blocks_re.transpose(0, 2, 1), dtype=np.float64
        )
        self._blocks_t_im = (
            np.ascontiguousarray(
                self.blocks_im.transpose(0, 2, 1), dtype=np.float64
            )
            if self.is_complex
            else np.empty(0, dtype=np.float64)
        )
        self._blk_id = np.arange(n_blks, dtype=np.int32)
        self._blk_src_rows = _make_rows(self.row_ptr, self.src_panel)
        self._blk_id_rows = _make_rows(self.row_ptr, self._blk_id)
        self._bound_plans: dict[tuple[bool, bool], tuple[Any, ...]] = {}
        c_stor = 2 if self.is_complex else 1
        c_flop = 4 if self.is_complex else 1
        stor_scalars = n_blks * c_stor * self.n_b * self.n_b
        apply_flops = n_blks * 2 * c_flop * self.n_b * self.n_b
        self.stats = CompiledNearFieldStats(
            mode="compiled_dense_csr",
            is_complex=self.is_complex,
            n_panels=self.n_panels,
            n_b=self.n_b,
            n_dense_blocks=n_blks,
            n_uv_blocks=0,
            n_row_id_blocks=0,
            storage_scalars=int(stor_scalars),
            storage_mb=float(stor_scalars * 8 / (1024.0 * 1024.0)),
            apply_flops=int(apply_flops),
            mean_low_rank=0.0,
            pack_ms=float(pack_ms),
        )

    @classmethod
    def from_operator(
        cls, op: CompressedBBQOperator
    ) -> CompiledDenseNearField:
        """Pack a scalar ``CompressedBBQOperator`` into dense CSR blocks.

        Expands every near block (self + touching/near) into an exact dense
        ``(n_b, n_b)`` block matching uncompressed Polar-Duffy near-field apply
        work and storage.
        """
        if op.spec.is_stokeslet:
            raise ValueError(
                "CompiledDenseNearField supports scalar kernels "
                "(laplace, yukawa, helmholtz) only"
            )
        t0 = time.perf_counter()
        n_p = op.surface.n_panels
        n_b = op.surface.n_b
        is_cplx = bool(
            np.iscomplexobj(op.self_blocks)
            or any(
                np.iscomplexobj(b.u_factor)
                or (b.v_factor is not None and np.iscomplexobj(b.v_factor))
                for b in op.near_blocks
            )
        )
        dt = np.dtype(np.complex128 if is_cplx else np.float64)

        # Accumulate per-(target, source) blocks cleanly (merges any split strips)
        per_target: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)}
            for i in range(n_p)
        ]
        for blk in op.near_blocks:
            if blk.rank == 0:
                continue
            mat = _expand_block_to_dense(blk, n_b, dt)
            i = int(blk.target_patch)
            j = int(blk.source_patch)
            if j in per_target[i]:
                per_target[i][j] += mat
            else:
                per_target[i][j] = mat

        n_blks = sum(len(d) for d in per_target)
        row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        src_panel = np.empty(n_blks, dtype=np.int32)
        blocks = np.empty((n_blks, n_b, n_b), dtype=dt)
        pos = 0
        for i in range(n_p):
            row_ptr[i] = pos
            for j in sorted(per_target[i].keys()):
                src_panel[pos] = j
                blocks[pos] = per_target[i][j]
                pos += 1
        row_ptr[n_p] = pos
        pack_ms = (time.perf_counter() - t0) * 1e3
        return cls(n_p, n_b, row_ptr, src_panel, blocks, pack_ms=pack_ms)

    def _get_bound_plan(
        self, *, is_cplx: bool, parallel: bool
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty callable + staging buffers."""
        key = (bool(is_cplx), bool(parallel))
        plan = self._bound_plans.get(key)
        if plan is not None:
            return plan
        n_p, n_b = self.n_panels, self.n_b
        if not is_cplx:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.empty((n_p, n_b), dtype=np.float64)
            fn = _surface_bie_kernel(
                "dense_csr_apply", "<f8", parallel=parallel
            ).bind(
                blk_src=self._blk_src_rows,
                blk_id=self._blk_id_rows,
                blocks_t=self._blocks_t_re,
                x=x_re,
                y=y_re,
            )
            plan = (x_re, None, y_re, None, fn)
        else:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            x_im = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.empty((n_p, n_b), dtype=np.float64)
            y_im = np.empty((n_p, n_b), dtype=np.float64)
            fn = _surface_bie_kernel(
                "dense_csr_apply", "<c16", parallel=parallel
            ).bind(
                blk_src=self._blk_src_rows,
                blk_id=self._blk_id_rows,
                blocks_t_re=self._blocks_t_re,
                blocks_t_im=self._blocks_t_im,
                x_re=x_re,
                x_im=x_im,
                y_re=y_re,
                y_im=y_im,
            )
            plan = (x_re, x_im, y_re, y_im, fn)
        self._bound_plans[key] = plan
        return plan

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> np.ndarray:
        """Apply the dense CSR near-field operator to ``density``."""
        n_p, n_b = self.n_panels, self.n_b
        n_tot = n_p * n_b
        vec = np.asarray(density).reshape(n_tot)
        vec_cplx = bool(np.iscomplexobj(vec))
        use_c = bool(use_compiled) and compiled_backend_available()
        par = int(n_threads) != 1 and n_p >= 4

        if not self.is_complex and not vec_cplx:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            if use_c and self.src_panel.size > 0:
                x_re, _, y_re, _, fn = self._get_bound_plan(
                    is_cplx=False, parallel=par
                )
                np.copyto(x_re, x.reshape(n_p, n_b))
                fn()
                return y_re.reshape(n_tot).copy()
            return self._apply_numpy_real(x)

        if not self.is_complex and vec_cplx:
            xr = np.ascontiguousarray(np.real(vec), dtype=np.float64)
            xi = np.ascontiguousarray(np.imag(vec), dtype=np.float64)
            return self.apply(xr, n_threads=n_threads, use_compiled=use_compiled) + (
                1j * self.apply(xi, n_threads=n_threads, use_compiled=use_compiled)
            )

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if use_c and self.src_panel.size > 0:
            x_re, x_im, y_re, y_im, fn = self._get_bound_plan(
                is_cplx=True, parallel=par
            )
            np.copyto(x_re, xr.reshape(n_p, n_b))
            np.copyto(x_im, xi.reshape(n_p, n_b))
            fn()
            return (y_re + 1j * y_im).reshape(n_tot)
        return self._apply_numpy_complex(xc)

    def _apply_numpy_real(self, x: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for real dense CSR near-field apply."""
        n_p, n_b = self.n_panels, self.n_b
        xp = x.reshape(n_p, n_b)
        y = np.zeros((n_p, n_b), dtype=np.float64)
        for i in range(n_p):
            s, e = int(self.row_ptr[i]), int(self.row_ptr[i + 1])
            if e > s:
                y[i] = np.einsum(
                    "kab,kb->a",
                    self.blocks_re[s:e],
                    xp[self.src_panel[s:e]],
                )
        return y.reshape(n_p * n_b)

    def _apply_numpy_complex(self, x: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for complex dense CSR near-field apply."""
        n_p, n_b = self.n_panels, self.n_b
        xp = x.reshape(n_p, n_b)
        y = np.zeros((n_p, n_b), dtype=np.complex128)
        for i in range(n_p):
            s, e = int(self.row_ptr[i]), int(self.row_ptr[i + 1])
            if e > s:
                blks = self.blocks_re[s:e] + 1j * self.blocks_im[s:e]
                y[i] = np.einsum("kab,kb->a", blks, xp[self.src_panel[s:e]])
        return y.reshape(n_p * n_b)

    def benchmark_applies(
        self,
        density: np.ndarray,
        n_applies: int = 20,
        *,
        n_threads: int = 0,
        warmup: int = 2,
        use_compiled: bool = True,
    ) -> float:
        """Measure wall time in milliseconds for ``n_applies`` near applies."""
        for _ in range(max(0, int(warmup))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        t0 = time.perf_counter()
        for _ in range(max(1, int(n_applies))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        return (time.perf_counter() - t0) * 1e3


class CompiledHybridNearField:
    """Compiled C99 + OpenMP fused dense + low-rank hybrid near-field evaluator.

    Packs a direct-:math:`G_{\\mathrm{full}}`
    :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`
    into target-grouped CSR arrays combining:

    - Dense ``(n_b, n_b)`` blocks for self patches and high-rank edge-sharing
      pairs above ``dense_breakeven``, and
    - Low-rank blocks (either Row-ID ``skel/rest`` or contiguous ``U @ (V @ x)``)
      for vertex-sharing and near non-touching pairs below break-even.

    All three block classes targeting patch ``i`` execute inside a single fused
    OpenMP parallel loop over target patches with an L1-resident accumulator.
    """

    def __init__(
        self,
        *,
        n_panels: int,
        n_b: int,
        is_complex: bool,
        low_rank_format: LowRankFormat,
        dense_breakeven: float,
        d_row_ptr: np.ndarray,
        d_src: np.ndarray,
        d_blocks_re: np.ndarray,
        d_blocks_im: np.ndarray,
        uv_row_ptr: np.ndarray,
        uv_src: np.ndarray,
        uv_rank: np.ndarray,
        uv_v_off: np.ndarray,
        uv_u_off: np.ndarray,
        uv_v_re: np.ndarray,
        uv_v_im: np.ndarray,
        uv_u_re: np.ndarray,
        uv_u_im: np.ndarray,
        id_row_ptr: np.ndarray,
        id_src: np.ndarray,
        id_rank: np.ndarray,
        id_v_off: np.ndarray,
        id_t_off: np.ndarray,
        id_idx_off: np.ndarray,
        id_v_re: np.ndarray,
        id_v_im: np.ndarray,
        id_t_re: np.ndarray,
        id_t_im: np.ndarray,
        id_idx_data: np.ndarray,
        pack_ms: float = 0.0,
    ) -> None:
        self.n_panels = int(n_panels)
        self.n_b = int(n_b)
        self.is_complex = bool(is_complex)
        self.low_rank_format = low_rank_format
        self.dense_breakeven = float(dense_breakeven)

        self.d_row_ptr = np.ascontiguousarray(d_row_ptr, dtype=np.int32)
        self.d_src = np.ascontiguousarray(d_src, dtype=np.int32)
        self.d_blocks_re = np.ascontiguousarray(d_blocks_re, dtype=np.float64)
        self.d_blocks_im = np.ascontiguousarray(d_blocks_im, dtype=np.float64)

        self.uv_row_ptr = np.ascontiguousarray(uv_row_ptr, dtype=np.int32)
        self.uv_src = np.ascontiguousarray(uv_src, dtype=np.int32)
        self.uv_rank = np.ascontiguousarray(uv_rank, dtype=np.int32)
        self.uv_v_off = np.ascontiguousarray(uv_v_off, dtype=np.int64)
        self.uv_u_off = np.ascontiguousarray(uv_u_off, dtype=np.int64)
        self.uv_v_re = np.ascontiguousarray(uv_v_re, dtype=np.float64)
        self.uv_v_im = np.ascontiguousarray(uv_v_im, dtype=np.float64)
        self.uv_u_re = np.ascontiguousarray(uv_u_re, dtype=np.float64)
        self.uv_u_im = np.ascontiguousarray(uv_u_im, dtype=np.float64)

        self.id_row_ptr = np.ascontiguousarray(id_row_ptr, dtype=np.int32)
        self.id_src = np.ascontiguousarray(id_src, dtype=np.int32)
        self.id_rank = np.ascontiguousarray(id_rank, dtype=np.int32)
        self.id_v_off = np.ascontiguousarray(id_v_off, dtype=np.int64)
        self.id_t_off = np.ascontiguousarray(id_t_off, dtype=np.int64)
        self.id_idx_off = np.ascontiguousarray(id_idx_off, dtype=np.int64)
        self.id_v_re = np.ascontiguousarray(id_v_re, dtype=np.float64)
        self.id_v_im = np.ascontiguousarray(id_v_im, dtype=np.float64)
        self.id_t_re = np.ascontiguousarray(id_t_re, dtype=np.float64)
        self.id_t_im = np.ascontiguousarray(id_t_im, dtype=np.float64)
        self.id_idx_data = np.ascontiguousarray(id_idx_data, dtype=np.int32)

        c_stor = 2 if self.is_complex else 1
        c_flop = 4 if self.is_complex else 1
        n_d = int(self.d_src.size)
        n_uv = int(self.uv_src.size)
        n_id = int(self.id_src.size)
        real_entries = (
            int(self.d_blocks_re.size)
            + int(self.uv_v_re.size)
            + int(self.uv_u_re.size)
            + int(self.id_v_re.size)
            + int(self.id_t_re.size)
        )
        stor_scalars = c_stor * real_entries
        apply_flops = 2 * c_flop * real_entries
        all_lr_ranks = np.concatenate([self.uv_rank, self.id_rank])
        mean_lr = float(np.mean(all_lr_ranks)) if all_lr_ranks.size > 0 else 0.0
        self.stats = CompiledNearFieldStats(
            mode=f"compiled_hybrid_{low_rank_format}",
            is_complex=self.is_complex,
            n_panels=self.n_panels,
            n_b=self.n_b,
            n_dense_blocks=n_d,
            n_uv_blocks=n_uv,
            n_row_id_blocks=n_id,
            storage_scalars=int(stor_scalars),
            storage_mb=float(stor_scalars * 8 / (1024.0 * 1024.0)),
            apply_flops=int(apply_flops),
            mean_low_rank=mean_lr,
            pack_ms=float(pack_ms),
        )
        self._build_loopty_tables()

    def _build_loopty_tables(self) -> None:
        """Build flat mode-indexed CSR views for Loopty Native-C kernels."""
        n_p, n_b = self.n_panels, self.n_b
        n_d = int(self.d_src.size)
        self._d_blocks_t_re = (
            np.ascontiguousarray(
                self.d_blocks_re.transpose(0, 2, 1), dtype=np.float64
            )
            if n_d > 0
            else np.empty((0, n_b, n_b), dtype=np.float64)
        )
        self._d_blocks_t_im = (
            np.ascontiguousarray(
                self.d_blocks_im.transpose(0, 2, 1), dtype=np.float64
            )
            if (n_d > 0 and self.is_complex)
            else np.empty((0, n_b, n_b), dtype=np.float64)
        )
        self._d_blk_id = np.arange(n_d, dtype=np.int32)
        self._d_src_rows = _make_rows(self.d_row_ptr, self.d_src)
        self._d_id_rows = _make_rows(self.d_row_ptr, self._d_blk_id)
        self._bound_plans: dict[tuple[bool, bool, bool, bool], tuple[Any, ...]] = {}

        # Flatten UV blocks into mode-level (V, U^T) tables
        n_uvm = int(np.sum(self.uv_rank)) if self.uv_rank.size > 0 else 0
        self._n_uv_modes = n_uvm
        if n_uvm > 0:
            uv_mode_ptr = np.zeros(n_p + 1, dtype=np.int32)
            uv_mode_src = np.empty(n_uvm, dtype=np.int32)
            uv_ut_re = np.empty((n_uvm, n_b), dtype=np.float64)
            uv_ut_im = (
                np.empty((n_uvm, n_b), dtype=np.float64)
                if self.is_complex
                else np.empty((0, n_b), dtype=np.float64)
            )
            pos = 0
            for i in range(n_p):
                uv_mode_ptr[i] = pos
                for k in range(int(self.uv_row_ptr[i]), int(self.uv_row_ptr[i + 1])):
                    r = int(self.uv_rank[k])
                    uo = int(self.uv_u_off[k])
                    uv_mode_src[pos : pos + r] = int(self.uv_src[k])
                    uv_ut_re[pos : pos + r] = self.uv_u_re[
                        uo : uo + n_b * r
                    ].reshape(n_b, r).T
                    if self.is_complex:
                        uv_ut_im[pos : pos + r] = self.uv_u_im[
                            uo : uo + n_b * r
                        ].reshape(n_b, r).T
                    pos += r
            uv_mode_ptr[n_p] = pos
            uv_mode_src.setflags(write=False)
            self._uv_mode_src = uv_mode_src
            self._uv_mode_id_rows = _make_rows(
                uv_mode_ptr, np.arange(n_uvm, dtype=np.int32)
            )
            self._uv_v_re_2d = np.ascontiguousarray(
                self.uv_v_re.reshape(n_uvm, n_b), dtype=np.float64
            )
            self._uv_v_im_2d = (
                np.ascontiguousarray(
                    self.uv_v_im.reshape(n_uvm, n_b), dtype=np.float64
                )
                if self.is_complex
                else np.empty((0, n_b), dtype=np.float64)
            )
            self._uv_ut_re_2d = uv_ut_re
            self._uv_ut_im_2d = uv_ut_im
        else:
            self._uv_mode_src = np.empty(0, dtype=np.int32)
            self._uv_mode_id_rows = None
            self._uv_v_re_2d = np.empty((0, n_b), dtype=np.float64)
            self._uv_v_im_2d = np.empty((0, n_b), dtype=np.float64)
            self._uv_ut_re_2d = np.empty((0, n_b), dtype=np.float64)
            self._uv_ut_im_2d = np.empty((0, n_b), dtype=np.float64)

        # Flatten Row-ID blocks into mode-projection + skel/rest CSR tables
        n_idm = int(np.sum(self.id_rank)) if self.id_rank.size > 0 else 0
        self._n_id_modes = n_idm
        if n_idm > 0:
            id_mode_src = np.empty(n_idm, dtype=np.int32)
            skel_ptr = np.zeros(n_p + 1, dtype=np.int32)
            skel_row = np.empty(n_idm, dtype=np.int32)
            rest_ptr = np.zeros(n_p + 1, dtype=np.int32)
            n_rest_entries = int(self.id_t_re.size)
            rest_row = np.empty(n_rest_entries, dtype=np.int32)
            rest_mid = np.empty(n_rest_entries, dtype=np.int32)
            id_t_t_re = np.empty(n_rest_entries, dtype=np.float64)
            id_t_t_im = (
                np.empty(n_rest_entries, dtype=np.float64)
                if self.is_complex
                else np.empty(0, dtype=np.float64)
            )
            m_pos = 0
            r_pos = 0
            for i in range(n_p):
                skel_ptr[i] = m_pos
                rest_ptr[i] = r_pos
                for k in range(int(self.id_row_ptr[i]), int(self.id_row_ptr[i + 1])):
                    r = int(self.id_rank[k])
                    n_rest = n_b - r
                    io = int(self.id_idx_off[k])
                    to = int(self.id_t_off[k])
                    id_mode_src[m_pos : m_pos + r] = int(self.id_src[k])
                    skel_row[m_pos : m_pos + r] = self.id_idx_data[io : io + r]
                    if n_rest > 0:
                        r_slice = self.id_idx_data[io + r : io + n_b]
                        cnt = n_rest * r
                        # Mode-major order: consecutive entries scatter to distinct
                        # target rows (eliminates read-modify-write hazard) while
                        # keeping z[m] resident across all n_rest rows of mode m.
                        rest_row[r_pos : r_pos + cnt] = np.tile(r_slice, r)
                        rest_mid[r_pos : r_pos + cnt] = np.repeat(
                            np.arange(m_pos, m_pos + r, dtype=np.int32), n_rest
                        )
                        id_t_t_re[r_pos : r_pos + cnt] = (
                            self.id_t_re[to : to + cnt]
                            .reshape(n_rest, r)
                            .T.ravel()
                        )
                        if self.is_complex:
                            id_t_t_im[r_pos : r_pos + cnt] = (
                                self.id_t_im[to : to + cnt]
                                .reshape(n_rest, r)
                                .T.ravel()
                            )
                        r_pos += cnt
                    m_pos += r
            skel_ptr[n_p] = m_pos
            rest_ptr[n_p] = r_pos
            id_mode_src.setflags(write=False)
            self._id_mode_src = id_mode_src
            self._id_v_re_2d = np.ascontiguousarray(
                self.id_v_re.reshape(n_idm, n_b), dtype=np.float64
            )
            self._id_v_im_2d = (
                np.ascontiguousarray(
                    self.id_v_im.reshape(n_idm, n_b), dtype=np.float64
                )
                if self.is_complex
                else np.empty((0, n_b), dtype=np.float64)
            )
            self._id_skel_row_rows = _make_rows(skel_ptr, skel_row)
            self._id_skel_mid_rows = _make_rows(
                skel_ptr, np.arange(n_idm, dtype=np.int32)
            )
            self._n_id_rest_entries = n_rest_entries
            if n_rest_entries > 0:
                self._id_rest_row_rows = _make_rows(rest_ptr, rest_row)
                self._id_rest_mid_rows = _make_rows(rest_ptr, rest_mid)
                self._id_t_re_rows = _make_rows(rest_ptr, id_t_t_re)
                self._id_t_im_rows = (
                    _make_rows(rest_ptr, id_t_t_im) if self.is_complex else None
                )
            else:
                self._id_rest_row_rows = None
                self._id_rest_mid_rows = None
                self._id_t_re_rows = None
                self._id_t_im_rows = None
        else:
            self._id_mode_src = np.empty(0, dtype=np.int32)
            self._n_id_rest_entries = 0
            self._id_skel_row_rows = None
            self._id_skel_mid_rows = None
            self._id_rest_row_rows = None
            self._id_rest_mid_rows = None
            self._id_t_re_rows = None
            self._id_t_im_rows = None

    @classmethod
    def from_operator(
        cls,
        op: CompressedBBQOperator,
        *,
        low_rank_format: LowRankFormat = "row_id",
        dense_breakeven: float = 0.85,
    ) -> CompiledHybridNearField:
        """Pack a scalar ``CompressedBBQOperator`` into fused hybrid CSR.

        Parameters
        ----------
        op:
            Assembled scalar
            :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.
        low_rank_format:
            ``"row_id"`` preserves Row-ID ``(V, T, skel, rest)`` blocks with
            storage ``(2 * n_b - r) * r``; ``"uv"`` stores contiguous
            ``U @ (V @ x)`` blocks with storage ``2 * n_b * r``.
        dense_breakeven:
            Promote any low-rank block whose factor storage exceeds
            ``dense_breakeven * n_b ** 2`` into a single-pass dense block.
        """
        if op.spec.is_stokeslet:
            raise ValueError(
                "CompiledHybridNearField supports scalar kernels "
                "(laplace, yukawa, helmholtz) only"
            )
        if low_rank_format not in ("row_id", "uv"):
            raise ValueError(
                f"low_rank_format must be 'row_id' or 'uv', got {low_rank_format!r}"
            )
        t0 = time.perf_counter()
        n_p = op.surface.n_panels
        n_b = op.surface.n_b
        is_cplx = bool(
            np.iscomplexobj(op.self_blocks)
            or any(
                np.iscomplexobj(b.u_factor)
                or (b.v_factor is not None and np.iscomplexobj(b.v_factor))
                for b in op.near_blocks
            )
        )
        dt = np.dtype(np.complex128 if is_cplx else np.float64)
        dense_thresh = float(dense_breakeven) * float(n_b * n_b)

        dense_per_tgt: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)}
            for i in range(n_p)
        ]
        uv_per_tgt: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        id_per_tgt: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = [[] for _ in range(n_p)]

        for blk in op.near_blocks:
            if blk.rank == 0:
                continue
            i = int(blk.target_patch)
            j = int(blk.source_patch)
            full_rows = _is_full_index(blk.row_idx, n_b)
            full_cols = _is_full_index(blk.col_idx, n_b)

            if (
                blk.is_dense_active
                or blk.v_factor is None
                or not (full_rows and full_cols)
            ):
                mat = _expand_block_to_dense(blk, n_b, dt)
                if j in dense_per_tgt[i]:
                    dense_per_tgt[i][j] += mat
                else:
                    dense_per_tgt[i][j] = mat
                continue

            r = int(blk.rank)
            has_id = blk.skel_rows is not None and blk.rest_rows is not None

            if low_rank_format == "row_id" and has_id:
                cost = (2 * n_b - r) * r
                if cost < dense_thresh:
                    assert blk.skel_rows is not None
                    assert blk.rest_rows is not None
                    v_arr = np.ascontiguousarray(blk.v_factor, dtype=dt)
                    t_arr = np.ascontiguousarray(blk.u_factor, dtype=dt)
                    sk = np.ascontiguousarray(blk.skel_rows, dtype=np.int32)
                    rs = np.ascontiguousarray(blk.rest_rows, dtype=np.int32)
                    id_per_tgt[i].append((j, v_arr, t_arr, sk, rs))
                    continue
            else:
                cost = 2 * n_b * r
                if cost < dense_thresh:
                    v_arr = np.ascontiguousarray(blk.v_factor, dtype=dt)
                    if has_id:
                        assert blk.skel_rows is not None
                        assert blk.rest_rows is not None
                        u_arr = np.zeros((n_b, r), dtype=dt)
                        u_arr[blk.skel_rows, np.arange(r)] = 1.0
                        if len(blk.rest_rows) > 0:
                            u_arr[blk.rest_rows, :] = blk.u_factor.astype(
                                dt, copy=False
                            )
                    else:
                        u_arr = np.ascontiguousarray(blk.u_factor, dtype=dt)
                    uv_per_tgt[i].append((j, v_arr, u_arr))
                    continue

            # Promote high-rank block to single-pass dense CSR
            mat = _expand_block_to_dense(blk, n_b, dt)
            if j in dense_per_tgt[i]:
                dense_per_tgt[i][j] += mat
            else:
                dense_per_tgt[i][j] = mat

        # Pack dense CSR
        n_d = sum(len(d) for d in dense_per_tgt)
        d_row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        d_src = np.empty(n_d, dtype=np.int32)
        d_blocks = np.empty((n_d, n_b, n_b), dtype=dt)
        pos = 0
        for i in range(n_p):
            d_row_ptr[i] = pos
            for j in sorted(dense_per_tgt[i].keys()):
                d_src[pos] = j
                d_blocks[pos] = dense_per_tgt[i][j]
                pos += 1
        d_row_ptr[n_p] = pos

        # Pack UV CSR
        n_uv = sum(len(lst) for lst in uv_per_tgt)
        uv_row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        uv_src = np.empty(n_uv, dtype=np.int32)
        uv_rank = np.empty(n_uv, dtype=np.int32)
        uv_v_off = np.empty(n_uv, dtype=np.int64)
        uv_u_off = np.empty(n_uv, dtype=np.int64)
        tot_uv_v = sum(v.size for lst in uv_per_tgt for _, v, _ in lst)
        tot_uv_u = sum(u.size for lst in uv_per_tgt for _, _, u in lst)
        uv_v_buf = np.empty(tot_uv_v, dtype=dt)
        uv_u_buf = np.empty(tot_uv_u, dtype=dt)
        pos = 0
        vo = 0
        uo = 0
        for i in range(n_p):
            uv_row_ptr[i] = pos
            for j, v_arr, u_arr in uv_per_tgt[i]:
                r = int(v_arr.shape[0])
                uv_src[pos] = j
                uv_rank[pos] = r
                uv_v_off[pos] = vo
                uv_u_off[pos] = uo
                nv = v_arr.size
                nu = u_arr.size
                uv_v_buf[vo : vo + nv] = v_arr.ravel()
                uv_u_buf[uo : uo + nu] = u_arr.ravel()
                vo += nv
                uo += nu
                pos += 1
        uv_row_ptr[n_p] = pos

        # Pack Row-ID CSR
        n_id = sum(len(lst) for lst in id_per_tgt)
        id_row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        id_src = np.empty(n_id, dtype=np.int32)
        id_rank = np.empty(n_id, dtype=np.int32)
        id_v_off = np.empty(n_id, dtype=np.int64)
        id_t_off = np.empty(n_id, dtype=np.int64)
        id_idx_off = np.empty(n_id, dtype=np.int64)
        tot_id_v = sum(v.size for lst in id_per_tgt for _, v, _, _, _ in lst)
        tot_id_t = sum(t.size for lst in id_per_tgt for _, _, t, _, _ in lst)
        id_v_buf = np.empty(tot_id_v, dtype=dt)
        id_t_buf = np.empty(tot_id_t, dtype=dt)
        id_idx_buf = np.empty(n_id * n_b, dtype=np.int32)
        pos = 0
        vo = 0
        to = 0
        io = 0
        for i in range(n_p):
            id_row_ptr[i] = pos
            for j, v_arr, t_arr, sk, rs in id_per_tgt[i]:
                r = int(v_arr.shape[0])
                id_src[pos] = j
                id_rank[pos] = r
                id_v_off[pos] = vo
                id_t_off[pos] = to
                id_idx_off[pos] = io
                nv = v_arr.size
                nt = t_arr.size
                id_v_buf[vo : vo + nv] = v_arr.ravel()
                if nt > 0:
                    id_t_buf[to : to + nt] = t_arr.ravel()
                id_idx_buf[io : io + r] = sk
                if len(rs) > 0:
                    id_idx_buf[io + r : io + n_b] = rs
                vo += nv
                to += nt
                io += n_b
                pos += 1
        id_row_ptr[n_p] = pos

        def _split(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if is_cplx:
                return (
                    np.ascontiguousarray(np.real(arr), dtype=np.float64),
                    np.ascontiguousarray(np.imag(arr), dtype=np.float64),
                )
            return (
                np.ascontiguousarray(arr, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        d_re, d_im = _split(d_blocks)
        uv_vr, uv_vi = _split(uv_v_buf)
        uv_ur, uv_ui = _split(uv_u_buf)
        id_vr, id_vi = _split(id_v_buf)
        id_tr, id_ti = _split(id_t_buf)
        pack_ms = (time.perf_counter() - t0) * 1e3

        return cls(
            n_panels=n_p,
            n_b=n_b,
            is_complex=is_cplx,
            low_rank_format=low_rank_format,
            dense_breakeven=dense_breakeven,
            d_row_ptr=d_row_ptr,
            d_src=d_src,
            d_blocks_re=d_re,
            d_blocks_im=d_im,
            uv_row_ptr=uv_row_ptr,
            uv_src=uv_src,
            uv_rank=uv_rank,
            uv_v_off=uv_v_off,
            uv_u_off=uv_u_off,
            uv_v_re=uv_vr,
            uv_v_im=uv_vi,
            uv_u_re=uv_ur,
            uv_u_im=uv_ui,
            id_row_ptr=id_row_ptr,
            id_src=id_src,
            id_rank=id_rank,
            id_v_off=id_v_off,
            id_t_off=id_t_off,
            id_idx_off=id_idx_off,
            id_v_re=id_vr,
            id_v_im=id_vi,
            id_t_re=id_tr,
            id_t_im=id_ti,
            id_idx_data=id_idx_buf,
            pack_ms=pack_ms,
        )

    def _get_bound_plan(
        self, *, is_cplx: bool, par: bool, par_uv: bool, par_id: bool
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty stages + staging buffers."""
        key = (bool(is_cplx), bool(par), bool(par_uv), bool(par_id))
        plan = self._bound_plans.get(key)
        if plan is not None:
            return plan
        n_p, n_b = self.n_panels, self.n_b
        stages: list[Any] = []
        if not is_cplx:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.zeros((n_p, n_b), dtype=np.float64)
            if self.d_src.size > 0:
                stages.append(
                    _surface_bie_kernel("dense_csr_apply", "<f8", parallel=par).bind(
                        blk_src=self._d_src_rows,
                        blk_id=self._d_id_rows,
                        blocks_t=self._d_blocks_t_re,
                        x=x_re,
                        y=y_re,
                    )
                )
            if self._n_uv_modes > 0:
                z_uv = np.empty(self._n_uv_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", "<f8", parallel=par_uv).bind(
                        mode_src=self._uv_mode_src,
                        v_modes=self._uv_v_re_2d,
                        x=x_re,
                        z=z_uv,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", "<f8", parallel=par
                    ).bind(
                        mode_id=self._uv_mode_id_rows,
                        u_t_modes=self._uv_ut_re_2d,
                        z=z_uv,
                        y=y_re,
                    )
                )
            if self._n_id_modes > 0:
                z_id = np.empty(self._n_id_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", "<f8", parallel=par_id).bind(
                        mode_src=self._id_mode_src,
                        v_modes=self._id_v_re_2d,
                        x=x_re,
                        z=z_id,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "row_id_skel_csr_add", "<f8", parallel=par
                    ).bind(
                        skel_row=self._id_skel_row_rows,
                        skel_mid=self._id_skel_mid_rows,
                        z=z_id,
                        y=y_re,
                    )
                )
                if self._n_id_rest_entries > 0:
                    stages.append(
                        _surface_bie_kernel(
                            "row_id_rest_csr_add", "<f8", parallel=par
                        ).bind(
                            rest_row=self._id_rest_row_rows,
                            rest_mid=self._id_rest_mid_rows,
                            t_val=self._id_t_re_rows,
                            z=z_id,
                            y=y_re,
                        )
                    )
            plan = (x_re, None, y_re, None, tuple(stages))
        else:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            x_im = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.zeros((n_p, n_b), dtype=np.float64)
            y_im = np.zeros((n_p, n_b), dtype=np.float64)
            if self.d_src.size > 0:
                stages.append(
                    _surface_bie_kernel(
                        "dense_csr_apply", "<c16", parallel=par
                    ).bind(
                        blk_src=self._d_src_rows,
                        blk_id=self._d_id_rows,
                        blocks_t_re=self._d_blocks_t_re,
                        blocks_t_im=self._d_blocks_t_im,
                        x_re=x_re,
                        x_im=x_im,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            if self._n_uv_modes > 0:
                zr_uv = np.empty(self._n_uv_modes, dtype=np.float64)
                zi_uv = np.empty(self._n_uv_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", "<c16", parallel=par_uv).bind(
                        mode_src=self._uv_mode_src,
                        v_modes_re=self._uv_v_re_2d,
                        v_modes_im=self._uv_v_im_2d,
                        x_re=x_re,
                        x_im=x_im,
                        z_re=zr_uv,
                        z_im=zi_uv,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", "<c16", parallel=par
                    ).bind(
                        mode_id=self._uv_mode_id_rows,
                        u_t_modes_re=self._uv_ut_re_2d,
                        u_t_modes_im=self._uv_ut_im_2d,
                        z_re=zr_uv,
                        z_im=zi_uv,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            if self._n_id_modes > 0:
                zr_id = np.empty(self._n_id_modes, dtype=np.float64)
                zi_id = np.empty(self._n_id_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", "<c16", parallel=par_id).bind(
                        mode_src=self._id_mode_src,
                        v_modes_re=self._id_v_re_2d,
                        v_modes_im=self._id_v_im_2d,
                        x_re=x_re,
                        x_im=x_im,
                        z_re=zr_id,
                        z_im=zi_id,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "row_id_skel_csr_add", "<c16", parallel=par
                    ).bind(
                        skel_row=self._id_skel_row_rows,
                        skel_mid=self._id_skel_mid_rows,
                        z_re=zr_id,
                        z_im=zi_id,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
                if self._n_id_rest_entries > 0:
                    stages.append(
                        _surface_bie_kernel(
                            "row_id_rest_csr_add", "<c16", parallel=par
                        ).bind(
                            rest_row=self._id_rest_row_rows,
                            rest_mid=self._id_rest_mid_rows,
                            t_val_re=self._id_t_re_rows,
                            t_val_im=self._id_t_im_rows,
                            z_re=zr_id,
                            z_im=zi_id,
                            y_re=y_re,
                            y_im=y_im,
                        )
                    )
            plan = (x_re, x_im, y_re, y_im, tuple(stages))
        self._bound_plans[key] = plan
        return plan

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> np.ndarray:
        """Apply the fused hybrid dense + low-rank near-field operator."""
        n_p, n_b = self.n_panels, self.n_b
        n_tot = n_p * n_b
        vec = np.asarray(density).reshape(n_tot)
        vec_cplx = bool(np.iscomplexobj(vec))
        use_c = bool(use_compiled) and compiled_backend_available()
        par = int(n_threads) != 1 and n_p >= 4
        par_uv = int(n_threads) != 1 and self._n_uv_modes >= 32
        par_id = int(n_threads) != 1 and self._n_id_modes >= 32

        if not self.is_complex and not vec_cplx:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            if use_c:
                x_re, _, y_re, _, stages = self._get_bound_plan(
                    is_cplx=False, par=par, par_uv=par_uv, par_id=par_id
                )
                np.copyto(x_re, x.reshape(n_p, n_b))
                if self.d_src.size == 0:
                    y_re.fill(0.0)
                for fn in stages:
                    fn()
                return y_re.reshape(n_tot).copy()
            return self._apply_numpy(x, complex_mode=False)

        if not self.is_complex and vec_cplx:
            xr = np.ascontiguousarray(np.real(vec), dtype=np.float64)
            xi = np.ascontiguousarray(np.imag(vec), dtype=np.float64)
            return self.apply(xr, n_threads=n_threads, use_compiled=use_compiled) + (
                1j * self.apply(xi, n_threads=n_threads, use_compiled=use_compiled)
            )

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if use_c:
            x_re, x_im, y_re, y_im, stages = self._get_bound_plan(
                is_cplx=True, par=par, par_uv=par_uv, par_id=par_id
            )
            np.copyto(x_re, xr.reshape(n_p, n_b))
            np.copyto(x_im, xi.reshape(n_p, n_b))
            if self.d_src.size == 0:
                y_re.fill(0.0)
                y_im.fill(0.0)
            for fn in stages:
                fn()
            return (y_re + 1j * y_im).reshape(n_tot)
        return self._apply_numpy(xc, complex_mode=True)

    def _apply_numpy(self, x: np.ndarray, *, complex_mode: bool) -> np.ndarray:
        """Pure-NumPy fallback matching the compiled hybrid CSR kernel."""
        n_p, n_b = self.n_panels, self.n_b
        dt = np.complex128 if complex_mode else np.float64
        xp = x.reshape(n_p, n_b).astype(dt, copy=False)
        y = np.zeros((n_p, n_b), dtype=dt)

        def _view(re: np.ndarray, im: np.ndarray, s: int, e: int) -> np.ndarray:
            return (re[s:e] + 1j * im[s:e]) if complex_mode else re[s:e]

        for i in range(n_p):
            ds, de = int(self.d_row_ptr[i]), int(self.d_row_ptr[i + 1])
            for b in range(ds, de):
                blk = (
                    self.d_blocks_re[b] + 1j * self.d_blocks_im[b]
                    if complex_mode
                    else self.d_blocks_re[b]
                )
                y[i] += blk @ xp[self.d_src[b]]

            us, ue = int(self.uv_row_ptr[i]), int(self.uv_row_ptr[i + 1])
            for k in range(us, ue):
                r = int(self.uv_rank[k])
                vo = int(self.uv_v_off[k])
                uo = int(self.uv_u_off[k])
                vk = _view(
                    self.uv_v_re, self.uv_v_im, vo, vo + r * n_b
                ).reshape(r, n_b)
                uk = _view(
                    self.uv_u_re, self.uv_u_im, uo, uo + n_b * r
                ).reshape(n_b, r)
                y[i] += uk @ (vk @ xp[self.uv_src[k]])

            is_, ie = int(self.id_row_ptr[i]), int(self.id_row_ptr[i + 1])
            for k in range(is_, ie):
                r = int(self.id_rank[k])
                n_rest = n_b - r
                vo = int(self.id_v_off[k])
                to = int(self.id_t_off[k])
                io = int(self.id_idx_off[k])
                vk = _view(
                    self.id_v_re, self.id_v_im, vo, vo + r * n_b
                ).reshape(r, n_b)
                z = vk @ xp[self.id_src[k]]
                skel = self.id_idx_data[io : io + r]
                y[i, skel] += z
                if n_rest > 0:
                    rest = self.id_idx_data[io + r : io + n_b]
                    tk = _view(
                        self.id_t_re, self.id_t_im, to, to + n_rest * r
                    ).reshape(n_rest, r)
                    y[i, rest] += tk @ z

        return y.reshape(n_p * n_b)

    def benchmark_applies(
        self,
        density: np.ndarray,
        n_applies: int = 20,
        *,
        n_threads: int = 0,
        warmup: int = 2,
        use_compiled: bool = True,
    ) -> float:
        """Measure wall time in milliseconds for ``n_applies`` hybrid applies."""
        for _ in range(max(0, int(warmup))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        t0 = time.perf_counter()
        for _ in range(max(1, int(n_applies))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        return (time.perf_counter() - t0) * 1e3

