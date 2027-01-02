# SPDX-License-Identifier: MIT
"""Folded List 1 products: mirrored neighbours share one matrix product."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from volumential._runtime.host import aligned_empty
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._array_memory import retained_bytes
from volumential.fmm.near_field_selection import NearFieldUnsupportedError
from volumential.tables.list1._execute import (
    _register_list1_fold_error,
    _validate_list1_fold,
)


#: Values of the user option ``list1_fold``.
List1Fold = bool | Literal["auto"]
CHUNK_BYTES, COPY_BYTES, _MAX_TILE_ROWS = 2 * 1024 * 1024, 2 * 1024 * 1024, 12
_AUTO_MIN_ORDER = 4
_ZERO_BLOCK_TOL = {"d": 1.0e-13, "f": 1.0e-6}
_SYMMETRY_NOISE_WARN_MAX = {"d": 1.0e-6, "f": 1.0e-3}


class List1FoldUnsupportedError(NearFieldUnsupportedError):
    """``list1_fold=True`` was requested where folding is not available."""


_register_list1_fold_error(List1FoldUnsupportedError)


def validate_list1_fold(value: Any, *, name: str = "list1_fold") -> List1Fold:
    """Return *value* if bool or ``"auto"``, else raise :class:`ValueError`."""
    return _validate_list1_fold(value, name=name)


def auto_folds_orbit_tables(*, dim: int, quad_order: int, dtype: Any) -> bool:
    """Return whether ``list1_fold="auto"`` folds the orbit-resident engine."""
    del quad_order, dtype
    return dim == 3


def auto_folds_uniform_grid(*, quad_order: int, n_boxes: int) -> bool:
    """Return whether ``list1_fold="auto"`` folds the uniform-grid apply."""
    return (
        quad_order >= _AUTO_MIN_ORDER
        and n_boxes >= 8
        and n_boxes * quad_order**3 >= 4096
    )


def folds_uniform_grid(choice: List1Fold, *, quad_order: int, n_boxes: int) -> bool:
    """Decide ``list1_fold`` on a uniform grid; raise if ``True`` cannot be met."""
    choice = validate_list1_fold(choice)
    if choice is False:
        return False
    if not native_c_available():
        if choice is True:
            raise List1FoldUnsupportedError(
                "list1_fold=True needs a working C99 compiler"
            )
        return False
    return choice is True or auto_folds_uniform_grid(
        quad_order=quad_order, n_boxes=n_boxes
    )


def fold_plan_bytes(
    src_counts: Sequence[int], tgt_counts: Sequence[int], masks: Sequence[int],
    *, n_boxes: int, n_threads: int = 1,
) -> int:
    """Return an upper bound for the fp64 bytes of a uniform-grid C fold plan."""
    w, n_src, n_tgt = 8, int(sum(src_counts)), int(sum(tgt_counts))
    n_pan = sum(-(-int(n) // w) for n in tgt_counts)
    tiles = -(-n_boxes // _MAX_TILE_ROWS) * _MAX_TILE_ROWS
    layouts: dict[int, int] = {}
    nums = idxs = n_x = 0
    for mask in masks:
        blks = [
            b for rest in range(8) if not rest & mask and (
                b := sum(
                    int(n) for s, n in enumerate(src_counts) if s & ~mask & 7 == rest
                )
            )
        ]
        n_j, n_slot = max(blks), 1 << int(mask).bit_count()
        n_m = layouts[mask] = len(blks) * n_j
        nums += n_pan * n_j * w + n_slot * n_m + n_boxes * (n_slot + 1)
        idxs += n_pan + n_boxes * (n_slot + 3)
        if n_slot > 1 and (xr := n_slot * n_m) > 0:
            rows = min(tiles, max(1, n_threads) * max(CHUNK_BYTES // (8 * xr), 12))
            n_x, n_b = max(n_x, rows * xr), -(-tiles // rows)
        else:
            n_b = 1
        nums += tiles * n_slot + n_b
        idxs += tiles * (n_slot + 1) + n_boxes
    nums += n_x + (n_boxes + 12) * n_pan * w + n_src + n_tgt + n_pan * (w + 1)
    idxs += 3 * n_tgt
    for n_m in layouts.values():
        nums += n_boxes * n_m + n_src + 8
        idxs += n_m
    if 8 * n_boxes * max(n_src, n_tgt) <= COPY_BYTES:
        nums += n_boxes * (n_src + n_tgt)
    return 8 * (nums + 8 * (len(masks) + len(layouts) + 5)) + 4 * idxs


def parity_sign(code: Any, parity: Any) -> np.ndarray:
    """Return ``(-1)**popcount(code & parity)`` as ``float64``."""
    a = np.asarray(code, dtype=np.int64) & np.asarray(parity, dtype=np.int64)
    return 1.0 - 2.0 * (((a & 1) + ((a >> 1) & 1) + ((a >> 2) & 1)) & 1)


@dataclass(frozen=True)
class FoldPattern:
    """One interaction matrix ``(n_src, n_tgt)`` and box pairs sharing it."""

    matrix: np.ndarray
    tbox: np.ndarray
    sbox: np.ndarray
    code: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class FoldReport:
    """Counts and storage summary of a :class:`List1FoldPlan`."""

    n_pairs: int
    n_products: int
    multiplications: int
    pair_multiplications: int
    table_bytes: int
    index_bytes: int

    @property
    def savings_ratio(self) -> float:
        """Ratio of pairwise multiplications to folded multiplications."""
        return (
            float(self.pair_multiplications / self.multiplications)
            if self.multiplications > 0 else 1.0
        )


@dataclass(frozen=True)
class SourceLayout:
    """Source-mode ordering into blocks sharing unmasked parity bits."""

    idx: np.ndarray
    blocks: tuple[np.ndarray, ...]
    block_of: np.ndarray


@dataclass(frozen=True)
class FoldStep:
    """Backend-independent rows and packed panels of one folded matrix step."""

    layout: int
    n_in: int
    n_out: int
    n_rows: int
    multiplications: int
    in_box: np.ndarray
    in_wt: np.ndarray
    in_sgn: np.ndarray
    x_blk: np.ndarray
    t_pan: np.ndarray
    out_row: np.ndarray
    out_slot: np.ndarray
    out_wt: np.ndarray
    out_box: np.ndarray


def _build_panels(
    parity: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack *parity* classes into ``(par, panel_class, modes, position)``."""
    par = np.asarray(parity, dtype=np.int64) & 7
    pcls, rows = [], []
    for k in range(8):
        idx = np.flatnonzero(par == k)
        for st in range(0, idx.size, width):
            row = np.full(width, -1, dtype=np.int64)
            part = idx[st : st + width]
            row[: part.size] = part
            rows.append(row)
            pcls.append(k)
    modes = np.stack(rows) if rows else np.zeros((0, width), dtype=np.int64)
    pos, flat = np.empty(par.size, dtype=np.int32), modes.ravel()
    used = np.flatnonzero(flat >= 0)
    pos[flat[used]] = used
    return par, np.asarray(pcls, dtype=np.int64), modes, pos


def _diff_block_rel_max(
    matrix: np.ndarray, src_par: np.ndarray, tgt_par: np.ndarray
) -> np.ndarray:
    """Return max relative ``|T[k, s]|`` for each parity difference ``d = k ^ s``."""
    mag, rel = np.abs(matrix), np.zeros(8, dtype=np.float64)
    largest = float(mag.max()) if mag.size else 0.0
    if largest == 0.0:
        return rel
    inv = 1.0 / largest
    for s in np.unique(src_par):
        cmax = mag[src_par == s].max(axis=0)
        for k in np.unique(tgt_par):
            d = int(k ^ s)
            rel[d] = max(rel[d], float(cmax[tgt_par == k].max()) * inv)
    return rel


def _slot_layout(active: np.ndarray) -> tuple[int, tuple[int, ...], np.ndarray]:
    """Return ``(d0, bits, d_values)`` for the smallest coset covering *active*."""
    ds = np.flatnonzero(active)
    d0, mask = int(ds[0]), 0
    for d in ds.tolist():
        mask |= d ^ d0
    bits = tuple(b for b in range(3) if mask >> b & 1)
    d0 &= ~mask
    d_vals = np.array([
        d0 | sum(((i >> j) & 1) << b for j, b in enumerate(bits))
        for i in range(1 << len(bits))
    ], dtype=np.int64)
    return d0, bits, d_vals


def _occurrence(keys: np.ndarray) -> np.ndarray:
    """Return for every entry how many equal entries precede it."""
    order = np.argsort(keys, kind="stable")
    k_s, idx = keys[order], np.arange(keys.size)
    first = np.r_[True, k_s[1:] != k_s[:-1]] if k_s.size else np.zeros(0, bool)
    occ = np.empty(k_s.size, dtype=np.int64)
    occ[order] = idx - np.maximum.accumulate(np.where(first, idx, 0))
    return occ


def _slot_bits(codes: np.ndarray, bits: tuple[int, ...]) -> np.ndarray:
    """Pack the selected *bits* of *codes* contiguously from bit 0."""
    ci = np.asarray(codes, dtype=np.int64)
    out = np.zeros(ci.shape, dtype=np.int64)
    for j, b in enumerate(bits):
        out |= ((ci >> b) & 1) << j
    return out


class List1FoldPlan:
    """Backend-agnostic folded apply plan for a fixed set of box pairs."""

    def __init__(
        self, patterns: Sequence[FoldPattern], src_parity: np.ndarray,
        tgt_parity: np.ndarray, *, n_sbox: int, n_tbox: int, dtype: Any,
        zero_block_tol: float | None = None,
    ) -> None:
        self.dtype = np.dtype(dtype)
        if self.dtype.char not in "fdFD":
            raise ValueError(f"unsupported dtype for folded List 1: {self.dtype}")
        self.n_sbox, self.n_tbox = int(n_sbox), int(n_tbox)
        self.n_src, self.n_tgt = int(np.size(src_parity)), int(np.size(tgt_parity))
        self.parts = 2 if self.dtype.kind == "c" else 1
        self.real_dtype = np.dtype(self.dtype.char.lower())
        self._zero_block_tol = (
            _ZERO_BLOCK_TOL[self.real_dtype.char]
            if zero_block_tol is None else float(zero_block_tol)
        )
        self.width = 64 // self.real_dtype.itemsize
        self._src_par = np.repeat(np.asarray(src_parity, np.int64) & 7, self.parts)
        self._tgt_par, self._tgt_pcls, self._tgt_modes, self.tgt_position = (
            _build_panels(np.repeat(tgt_parity, self.parts), self.width)
        )
        self.n_panel = int(self._tgt_pcls.size)
        self.layouts: list[SourceLayout] = []
        self._layout_of: dict[int, int] = {}
        self.steps: list[FoldStep] = []
        self._packed_tables: list[np.ndarray] = []
        self._pattern_specs: list[tuple[int, np.ndarray, np.ndarray] | None] = []
        self._table_version = 0
        self._sym_warns: list[float] = []
        n_pairs = 0
        for pat in patterns:
            if pat.matrix.shape != (self.n_src, self.n_tgt):
                raise ValueError(
                    f"pattern matrix has shape {pat.matrix.shape}, expected "
                    f"{(self.n_src, self.n_tgt)}"
                )
            n_pairs += int(pat.tbox.size)
            if pat.tbox.size:
                self._add_pattern(pat)
            else:
                self._pattern_specs.append(None)
        seen_sh: list[np.ndarray] = []
        idx_b = sum(int(a.idx.nbytes) for a in self.layouts)
        for s in self.steps:
            for k, arr in vars(s).items():
                if k == "t_pan" or not isinstance(arr, np.ndarray) or not arr.size:
                    continue
                if k in ("in_sgn", "x_blk"):
                    if any(arr is p for p in seen_sh):
                        continue
                    seen_sh.append(arr)
                idx_b += int(arr.nbytes)
        self.report = FoldReport(
            n_pairs, sum(s.n_rows for s in self.steps),
            sum(s.multiplications for s in self.steps),
            n_pairs * self.n_src * self.n_tgt * self.parts**2,
            sum(int(t.nbytes) for t in self._packed_tables), idx_b,
        )
        if self._sym_warns:
            warnings.warn(
                f"List1FoldPlan: small off-symmetry entries (up to "
                f"{max(self._sym_warns):.2e}) on {len(self._sym_warns)} pattern(s) "
                f"reduced folding savings to {self.report.savings_ratio:.2f}x.",
                UserWarning, stacklevel=2,
            )
        self._runners: dict[Any, Any] = {}
        self._lock = threading.RLock()

    def __getstate__(self) -> dict[str, Any]:
        """Leave out compiled runners; they rebind on the next apply."""
        return {**self.__dict__, "_runners": {}, "_lock": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    @property
    def nbytes(self) -> int:
        """Host bytes of matrices, index arrays, and work arrays held now."""
        return retained_bytes(self)

    @property
    def device_bytes(self) -> int:
        """Bytes of copies resident in OpenCL buffers."""
        return sum(r.device_bytes for r in self._runners.values())

    def _real_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Return *mat*, or its real-block equivalent on ``(re, im)`` pairs."""
        if self.parts == 1:
            return mat
        out = np.empty((2 * self.n_src, 2 * self.n_tgt), dtype=self.real_dtype)
        out[0::2, 0::2] = out[1::2, 1::2] = np.real(mat)
        out[0::2, 1::2], out[1::2, 0::2] = np.imag(mat), -np.imag(mat)
        return out

    def _layout(self, bits: tuple[int, ...]) -> int:
        """Return the source layout with one block per unmasked parity value."""
        mask = sum(1 << b for b in bits)
        if mask not in self._layout_of:
            rest = self._src_par & ~mask
            vals = np.unique(rest)
            blks = [
                b[np.argsort(self._src_par[b], kind="stable")]
                for v in vals for b in (np.flatnonzero(rest == v),)
            ]
            idx = np.zeros((len(blks), max(b.size for b in blks)), np.int32)
            for row, b in zip(idx, blks, strict=True):
                row[: b.size] = b
            bof = np.full(8, -1, dtype=np.int64)
            bof[vals] = np.arange(vals.size)
            self._layout_of[mask] = len(self.layouts)
            self.layouts.append(SourceLayout(idx, tuple(blks), bof))
        return self._layout_of[mask]

    def _pack(
        self, matrix: np.ndarray, layout: SourceLayout, block: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Pack *matrix* into aligned ``(n_pan_all, n_j, width)`` panels."""
        out = aligned_empty(
            (block.size, layout.idx.shape[1], self.width), self.real_dtype
        )
        out[...] = 0
        mults = 0
        for p, b in enumerate(block.tolist()):
            if b < 0:
                continue
            modes, cols = layout.blocks[b], self._tgt_modes[p % self.n_panel]
            keep = cols >= 0
            out[p][np.ix_(np.arange(modes.size), keep)] = matrix[
                np.ix_(modes, cols[keep])
            ]
            mults += modes.size * int(keep.sum())
        return out, mults

    def _add_pattern(self, pat: FoldPattern) -> None:
        """Plan gather or scatter steps for one :class:`FoldPattern`."""
        matrix = self._real_matrix(pat.matrix)
        rel = _diff_block_rel_max(matrix, self._src_par, self._tgt_par)
        active = rel > self._zero_block_tol
        if not active.any():
            self._pattern_specs.append(None)
            return
        d0, bits, d_vals = _slot_layout(active)
        dom = rel > _SYMMETRY_NOISE_WARN_MAX[self.real_dtype.char]
        if (
            dom.any()
            and _slot_layout(dom)[2].size < d_vals.size
            and (noisy := active & ~dom).any()
        ):
            self._sym_warns.append(float(rel[noisy].max()))
        cov = np.zeros(8, dtype=bool)
        cov[d_vals] = True
        code = np.asarray(pat.code, dtype=np.int64) & 7
        slot = _slot_bits(code, bits)
        wt = np.real(np.asarray(pat.scale)) * parity_sign(code, d0)
        tbox, sbox = np.asarray(pat.tbox, np.int64), np.asarray(pat.sbox, np.int64)
        n_slot = int(d_vals.size)
        tw, sw = _occurrence(tbox * n_slot + slot), _occurrence(sbox * n_slot + slot)
        n_g = np.unique(tbox * (int(tw.max()) + 1) + tw).size
        n_s = np.unique(sbox * (int(sw.max()) + 1) + sw).size
        if n_s < n_g and np.unique(tbox).size == tbox.size:
            lay_id, block, t_pan = self._add_scatter(
                matrix, d_vals, tbox, sbox, slot, sw, wt
            )
        else:
            lay_id, block, t_pan = self._add_gather_waves(
                matrix, d0, bits, tbox, sbox, slot, tw, wt
            )
        self._pattern_specs.append((lay_id, block, cov))
        self._packed_tables.append(t_pan)

    def _add_gather_waves(
        self, matrix: np.ndarray, d0: int, bits: tuple[int, ...], tbox: np.ndarray,
        sbox: np.ndarray, slot: np.ndarray, wave: np.ndarray, wt: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Append gather waves sharing one packed panel table."""
        n_slot, real = 1 << len(bits), self.real_dtype
        lay_id, mask = self._layout(bits), sum(1 << b for b in bits)
        lay, cls = self.layouts[lay_id], self._tgt_pcls
        block = lay.block_of[(cls & ~mask) ^ d0]
        t_pan, mults = self._pack(matrix, lay, block)
        in_sgn = np.ascontiguousarray(
            parity_sign(
                np.arange(n_slot)[:, None, None],
                _slot_bits(self._src_par[lay.idx], bits)[None],
            ),
            dtype=real,
        )
        x_blk = (
            _slot_bits(cls, bits) * len(lay.blocks) + np.maximum(block, 0)
        ).astype(np.int32)
        for w in range(int(wave.max()) + 1):
            sel = wave == w
            tb, sb, sl, wv = tbox[sel], sbox[sel], slot[sel], wt[sel]
            tgts, row = np.unique(tb, return_inverse=True)
            n_r = int(tgts.size)
            in_wt, out_wt = np.zeros((n_r, n_slot), real), np.ones(n_r, real)
            first = np.zeros(n_r, dtype=np.int32)
            first[row] = sb
            in_box = np.repeat(first[:, None], n_slot, axis=1)
            if n_slot == 1:
                out_wt[row] = wv
            else:
                in_box[row, sl], in_wt[row, sl] = sb, wv
            self.steps.append(FoldStep(
                lay_id, n_slot, 1, n_r, n_r * mults, in_box, in_wt, in_sgn, x_blk,
                t_pan, np.arange(n_r, dtype=np.int32), np.zeros(n_r, np.int32),
                out_wt, tgts.astype(np.int32),
            ))
        return lay_id, block, t_pan

    def _add_scatter(
        self, matrix: np.ndarray, d_vals: np.ndarray, tbox: np.ndarray,
        sbox: np.ndarray, slot: np.ndarray, wave: np.ndarray, wt: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Append one scatter step and return ``(layout_id, block, t_pan)``."""
        lay_id = self._layout(())
        lay = self.layouts[lay_id]
        block = lay.block_of[(self._tgt_pcls[None, :] ^ d_vals[:, None]).ravel()]
        t_pan, mults = self._pack(matrix, lay, block)
        n_w = int(wave.max()) + 1
        rkey, row = np.unique(sbox * n_w + wave, return_inverse=True)
        oi, none = np.lexsort((slot, row)), np.zeros((0, 1), self.real_dtype)
        self.steps.append(FoldStep(
            lay_id, 1, int(d_vals.size), int(rkey.size), int(rkey.size) * mults,
            (rkey // n_w).astype(np.int32)[:, None], none, none,
            np.maximum(block, 0).astype(np.int32), t_pan,
            row[oi].astype(np.int32), slot[oi].astype(np.int32),
            wt[oi].astype(self.real_dtype), tbox[oi].astype(np.int32),
        ))
        return lay_id, block, t_pan

    def packed_tables(self) -> tuple[np.ndarray, ...]:
        """Return copies of this plan's packed parity-block table arrays."""
        return tuple(arr.copy() for arr in self._packed_tables)

    def pack_matrices(
        self, matrices: Sequence[np.ndarray], *, check_symmetry: bool = True
    ) -> tuple[np.ndarray, ...]:
        """Pack new ``(n_src, n_tgt)`` matrices into this plan's panel layout."""
        if len(matrices) != len(self._pattern_specs):
            raise ValueError(
                f"expected {len(self._pattern_specs)} matrices, got {len(matrices)}"
            )
        tol = max(
            self._zero_block_tol,
            1.0e-12 if self.real_dtype.char == "d" else 1.0e-5,
        )
        out: list[np.ndarray] = []
        for i, (mat, spec) in enumerate(
            zip(matrices, self._pattern_specs, strict=True)
        ):
            arr = np.asarray(mat)
            if arr.shape != (self.n_src, self.n_tgt):
                raise ValueError(
                    f"matrix {i} shape {arr.shape} != {(self.n_src, self.n_tgt)}"
                )
            if spec is None:
                if check_symmetry and arr.size and float(np.max(np.abs(arr))) > 0:
                    raise ValueError(f"matrix {i} nonzero for inactive pattern")
                continue
            lay_id, block, cov = spec
            rmat = self._real_matrix(arr)
            if check_symmetry:
                rel = _diff_block_rel_max(rmat, self._src_par, self._tgt_par)
                if (~cov).any() and (leak := float(rel[~cov].max())) > tol:
                    raise ValueError(
                        f"matrix {i} has entries {leak:.2e} outside active blocks"
                    )
            out.append(self._pack(rmat, self.layouts[lay_id], block)[0])
        return tuple(out)

    def set_packed_tables(self, tables: Sequence[np.ndarray]) -> None:
        """Replace this plan's packed parity-block tables in place."""
        if len(tables) != len(self._packed_tables):
            raise ValueError(
                f"expected {len(self._packed_tables)} tables, got {len(tables)}"
            )
        with self._lock:
            prep = [
                np.asarray(s, d.dtype)
                for d, s in zip(self._packed_tables, tables, strict=True)
            ]
            for i, (d, s) in enumerate(zip(self._packed_tables, prep, strict=True)):
                if s.shape != d.shape:
                    raise ValueError(f"table {i} shape {s.shape} != {d.shape}")
            for d, s in zip(self._packed_tables, prep, strict=True):
                np.copyto(d, s)
            self._table_version += 1

    def combine_packed_tables(
        self, coeffs: Sequence[float | complex],
        term_tables: Sequence[Sequence[np.ndarray]], *,
        remainder_tables: Sequence[np.ndarray] | None = None,
        remainder_matrices: Sequence[np.ndarray] | None = None,
        check_symmetry: bool = True,
    ) -> None:
        """Set this plan's packed tables in place to ``sum_m c_m * T_m (+ R)``."""
        if remainder_tables is not None and remainder_matrices is not None:
            raise ValueError("pass at most one remainder argument")
        n_t, n_tabs = len(coeffs), len(self._packed_tables)
        if n_t != len(term_tables):
            raise ValueError(f"len(coeffs)={n_t} != len(term_tables)")
        if n_t == 0 and remainder_tables is None and remainder_matrices is None:
            raise ValueError("combine_packed_tables needs >= 1 term or remainder")
        rem: Sequence[np.ndarray] | None = (
            self.pack_matrices(remainder_matrices, check_symmetry=check_symmetry)
            if remainder_matrices is not None else remainder_tables
        )
        if any(len(ts) != n_tabs for ts in term_tables) or (
            rem is not None and len(rem) != n_tabs
        ):
            raise ValueError(f"every table sequence must have length {n_tabs}")
        if self.parts == 1 and any(float(np.imag(c)) != 0.0 for c in coeffs):
            raise ValueError("complex coefficients require a complex-dtype plan")
        cs = [complex(c) if self.parts == 2 else float(np.real(c)) for c in coeffs]
        with self._lock:
            for i, dst in enumerate(self._packed_tables):
                if any(term_tables[m][i].shape != dst.shape for m in range(n_t)) or (
                    rem is not None and rem[i].shape != dst.shape
                ):
                    raise ValueError(f"table shape mismatch at {i}: {dst.shape}")
            axpy: Any = None
            if self.parts == 1:
                from scipy.linalg import blas as _sb

                fn = "daxpy" if self.real_dtype == np.dtype(np.float64) else "saxpy"
                axpy = getattr(_sb, fn)
            for i, dst in enumerate(self._packed_tables):
                if n_t == 0:
                    dst.fill(0)
                elif self.parts == 1:
                    np.multiply(term_tables[0][i], cs[0], out=dst)
                    df = dst.ravel()
                    for m in range(1, n_t):
                        if cs[m] != 0.0:
                            axpy(term_tables[m][i].ravel(), df, a=cs[m])
                else:
                    acc = np.zeros_like(dst)
                    for m in range(n_t):
                        tm, cm = term_tables[m][i], complex(cs[m])
                        if cm.real != 0.0:
                            acc += cm.real * tm
                        if cm.imag != 0.0:
                            acc[:, :, 0::2] -= cm.imag * tm[:, :, 1::2]
                            acc[:, :, 1::2] += cm.imag * tm[:, :, 0::2]
                    np.copyto(dst, acc)
                if rem is not None:
                    dst[...] += rem[i]
            self._table_version += 1

    def _check_shapes(self, src: Any, out: Any) -> int:
        """Validate 3-axis ``(box, rhs, mode)`` shapes and return ``n_rhs``."""
        n_rhs = int(src.shape[1])
        want = (self.n_sbox, n_rhs, self.n_src), (self.n_tbox, n_rhs, self.n_tgt)
        if tuple(src.shape) != want[0] or tuple(out.shape) != want[1]:
            raise ValueError(
                f"expected source modes {want[0]} and target modes {want[1]}, "
                f"got {tuple(src.shape)} and {tuple(out.shape)}"
            )
        return n_rhs

    def apply(self, src: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Apply folded List 1 in compiled C to ``(n_sbox, [n_rhs,] n_src)``."""
        from volumential.fmm._list1_fold_exec import NativeCRunner

        x = np.ascontiguousarray(src, dtype=self.dtype)
        if x.ndim not in (2, 3) or x.shape[0] != self.n_sbox:
            raise ValueError(
                f"expected source modes {(self.n_sbox, self.n_src)}, got {x.shape}"
            )
        res = (
            np.empty((self.n_tbox, *x.shape[1:-1], self.n_tgt), dtype=self.dtype)
            if out is None else out
        )
        if res.dtype != self.dtype or not res.flags.c_contiguous:
            raise ValueError(f"out must be C-contiguous with dtype {self.dtype}")
        n_rhs = 1 if x.ndim == 2 else x.shape[1]
        x3 = x.reshape(self.n_sbox, n_rhs, x.shape[-1])
        r3 = res.reshape(res.shape[0], n_rhs, res.shape[-1])
        self._check_shapes(x3, r3)
        with self._lock:
            if "c" not in self._runners:
                self._runners["c"] = NativeCRunner(self)
            self._runners["c"].run(
                x3.view(self.real_dtype), r3.view(self.real_dtype)
            )
        return res

    def apply_opencl(
        self, queue: Any, src: Any, out: Any, *, transform: str = "auto",
        allocator: Any = None, wait_for: Any = None,
    ) -> Any:
        """Run on an OpenCL *queue* and return the final event."""
        try:
            import pyopencl as _cl  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] for OpenCL support "
                "(optional dependency 'pyopencl' is not installed)."
            ) from exc

        from volumential._runtime.device import resolve_transform_kind
        from volumential.fmm._list1_fold_exec import OpenCLRunner

        self._check_shapes(src, out)
        kind, wg = resolve_transform_kind(queue, transform)
        key = ("cl", queue.context.int_ptr, kind)
        with self._lock:
            if key not in self._runners:
                self._runners[key] = OpenCLRunner(self, queue, kind, wg)
            return self._runners[key].run(
                queue, src, out, allocator=allocator, wait_for=wait_for
            )


if TYPE_CHECKING:
    from volumential.fmm._list1_graded_fold import (
        GradedDenseFold,
        modal_fold_list1_block_3d,
        modal_fold_list1_blocks_3d,
        modal_fold_parities_3d,
        symmetrize_list1_block_3d,
    )


_GRADED_EXPORTS = (
    "GradedDenseFold",
    "modal_fold_list1_block_3d",
    "modal_fold_list1_blocks_3d",
    "modal_fold_parities_3d",
    "symmetrize_list1_block_3d",
)


def __getattr__(name: str) -> Any:
    """Lazily expose graded-tree dense fold helpers without circular imports."""
    if name in _GRADED_EXPORTS:
        from volumential.fmm import _list1_graded_fold

        return getattr(_list1_graded_fold, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FoldPattern", "FoldReport", "GradedDenseFold", "List1Fold", "List1FoldPlan",
    "List1FoldUnsupportedError", "auto_folds_orbit_tables",
    "auto_folds_uniform_grid", "fold_plan_bytes", "folds_uniform_grid",
    "modal_fold_list1_block_3d", "modal_fold_list1_blocks_3d",
    "modal_fold_parities_3d", "parity_sign", "symmetrize_list1_block_3d",
    "validate_list1_fold",
]
