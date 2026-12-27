# SPDX-License-Identifier: MIT
"""Folded List 1 products: mirrored neighbours share one matrix product.

Two source boxes that are mirror images of each other with respect to a target
box have interaction matrices that differ only by signs. In a modal basis whose
functions are even or odd in every axis, with parity classes
``k in {0, 1}**d``, the matrix of the box at the mirrored offset is
``D(e) T D(e)``, where ``D(e)`` multiplies class ``k`` by
``(-1)**popcount(e & k)`` and the bits of ``e`` name the mirrored axes. This
module uses the identity in two ways.

**Gather.** Sources ``f_e`` of one target are added first,

.. math::

    G_d = \\sum_e (-1)^{|e \\wedge d|} f_e, \\qquad
    u|_k = \\sum_s T[k, s]\\, G_{k \\oplus s}|_s ,

so that up to :math:`2^z` mirrored boxes cost one product, split into the
parity classes. Here :math:`z` is the number of axes in which the offset is not
zero.

**Scatter.** One source serves all targets that see it at mirrored offsets,

.. math::

    W_d|_k = T[k, k \\oplus d]\\, f|_{k \\oplus d}, \\qquad
    u_e|_k = \\sum_d (-1)^{|e \\wedge d|}\\, W_d|_k .

On a 2:1 balanced tree a fine target never has two mirrored coarse neighbours,
so for coarse sources only the scatter form shares work. The plan takes, for
each matrix, the form that needs fewer products.

Both identities are exact. They hold for every matrix, and a missing neighbour
is a zero term, so domain boundaries and mirror images of another size need no
special treatment. Blocks ``T[k, s]`` that vanish by symmetry are left out.

Sharing one matrix product between mirrored boxes is an established technique,
see for example Hackbusch, `doi:10.1007/s00211-008-0171-9
<https://doi.org/10.1007/s00211-008-0171-9>`__, and Kohnke et al.,
`doi:10.1177/1094342020964857 <https://doi.org/10.1177/1094342020964857>`__.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from loopty import Rows

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    NativeCUnavailableError,
    native_c_available,
    zero_array_native_c,
)


#: Values of the user option ``list1_fold``.
List1Fold = bool | Literal["auto"]

#: Bytes of packed data one thread works on at a time (about one L2 cache).
_CHUNK_BYTES: int = 768 * 1024

#: Chunks a pattern is cut into where it has enough rows.
_MIN_CHUNKS: int = 16

#: Smallest uniform grid that ``list1_fold="auto"`` folds (measured break-even).
_AUTO_MIN_BOXES: int = 64
_AUTO_MIN_NODES: int = 4096

#: Relative size below which a parity block counts as zero by symmetry.
_ZERO_BLOCK_TOL: dict[str, float] = {"d": 1.0e-13, "f": 1.0e-6}


class List1FoldUnsupportedError(ValueError):
    """``list1_fold=True`` was asked for where the fold is not available."""


def validate_list1_fold(value: Any, *, name: str = "list1_fold") -> List1Fold:
    """Return *value* if it is a bool or ``"auto"``, else raise."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value == "auto":
        return "auto"
    raise ValueError(f"{name} must be True, False or 'auto', got {value!r}")


def auto_folds_orbit_tables(*, dim: int, quad_order: int, dtype: Any) -> bool:
    """Return whether ``list1_fold="auto"`` folds the orbit-resident engine."""
    del quad_order, dtype
    return dim == 3


def auto_folds_uniform_grid(*, quad_order: int, n_boxes: int) -> bool:
    """Return whether ``list1_fold="auto"`` folds the uniform-grid apply.

    On very small grids the fixed cost of the compiled calls is larger than the
    products that the fold saves, so ``"auto"`` needs order 3, 64 boxes and 4096
    nodes.
    """
    return (
        quad_order >= 3
        and n_boxes >= _AUTO_MIN_BOXES
        and n_boxes * quad_order**3 >= _AUTO_MIN_NODES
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


def _popcount(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int64)
    return (a & 1) + ((a >> 1) & 1) + ((a >> 2) & 1)


def parity_sign(code: Any, parity: Any) -> np.ndarray:
    """Return ``(-1)**popcount(code & parity)`` as ``float64``."""
    return 1.0 - 2.0 * (
        _popcount(
            np.asarray(code, dtype=np.int64) & np.asarray(parity, dtype=np.int64)
        )
        & 1
    )


def _host_tile_rows() -> int:
    """Rows of the register tile: 12 with 32 vector registers, else 6."""
    from loopty.backends.c_isa_simd import detect_host_c_isa

    return 12 if "avx512" in repr(detect_host_c_isa()).lower() else 6


@dataclass(frozen=True)
class FoldPattern:
    """One interaction matrix and all box pairs that use it up to reflections.

    The pair ``i`` adds ``scale[i] * D(code[i]) T D(code[i])`` applied to the
    source ``sbox[i]`` to the target ``tbox[i]``.

    :arg matrix: ``(n_src, n_tgt)`` array, source modes along the first axis.
    :arg scale: real factors.
    """

    matrix: np.ndarray
    tbox: np.ndarray
    sbox: np.ndarray
    code: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class FoldReport:
    """Counts and storage of a :class:`List1FoldPlan`."""

    n_pairs: int
    n_products: int
    multiplications: int
    pair_multiplications: int
    table_bytes: int
    index_bytes: int


@dataclass(frozen=True)
class _Classes:
    """Modes of one side grouped by parity class, and their padded panels."""

    parity: np.ndarray
    members: tuple[np.ndarray, ...]
    panel_class: np.ndarray
    panel_modes: np.ndarray  # (n_panel, width), -1 where padded
    position: np.ndarray  # mode -> flat padded position

    @classmethod
    def build(cls, parity: np.ndarray, width: int) -> _Classes:
        par = np.asarray(parity, dtype=np.int64) & 7
        members = tuple(np.flatnonzero(par == k) for k in range(8))
        cls_list: list[int] = []
        rows: list[np.ndarray] = []
        for k, idx in enumerate(members):
            for start in range(0, idx.size, width):
                row = np.full(width, -1, dtype=np.int64)
                part = idx[start : start + width]
                row[: part.size] = part
                rows.append(row)
                cls_list.append(k)
        modes = np.stack(rows) if rows else np.zeros((0, width), dtype=np.int64)
        position = np.empty(par.size, dtype=np.int32)
        flat = modes.ravel()
        used = np.flatnonzero(flat >= 0)
        position[flat[used]] = used
        return cls(
            par, members, np.asarray(cls_list, dtype=np.int32), modes, position
        )


def _active_differences(
    matrix: np.ndarray, src: _Classes, tgt: _Classes, tol: float
) -> np.ndarray:
    """Return for which ``d = k ^ s`` some block ``T[k, s]`` is not zero."""
    mag = np.abs(matrix)
    largest = float(mag.max()) if mag.size else 0.0
    active = np.zeros(8, dtype=bool)
    if largest == 0.0:
        return active
    for s, rows in enumerate(src.members):
        if rows.size == 0:
            continue
        col_max = mag[rows].max(axis=0)
        for k, cols in enumerate(tgt.members):
            if cols.size and float(col_max[cols].max()) > tol * largest:
                active[k ^ s] = True
    return active


def _slot_layout(active: np.ndarray) -> tuple[int, tuple[int, ...], np.ndarray]:
    """Return ``(d0, bits, d_values)``: the smallest coset that holds *active*."""
    ds = np.flatnonzero(active)
    d0 = int(ds[0])
    mask = 0
    for d in ds.tolist():
        mask |= d ^ d0
    bits = tuple(b for b in range(3) if mask >> b & 1)
    d0 &= ~mask
    d_values = np.array(
        [
            d0 | sum(((i >> j) & 1) << b for j, b in enumerate(bits))
            for i in range(1 << len(bits))
        ],
        dtype=np.int64,
    )
    return d0, bits, d_values


def _occurrence(keys: np.ndarray) -> np.ndarray:
    """Return for every entry how many equal entries come before it."""
    order = np.argsort(keys, kind="stable")
    k_s = keys[order]
    idx = np.arange(k_s.size)
    first = np.r_[True, k_s[1:] != k_s[:-1]] if k_s.size else np.zeros(0, bool)
    occ = np.empty(k_s.size, dtype=np.int64)
    occ[order] = idx - np.maximum.accumulate(np.where(first, idx, 0))
    return occ


class _Step:
    """One compiled call: a kernel, its fixed arguments, and its counts."""

    def __init__(
        self,
        kern: NativeCKernel,
        fixed: dict[str, Any],
        *,
        n_products: int,
        multiplications: int,
    ) -> None:
        self.kern = kern
        self.fixed = fixed
        self.n_products = n_products
        self.multiplications = multiplications

    def arrays(self) -> Iterable[tuple[str, np.ndarray]]:
        for name, val in self.fixed.items():
            if isinstance(val, Rows):
                yield name, val.values
                if name == "out_row":
                    yield "offsets", val.offsets
            elif isinstance(val, np.ndarray):
                yield name, val


class List1FoldPlan:
    """Compiled folded apply of a fixed set of box pairs.

    :arg patterns: the interaction matrices with their pairs.
    :arg src_parity: parity class (3 bits) of every source mode.
    :arg tgt_parity: parity class (3 bits) of every target mode.
    :arg n_sbox: number of source boxes.
    :arg n_tbox: number of target boxes.
    :arg dtype: working dtype, one of fp32, fp64, complex64, complex128.
    """

    def __init__(
        self,
        patterns: Sequence[FoldPattern],
        src_parity: np.ndarray,
        tgt_parity: np.ndarray,
        *,
        n_sbox: int,
        n_tbox: int,
        dtype: Any,
    ) -> None:
        if not native_c_available():
            raise NativeCUnavailableError(
                "the folded List 1 apply needs a working C99 compiler"
            )
        self.dtype = np.dtype(dtype)
        if self.dtype.char not in "fdFD":
            raise ValueError(
                f"unsupported dtype for the folded List 1: {self.dtype}"
            )
        self.n_sbox, self.n_tbox = int(n_sbox), int(n_tbox)
        self.n_src, self.n_tgt = int(np.size(src_parity)), int(np.size(tgt_parity))
        # Complex modes are stored as pairs of real modes of the same parity.
        self._parts = 2 if self.dtype.kind == "c" else 1
        self._real = np.dtype(self.dtype.char.lower())
        self._single = self._real.char == "f"
        self._width = 16 if self._single else 8
        self._tile_r = _host_tile_rows()
        # Sources are sorted by class once per apply, so that the products read
        # contiguous data.
        par_s = np.repeat(np.asarray(src_parity, dtype=np.int64) & 7, self._parts)
        self._src_order = np.argsort(par_s, kind="stable").astype(np.int32)
        self._src = _Classes.build(par_s[self._src_order], self._width)
        self._tgt = _Classes.build(np.repeat(tgt_parity, self._parts), self._width)
        self._m_src = int(self._src.parity.size)
        self._n_pan = int(self._tgt.panel_class.size)
        self._steps: list[_Step] = []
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
        # The arrays of a step never change, so each call is bound once. An
        # unbound call checks its arguments again, which costs more than the
        # products of a small tree.
        self._x_sorted = np.empty((self.n_sbox, self._m_src), dtype=self._real)
        self._u_sorted = np.empty(
            (self.n_tbox, self._n_pan, self._width), dtype=self._real
        )
        self._lock = threading.Lock()
        self._calls = [
            step.kern.bind(src=self._x_sorted, u=self._u_sorted, **step.fixed)
            for step in self._steps
        ]
        seen: set[int] = set()
        table_bytes = index_bytes = 0
        for step in self._steps:
            for name, arr in step.arrays():
                if id(arr) in seen:
                    continue
                seen.add(id(arr))
                if name == "t_pan":
                    table_bytes += int(arr.nbytes)
                else:
                    index_bytes += int(arr.nbytes)
        self.report = FoldReport(
            n_pairs=n_pairs,
            n_products=sum(s.n_products for s in self._steps),
            multiplications=sum(s.multiplications for s in self._steps),
            pair_multiplications=(
                n_pairs * self.n_src * self.n_tgt * self._parts**2
            ),
            table_bytes=table_bytes,
            index_bytes=index_bytes,
        )

    # {{{ plan

    def _real_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Return *mat*, or the real matrix of its action on ``(re, im)`` pairs."""
        if self._parts == 1:
            return mat
        out = np.empty((2 * self.n_src, 2 * self.n_tgt), dtype=self._real)
        out[0::2, 0::2] = out[1::2, 1::2] = np.real(mat)
        out[0::2, 1::2] = np.imag(mat)
        out[1::2, 0::2] = -np.imag(mat)
        return out

    def _add_pattern(self, pat: FoldPattern) -> None:
        tol = _ZERO_BLOCK_TOL["f" if self._single else "d"]
        matrix = self._real_matrix(pat.matrix)[self._src_order]
        active = _active_differences(matrix, self._src, self._tgt, tol)
        if not active.any():
            return
        d0, bits, d_values = _slot_layout(active)
        code = np.asarray(pat.code, dtype=np.int64) & 7
        slot = np.zeros(code.size, dtype=np.int64)
        for j, b in enumerate(bits):
            slot |= ((code >> b) & 1) << j
        weight = np.real(np.asarray(pat.scale)) * parity_sign(code, d0)
        tbox = np.asarray(pat.tbox, dtype=np.int64)
        sbox = np.asarray(pat.sbox, dtype=np.int64)
        n_slot = int(d_values.size)

        t_wave = _occurrence(tbox * n_slot + slot)
        s_wave = _occurrence(sbox * n_slot + slot)
        n_gather = np.unique(tbox * (int(t_wave.max()) + 1) + t_wave).size
        n_scatter = np.unique(sbox * (int(s_wave.max()) + 1) + s_wave).size
        # A target may appear only once in a scatter step (no write conflicts).
        if n_scatter < n_gather and np.unique(tbox).size == tbox.size:
            self._add_scatter(matrix, d_values, tbox, sbox, slot, s_wave, weight)
            return
        shared: dict[str, np.ndarray] = {}
        for wave in range(int(t_wave.max()) + 1):
            sel = t_wave == wave
            self._add_gather(
                matrix,
                d_values,
                tbox[sel],
                sbox[sel],
                slot[sel],
                weight[sel],
                shared,
            )

    def _tiles_per_chunk(self, row_bytes: int) -> int:
        """Register tiles whose packed data fill about one L2 cache, 1 to 8."""
        return min(max(1, _CHUNK_BYTES // max(1, row_bytes * self._tile_r)), 8)

    def _emit(
        self,
        kind: str,
        n_slot: int,
        tiles: int,
        n_rows: int,
        row_arrays: dict[str, np.ndarray],
        member_row: np.ndarray,
        member_arrays: dict[str, np.ndarray],
        fixed: dict[str, Any],
        mults: int,
    ) -> None:
        """Append the calls over the full chunks and over the last, shorter one.

        *row_arrays* have one entry per row, padded to whole register tiles.
        *member_row* is sorted and gives the row of every member.
        """
        from volumential.fmm._list1_fold_kernels import fold_kernel

        tr = self._tile_r
        n_tiles = -(-n_rows // tr)
        kern = fold_kernel(kind, self._real.str, self._sizes(n_slot, tiles))
        # Few rows are cut into smaller chunks, so that all threads get work.
        size = min(tiles, max(1, n_tiles // _MIN_CHUNKS))
        n_full = n_tiles // size
        for t0, n_chunks, n_t in (
            (0, n_full, size),
            (n_full * size, 1, n_tiles - n_full * size),
        ):
            if n_chunks == 0 or n_t == 0:
                continue
            cap = n_t * tr
            r0, r1 = t0 * tr, t0 * tr + n_chunks * cap
            edges = np.searchsorted(member_row, r0 + np.arange(n_chunks + 1) * cap)
            m0, m1 = int(edges[0]), int(edges[-1])
            offsets = (edges - m0).astype(np.int32)
            args = dict(fixed)
            for name, arr in row_arrays.items():
                args[name] = np.ascontiguousarray(
                    arr[r0:r1].reshape(n_chunks, n_t, tr, *arr.shape[1:])
                )
            local = ((member_row[m0:m1] - r0) % cap).astype(np.int32)
            args["out_row"] = Rows(local, offsets=offsets)
            for name, arr in member_arrays.items():
                args[name] = Rows(np.ascontiguousarray(arr[m0:m1]), offsets=offsets)
            rows = min(n_rows, r1) - r0
            self._steps.append(
                _Step(kern, args, n_products=rows, multiplications=rows * mults)
            )

    def _sizes(self, n_slot: int, tiles: int) -> tuple[tuple[str, int], ...]:
        return (
            ("n_src", self._m_src),
            ("n_slot", n_slot),
            ("n_pan", self._n_pan),
            ("tiles", tiles),
            ("tile_r", self._tile_r),
            ("width", self._width),
        )

    def _pack_panel(
        self, matrix: np.ndarray, modes: np.ndarray, panel: int, n_j: int
    ) -> np.ndarray:
        """Return ``T[modes, panel columns]``, padded to ``(n_j, width)``."""
        cols = self._tgt.panel_modes[panel]
        out = np.zeros((n_j, self._width), dtype=self._real)
        keep = cols >= 0
        out[np.ix_(np.arange(modes.size), keep)] = matrix[np.ix_(modes, cols[keep])]
        return out

    def _add_gather(
        self,
        matrix: np.ndarray,
        d_values: np.ndarray,
        tbox: np.ndarray,
        sbox: np.ndarray,
        slot: np.ndarray,
        weight: np.ndarray,
        shared: dict[str, np.ndarray],
    ) -> None:
        n_slot = int(d_values.size)
        if not shared:
            lists = [
                [
                    (i * self._m_src, self._src.members[k ^ int(d)])
                    for i, d in enumerate(d_values)
                ]
                for k in range(8)
            ]
            used = np.unique(self._tgt.panel_class)
            n_j = max(1, *(sum(m.size for _, m in lists[k]) for k in used.tolist()))
            x_idx = np.zeros((8, n_j), dtype=np.int32)
            modes_of: list[np.ndarray] = []
            for k in range(8):
                pos = np.concatenate([off + m for off, m in lists[k]])
                x_idx[k, : min(pos.size, n_j)] = pos[:n_j]
                modes_of.append(np.concatenate([m for _, m in lists[k]]))
            t_pan = np.zeros((self._n_pan, n_j, self._width), dtype=self._real)
            mults = 0
            for p in range(self._n_pan):
                k = int(self._tgt.panel_class[p])
                t_pan[p] = self._pack_panel(matrix, modes_of[k], p, n_j)
            mults = sum(
                modes_of[k].size * self._tgt.members[k].size for k in range(8)
            )
            shared.update(x_idx=x_idx, t_pan=t_pan, mults=np.int64(mults))

        targets, row = np.unique(tbox, return_inverse=True)
        n_rows = int(targets.size)
        tiles = self._tiles_per_chunk(n_slot * self._m_src * self._real.itemsize)
        n_pad = -(-n_rows // self._tile_r) * self._tile_r
        # An empty slot reads a box that the row reads anyway, with weight 0.
        first = np.zeros(n_pad, dtype=np.int32)
        first[row] = sbox
        slot_box = np.repeat(first[:, None], n_slot, axis=1)
        slot_wt = np.zeros((n_pad, n_slot), dtype=self._real)
        slot_box[row, slot] = sbox
        slot_wt[row, slot] = weight
        self._emit(
            "gather",
            n_slot,
            tiles,
            n_rows,
            {"slot_box": slot_box, "slot_wt": slot_wt},
            np.arange(n_rows),
            {"out_box": targets.astype(np.int32)},
            {
                "x_idx": shared["x_idx"],
                "pan_cls": self._tgt.panel_class,
                "t_pan": shared["t_pan"],
            },
            int(shared["mults"]),
        )

    def _add_scatter(
        self,
        matrix: np.ndarray,
        d_values: np.ndarray,
        tbox: np.ndarray,
        sbox: np.ndarray,
        slot: np.ndarray,
        wave: np.ndarray,
        weight: np.ndarray,
    ) -> None:
        n_slot = int(d_values.size)
        n_j = max(1, *(m.size for m in self._src.members))
        x_idx = np.zeros((8, n_j), dtype=np.int32)
        for s, m in enumerate(self._src.members):
            x_idx[s, : m.size] = m
        pan_cls = self._tgt.panel_class[None, :] ^ d_values[:, None].astype(np.int32)
        t_pan = np.zeros((n_slot, self._n_pan, n_j, self._width), dtype=self._real)
        mults = 0
        for i, d in enumerate(d_values.tolist()):
            for p in range(self._n_pan):
                modes = self._src.members[int(pan_cls[i, p])]
                t_pan[i, p] = self._pack_panel(matrix, modes, p, n_j)
            mults += sum(
                self._src.members[k ^ d].size * self._tgt.members[k].size
                for k in range(8)
            )

        n_wave = int(wave.max()) + 1
        rows_key, row = np.unique(sbox * n_wave + wave, return_inverse=True)
        n_rows = int(rows_key.size)
        tiles = self._tiles_per_chunk(
            n_slot * self._n_pan * self._width * self._real.itemsize
        )
        row_box = np.zeros(-(-n_rows // self._tile_r) * self._tile_r, dtype=np.int32)
        row_box[:n_rows] = rows_key // n_wave
        order = np.lexsort((slot, row))
        slots = np.arange(n_slot)
        self._emit(
            "scatter",
            n_slot,
            tiles,
            n_rows,
            {"row_box": row_box},
            row[order],
            {
                "out_slot": slot[order].astype(np.int32),
                "out_wt": weight[order].astype(self._real),
                "out_box": tbox[order].astype(np.int32),
            },
            {
                "x_idx": x_idx,
                "pan_cls": np.ascontiguousarray(pan_cls),
                "t_pan": t_pan,
                "slot_sgn": parity_sign(slots[:, None], slots[None, :]).astype(
                    self._real
                ),
            },
            mults,
        )

    # }}}

    def apply(self, src: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Return ``(n_tbox, n_tgt)`` target modes for ``(n_sbox, n_src)`` *src*."""
        from volumential.fmm.pde_conforming._native_c import (
            run_extract_modes_native_c,
        )

        x = np.ascontiguousarray(src, dtype=self.dtype)
        if x.shape != (self.n_sbox, self.n_src):
            raise ValueError(
                f"expected source modes of shape {(self.n_sbox, self.n_src)}, "
                f"got {x.shape}"
            )
        if out is None:
            out = np.empty((self.n_tbox, self.n_tgt), dtype=self.dtype)
        with self._lock:
            run_extract_modes_native_c(
                x.view(self._real), self._src_order, self._x_sorted
            )
            zero_array_native_c(self._u_sorted)
            for call in self._calls:
                call()
            run_extract_modes_native_c(
                self._u_sorted.reshape(self.n_tbox, self._n_pan * self._width),
                self._tgt.position,
                out.view(self._real),
            )
        return out


__all__ = [
    "FoldPattern",
    "FoldReport",
    "List1Fold",
    "List1FoldPlan",
    "List1FoldUnsupportedError",
    "auto_folds_orbit_tables",
    "auto_folds_uniform_grid",
    "folds_uniform_grid",
    "parity_sign",
    "validate_list1_fold",
]
