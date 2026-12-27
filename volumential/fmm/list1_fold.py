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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._array_memory import retained_bytes
from volumential.fmm.near_field_selection import NearFieldUnsupportedError


#: Values of the user option ``list1_fold``.
List1Fold = bool | Literal["auto"]

#: Smallest uniform grid that ``list1_fold="auto"`` folds (measured break-even).
_AUTO_MIN_BOXES: int = 8
_AUTO_MIN_NODES: int = 4096

#: Bytes of row data one thread works on at a time. In measurements, smaller
#: chunks lost more to the extra calls than they gained from the cache.
CHUNK_BYTES: int = 2 * 1024 * 1024

#: Up to this many bytes per right-hand side, the modes are copied to arrays of
#: the runner. The copy is cheaper than the argument checks of an unbound call.
COPY_BYTES: int = 2 * 1024 * 1024

#: Rows of the largest register tile, see :func:`fold_plan_bytes`.
_MAX_TILE_ROWS: int = 12

#: Relative size below which a parity block counts as zero by symmetry.
_ZERO_BLOCK_TOL: dict[str, float] = {"d": 1.0e-13, "f": 1.0e-6}


class List1FoldUnsupportedError(NearFieldUnsupportedError):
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
    products that the fold saves, so ``"auto"`` needs order 3, 8 boxes and 4096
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


def fold_plan_bytes(
    src_counts: Sequence[int],
    tgt_counts: Sequence[int],
    masks: Sequence[int],
    *,
    n_boxes: int,
    n_threads: int = 1,
) -> int:
    """Return an upper bound for the fp64 bytes of a uniform-grid plan in C.

    This counts what :attr:`List1FoldPlan.nbytes` counts after an apply, before
    anything is built. It assumes the gather form and that every box has a
    neighbour in every group, which holds on grids of 8 boxes and more.

    :arg src_counts: number of source modes in each of the 8 parity classes.
    :arg tgt_counts: the same for the target modes.
    :arg masks: for each group of mirrored neighbours the mirrored axes, as
        bits; 0 for the box itself.
    """
    width = 8
    n_src, n_tgt = int(sum(src_counts)), int(sum(tgt_counts))
    n_panel = sum(-(-int(n) // width) for n in tgt_counts)
    layouts: dict[int, int] = {}
    numbers = indices = n_x = n_y = 0
    for mask in masks:
        blocks = [
            sum(int(n) for s, n in enumerate(src_counts) if s & ~mask & 7 == rest)
            for rest in range(8)
            if not rest & mask
        ]
        blocks = [n for n in blocks if n]
        n_j = max(blocks)
        n_modes = layouts[mask] = len(blocks) * n_j
        n_slot = 1 << int(mask).bit_count()
        # Matrix panels and signs; weights and box numbers of the rows.
        numbers += n_panel * n_j * width + n_slot * n_modes
        numbers += n_boxes * (n_slot + 1)
        indices += n_panel + n_boxes * (n_slot + 3)
        # Work arrays of one batch: at most the chunk of every thread, and at
        # most all rows.
        x_row = n_slot * n_modes if n_slot > 1 else 0
        y_row = n_panel * width
        chunk = max(CHUNK_BYTES // (8 * (x_row + y_row)), _MAX_TILE_ROWS)
        tiles = -(-n_boxes // _MAX_TILE_ROWS) * _MAX_TILE_ROWS
        rows = min(tiles, max(1, n_threads) * chunk)
        # The bound calls keep padded copies of the row arrays, row numbers, and
        # one sign for each batch.
        numbers += tiles * n_slot + -(-tiles // rows)
        indices += tiles * (n_slot + 1) + n_boxes
        n_x, n_y = max(n_x, rows * x_row), max(n_y, rows * y_row)
    numbers += n_x + n_y + n_boxes * n_panel * width
    for n_modes in layouts.values():
        numbers += n_boxes * n_modes
        # The order of the modes, padded and as a list of blocks.
        indices += n_modes
        numbers += n_src + 8
    # Parity classes of the modes and panels, and the modes of each panel.
    numbers += n_src + n_tgt + n_panel * (width + 1)
    indices += n_tgt
    if 8 * n_boxes * max(n_src, n_tgt) <= COPY_BYTES:
        numbers += n_boxes * (n_src + n_tgt)
    # Each aligned array can take 64 bytes more than its numbers.
    n_aligned = len(masks) + len(layouts) + 5
    return 8 * (numbers + 8 * n_aligned) + 4 * indices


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
class _Panels:
    """Target modes in panels of *width* modes that have one parity class."""

    parity: np.ndarray
    panel_class: np.ndarray
    modes: np.ndarray  # (n_panel, width), -1 where padded
    position: np.ndarray  # mode -> flat padded position

    @classmethod
    def build(cls, parity: np.ndarray, width: int) -> _Panels:
        par = np.asarray(parity, dtype=np.int64) & 7
        cls_list: list[int] = []
        rows: list[np.ndarray] = []
        for k in range(8):
            idx = np.flatnonzero(par == k)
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
        return cls(par, np.asarray(cls_list, dtype=np.int64), modes, position)


@dataclass(frozen=True)
class SourceLayout:
    """An order of the source modes: blocks of modes that share some parity bits.

    :arg idx: ``(n_block, n_j)`` mode numbers; short blocks repeat mode 0.
    :arg blocks: the modes of each block without the padding.
    :arg block_of: parity bits of a block to its number, -1 if there is none.
    """

    idx: np.ndarray
    blocks: tuple[np.ndarray, ...]
    block_of: np.ndarray


@dataclass(frozen=True)
class FoldStep:
    """The rows of one matrix: one row is one product that boxes share.

    The three stages and all arrays are those of the kernels in
    ``_list1_fold_kernels.py``. With ``n_in == 1`` there is nothing to add
    before the product, and row ``r`` reads the source box ``in_box[r, 0]``.
    Nothing here depends on the backend, on threads or on tiles.
    """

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


def _active_differences(
    matrix: np.ndarray, src_par: np.ndarray, tgt_par: np.ndarray, tol: float
) -> np.ndarray:
    """Return for which ``d = k ^ s`` some block ``T[k, s]`` is not zero."""
    mag = np.abs(matrix)
    largest = float(mag.max()) if mag.size else 0.0
    active = np.zeros(8, dtype=bool)
    if largest == 0.0:
        return active
    for s in np.unique(src_par):
        col_max = mag[src_par == s].max(axis=0)
        for k in np.unique(tgt_par):
            if float(col_max[tgt_par == k].max()) > tol * largest:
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


def _slot_bits(codes: np.ndarray, bits: tuple[int, ...]) -> np.ndarray:
    """Pack the given bits of *codes* next to each other."""
    codes = np.asarray(codes, dtype=np.int64)
    out = np.zeros(codes.shape, dtype=np.int64)
    for j, b in enumerate(bits):
        out |= ((codes >> b) & 1) << j
    return out


def aligned_empty(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Return an uninitialized array that starts on a cache line."""
    dt = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    raw = np.empty(size + 64, dtype=np.uint8)
    start = -raw.ctypes.data % 64
    return raw[start : start + size].view(dt).reshape(shape)


class List1FoldPlan:
    """Folded apply of a fixed set of box pairs, for every backend.

    The plan says which boxes share which products. It holds plain arrays and
    needs neither a compiler nor a device. :meth:`apply` runs it with compiled C,
    :meth:`apply_opencl` on an OpenCL queue. Both use the kernels of
    ``_list1_fold_kernels.py``.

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
        self.dtype = np.dtype(dtype)
        if self.dtype.char not in "fdFD":
            raise ValueError(
                f"unsupported dtype for the folded List 1: {self.dtype}"
            )
        self.n_sbox, self.n_tbox = int(n_sbox), int(n_tbox)
        self.n_src, self.n_tgt = int(np.size(src_parity)), int(np.size(tgt_parity))
        # Complex modes are stored as pairs of real modes of the same parity.
        self.parts = 2 if self.dtype.kind == "c" else 1
        self.real_dtype = np.dtype(self.dtype.char.lower())
        #: Target modes in one panel of 64 bytes, one or two vectors on current CPUs.
        self.width = 64 // self.real_dtype.itemsize
        self._src_par = np.repeat(
            np.asarray(src_parity, dtype=np.int64) & 7, self.parts
        )
        self._tgt = _Panels.build(np.repeat(tgt_parity, self.parts), self.width)
        self.n_panel = int(self._tgt.panel_class.size)
        #: Position of every target mode among the padded panels.
        self.tgt_position = self._tgt.position
        self.layouts: list[SourceLayout] = []
        self._layout_of: dict[int, int] = {}
        self.steps: list[FoldStep] = []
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
        tables = {id(s.t_pan): s.t_pan.nbytes for s in self.steps}
        index = {
            id(arr): arr.nbytes
            for s in self.steps
            for arr in vars(s).values()
            if isinstance(arr, np.ndarray) and id(arr) not in tables
        }
        self.report = FoldReport(
            n_pairs=n_pairs,
            n_products=sum(s.n_rows for s in self.steps),
            multiplications=sum(s.multiplications for s in self.steps),
            pair_multiplications=n_pairs * self.n_src * self.n_tgt * self.parts**2,
            table_bytes=int(sum(tables.values())),
            index_bytes=int(
                sum(index.values()) + sum(a.idx.nbytes for a in self.layouts)
            ),
        )
        self._runners: dict[Any, Any] = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the compiled calls; they are bound again on the next apply."""
        return {**self.__dict__, "_runners": {}, "_lock": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        """Host bytes of all arrays held: matrices, index arrays, work arrays."""
        return retained_bytes(self)

    @property
    def device_bytes(self) -> int:
        """Bytes of the copies in OpenCL buffers."""
        return sum(r.device_bytes for r in self._runners.values())

    # {{{ building

    def _real_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Return *mat*, or the real matrix of its action on ``(re, im)`` pairs."""
        if self.parts == 1:
            return mat
        out = np.empty((2 * self.n_src, 2 * self.n_tgt), dtype=self.real_dtype)
        out[0::2, 0::2] = out[1::2, 1::2] = np.real(mat)
        out[0::2, 1::2] = np.imag(mat)
        out[1::2, 0::2] = -np.imag(mat)
        return out

    def _layout(self, bits: tuple[int, ...]) -> int:
        """Return the source layout with one block per value of the other bits."""
        mask = sum(1 << b for b in bits)
        if mask not in self._layout_of:
            rest = self._src_par & ~mask
            values = np.unique(rest)
            blocks = [np.flatnonzero(rest == v) for v in values]
            blocks = [b[np.argsort(self._src_par[b], kind="stable")] for b in blocks]
            idx = np.zeros(
                (len(blocks), max(b.size for b in blocks)), dtype=np.int32
            )
            for row, b in zip(idx, blocks, strict=True):
                row[: b.size] = b
            block_of = np.full(8, -1, dtype=np.int64)
            block_of[values] = np.arange(values.size)
            self._layout_of[mask] = len(self.layouts)
            self.layouts.append(SourceLayout(idx, tuple(blocks), block_of))
        return self._layout_of[mask]

    def _add_pattern(self, pat: FoldPattern) -> None:
        tol = _ZERO_BLOCK_TOL[self.real_dtype.char]
        matrix = self._real_matrix(pat.matrix)
        active = _active_differences(matrix, self._src_par, self._tgt.parity, tol)
        if not active.any():
            return
        d0, bits, d_values = _slot_layout(active)
        code = np.asarray(pat.code, dtype=np.int64) & 7
        slot = _slot_bits(code, bits)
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
        shared: dict[str, Any] = {}
        for wave in range(int(t_wave.max()) + 1):
            sel = t_wave == wave
            self._add_gather(
                matrix,
                d0,
                bits,
                tbox[sel],
                sbox[sel],
                slot[sel],
                weight[sel],
                shared,
            )

    def _pack(
        self, matrix: np.ndarray, layout: SourceLayout, block: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Return the padded matrix panels and the multiplications of one row.

        *block* gives for every panel (repeated for every output slot) the source
        block that it multiplies, -1 if there is none.
        """
        n_j = layout.idx.shape[1]
        out = aligned_empty((block.size, n_j, self.width), self.real_dtype)
        out[...] = 0
        mults = 0
        for p, b in enumerate(block.tolist()):
            if b < 0:
                continue
            modes = layout.blocks[b]
            cols = self._tgt.modes[p % self.n_panel]
            keep = cols >= 0
            out[p][np.ix_(np.arange(modes.size), keep)] = matrix[
                np.ix_(modes, cols[keep])
            ]
            mults += modes.size * int(keep.sum())
        return out, mults

    def _add_gather(
        self,
        matrix: np.ndarray,
        d0: int,
        bits: tuple[int, ...],
        tbox: np.ndarray,
        sbox: np.ndarray,
        slot: np.ndarray,
        weight: np.ndarray,
        shared: dict[str, Any],
    ) -> None:
        n_slot = 1 << len(bits)
        real = self.real_dtype
        if not shared:
            lay_id = self._layout(bits)
            lay = self.layouts[lay_id]
            mask = sum(1 << b for b in bits)
            cls = self._tgt.panel_class
            block = lay.block_of[(cls & ~mask) ^ d0]
            t_pan, mults = self._pack(matrix, lay, block)
            sgn = parity_sign(
                np.arange(n_slot)[:, None, None],
                _slot_bits(self._src_par[lay.idx], bits)[None],
            )
            shared.update(
                layout=lay_id,
                t_pan=t_pan,
                mults=mults,
                in_sgn=np.ascontiguousarray(sgn, dtype=real),
                x_blk=(
                    _slot_bits(cls, bits) * len(lay.blocks) + np.maximum(block, 0)
                ).astype(np.int32),
            )
        targets, row = np.unique(tbox, return_inverse=True)
        n_rows = int(targets.size)
        in_wt = np.zeros((n_rows, n_slot), dtype=real)
        out_wt = np.ones(n_rows, dtype=real)
        # An empty slot reads a box that the row reads anyway, with weight 0.
        first = np.zeros(n_rows, dtype=np.int32)
        first[row] = sbox
        in_box = np.repeat(first[:, None], n_slot, axis=1)
        if n_slot == 1:
            out_wt[row] = weight
        else:
            in_box[row, slot] = sbox
            in_wt[row, slot] = weight
        self.steps.append(
            FoldStep(
                layout=shared["layout"],
                n_in=n_slot,
                n_out=1,
                n_rows=n_rows,
                multiplications=n_rows * shared["mults"],
                in_box=in_box,
                in_wt=in_wt,
                in_sgn=shared["in_sgn"],
                x_blk=shared["x_blk"],
                t_pan=shared["t_pan"],
                out_row=np.arange(n_rows, dtype=np.int32),
                out_slot=np.zeros(n_rows, dtype=np.int32),
                out_wt=out_wt,
                out_box=targets.astype(np.int32),
            )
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
        lay_id = self._layout(())
        lay = self.layouts[lay_id]
        block = lay.block_of[
            (self._tgt.panel_class[None, :] ^ d_values[:, None]).ravel()
        ]
        t_pan, mults = self._pack(matrix, lay, block)
        n_wave = int(wave.max()) + 1
        rows_key, row = np.unique(sbox * n_wave + wave, return_inverse=True)
        n_rows = int(rows_key.size)
        order = np.lexsort((slot, row))
        none = np.zeros((0, 1), dtype=self.real_dtype)
        self.steps.append(
            FoldStep(
                layout=lay_id,
                n_in=1,
                n_out=int(d_values.size),
                n_rows=n_rows,
                multiplications=n_rows * mults,
                in_box=(rows_key // n_wave).astype(np.int32)[:, None],
                in_wt=none,
                in_sgn=none,
                x_blk=np.maximum(block, 0).astype(np.int32),
                t_pan=t_pan,
                out_row=row[order].astype(np.int32),
                out_slot=slot[order].astype(np.int32),
                out_wt=weight[order].astype(self.real_dtype),
                out_box=tbox[order].astype(np.int32),
            )
        )

    # }}}

    def _check_shapes(self, src: Any, out: Any) -> int:
        """Return the number of right-hand sides of three-axis *src* and *out*."""
        n_rhs = int(src.shape[1])
        want = (self.n_sbox, n_rhs, self.n_src), (self.n_tbox, n_rhs, self.n_tgt)
        if tuple(src.shape) != want[0] or tuple(out.shape) != want[1]:
            raise ValueError(
                f"expected source modes of shape {want[0]} and target modes of "
                f"shape {want[1]}, got {tuple(src.shape)} and {tuple(out.shape)}"
            )
        return n_rhs

    def apply(self, src: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Return ``(n_tbox, n_tgt)`` target modes for ``(n_sbox, n_src)`` *src*.

        With several right-hand sides the shapes are ``(n_sbox, n_rhs, n_src)``
        and ``(n_tbox, n_rhs, n_tgt)``. Needs a C99 compiler.
        """
        from volumential.fmm._list1_fold_exec import NativeCRunner

        x = np.ascontiguousarray(src, dtype=self.dtype)
        if x.ndim not in (2, 3) or x.shape[0] != self.n_sbox:
            raise ValueError(
                f"expected source modes of shape {(self.n_sbox, self.n_src)}, "
                f"got {x.shape}"
            )
        shape = (self.n_tbox, *x.shape[1:-1], self.n_tgt)
        res = np.empty(shape, dtype=self.dtype) if out is None else out
        if res.dtype != self.dtype or not res.flags.c_contiguous:
            raise ValueError(f"out must be C-contiguous with dtype {self.dtype}")
        # Written out, because -1 is ambiguous when there are no boxes.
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
        self,
        queue: Any,
        src: Any,
        out: Any,
        *,
        transform: str = "auto",
        allocator: Any = None,
        wait_for: Any = None,
    ) -> Any:
        """Run on *queue* and return the last event.

        :arg src: device array ``(n_sbox, n_rhs, n_src)``.
        :arg out: device array ``(n_tbox, n_rhs, n_tgt)``, overwritten.
        """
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


__all__ = [
    "FoldPattern",
    "FoldReport",
    "List1Fold",
    "List1FoldPlan",
    "List1FoldUnsupportedError",
    "auto_folds_orbit_tables",
    "auto_folds_uniform_grid",
    "fold_plan_bytes",
    "folds_uniform_grid",
    "parity_sign",
    "validate_list1_fold",
]
