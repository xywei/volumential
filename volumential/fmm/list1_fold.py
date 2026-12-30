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
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from volumential._runtime.host import aligned_empty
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

#: Relative size below which a nonzero off-symmetry parity block is flagged as
#: likely rounding noise that silently degrades mirror-symmetry folding savings.
_SYMMETRY_NOISE_WARN_MAX: dict[str, float] = {"d": 1.0e-6, "f": 1.0e-3}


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
    numbers = indices = n_x = 0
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
        # Gather steps fuse accumulation directly into panel-major `u` (no `y`
        # scratch); `x` holds up to `n_threads` row chunks.
        x_row = n_slot * n_modes if n_slot > 1 else 0
        tiles = -(-n_boxes // _MAX_TILE_ROWS) * _MAX_TILE_ROWS
        if x_row > 0:
            chunk = max(CHUNK_BYTES // (8 * x_row), _MAX_TILE_ROWS)
            rows = min(tiles, max(1, n_threads) * chunk)
            n_x = max(n_x, rows * x_row)
            n_batches = -(-tiles // rows)
        else:
            n_batches = 1
        # Bound calls keep padded copies of the row arrays and batch scalars.
        numbers += tiles * n_slot + n_batches
        indices += tiles * (n_slot + 1) + n_boxes
    numbers += n_x + (n_boxes + _MAX_TILE_ROWS) * n_panel * width
    for n_modes in layouts.values():
        numbers += n_boxes * n_modes
        # The order of the modes, padded and as a list of blocks.
        indices += n_modes
        numbers += n_src + 8
    # Parity classes of the modes and panels, and the modes of each panel.
    numbers += n_src + n_tgt + n_panel * (width + 1)
    indices += 3 * n_tgt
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

    @property
    def savings_ratio(self) -> float:
        """Ratio of pairwise multiplications to folded multiplications."""
        if self.multiplications <= 0:
            return 1.0
        return float(self.pair_multiplications / self.multiplications)


@dataclass(frozen=True)
class _PatternPackSpec:
    """Layout metadata linking one input pattern to its packed ``t_pan`` buffer."""

    active: bool
    table_index: int  # index into List1FoldPlan._packed_tables, or -1 if inactive
    layout_id: int
    block: np.ndarray
    active_diffs: np.ndarray  # (8,) bool of parity differences covered by this step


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


def _diff_block_rel_max(
    matrix: np.ndarray, src_par: np.ndarray, tgt_par: np.ndarray
) -> np.ndarray:
    """Return for each ``d = k ^ s`` in ``0..7`` the max relative ``T[k, s]``."""
    mag = np.abs(matrix)
    largest = float(mag.max()) if mag.size else 0.0
    rel = np.zeros(8, dtype=np.float64)
    if largest == 0.0:
        return rel
    inv_largest = 1.0 / largest
    for s in np.unique(src_par):
        col_max = mag[src_par == s].max(axis=0)
        for k in np.unique(tgt_par):
            val = float(col_max[tgt_par == k].max()) * inv_largest
            d = int(k ^ s)
            rel[d] = max(rel[d], val)
    return rel


def _active_differences(
    matrix: np.ndarray, src_par: np.ndarray, tgt_par: np.ndarray, tol: float
) -> np.ndarray:
    """Return for which ``d = k ^ s`` some block ``T[k, s]`` is not zero."""
    return _diff_block_rel_max(matrix, src_par, tgt_par) > tol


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
        zero_block_tol: float | None = None,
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
        self._zero_block_tol = (
            _ZERO_BLOCK_TOL[self.real_dtype.char]
            if zero_block_tol is None
            else float(zero_block_tol)
        )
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
        self._packed_tables: list[np.ndarray] = []
        self._pattern_specs: list[_PatternPackSpec] = []
        self._table_version: int = 0
        self._sym_warn_events: list[tuple[float, int, int]] = []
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
                self._pattern_specs.append(
                    _PatternPackSpec(
                        active=False,
                        table_index=-1,
                        layout_id=-1,
                        block=np.zeros(0, dtype=np.int64),
                        active_diffs=np.zeros(8, dtype=bool),
                    )
                )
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
        if self._sym_warn_events:
            max_res = max(ev[0] for ev in self._sym_warn_events)
            n_bad = len(self._sym_warn_events)
            warnings.warn(
                f"List1FoldPlan: small off-symmetry entries (up to {max_res:.2e} "
                f"relative) kept extra parity blocks active on {n_bad} pattern(s), "
                f"reducing folding multiplication savings to "
                f"{self.report.savings_ratio:.2f}x. Symmetrize the input table over "
                "its mirror orbit or pass a larger zero_block_tol to recover full "
                "mirror-symmetry savings.",
                UserWarning,
                stacklevel=2,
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
        """Host bytes of the matrices, index arrays and work arrays held now."""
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
        tol = self._zero_block_tol
        matrix = self._real_matrix(pat.matrix)
        rel_diffs = _diff_block_rel_max(matrix, self._src_par, self._tgt.parity)
        active = rel_diffs > tol
        if not active.any():
            self._pattern_specs.append(
                _PatternPackSpec(
                    active=False,
                    table_index=-1,
                    layout_id=-1,
                    block=np.zeros(0, dtype=np.int64),
                    active_diffs=np.zeros(8, dtype=bool),
                )
            )
            return
        d0, bits, d_values = _slot_layout(active)
        # Detect small rounding noise in off-symmetry blocks that inflated d_values.
        warn_cap = _SYMMETRY_NOISE_WARN_MAX[self.real_dtype.char]
        dominant = rel_diffs > warn_cap
        if dominant.any():
            _, _, dom_vals = _slot_layout(dominant)
            if dom_vals.size < d_values.size:
                noisy_mask = active & ~dominant
                if noisy_mask.any():
                    self._sym_warn_events.append(
                        (
                            float(rel_diffs[noisy_mask].max()),
                            int(d_values.size),
                            int(dom_vals.size),
                        )
                    )
        active_cov = np.zeros(8, dtype=bool)
        active_cov[d_values] = True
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
            lay_id, block, t_pan = self._add_scatter(
                matrix, d_values, tbox, sbox, slot, s_wave, weight
            )
            t_idx = len(self._packed_tables)
            self._packed_tables.append(t_pan)
            self._pattern_specs.append(
                _PatternPackSpec(
                    active=True,
                    table_index=t_idx,
                    layout_id=lay_id,
                    block=block,
                    active_diffs=active_cov,
                )
            )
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
        t_idx = len(self._packed_tables)
        self._packed_tables.append(shared["t_pan"])
        self._pattern_specs.append(
            _PatternPackSpec(
                active=True,
                table_index=t_idx,
                layout_id=int(shared["layout"]),
                block=shared["block"],
                active_diffs=active_cov,
            )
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
                block=block,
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
    ) -> tuple[int, np.ndarray, np.ndarray]:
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
        return lay_id, block, t_pan

    # }}}

    # {{{ packed table reuse across parameters

    def packed_tables(self) -> tuple[np.ndarray, ...]:
        """Return copies of this plan's packed parity-block table arrays."""
        return tuple(arr.copy() for arr in self._packed_tables)

    def pack_matrices(
        self,
        matrices: Sequence[np.ndarray],
        *,
        check_symmetry: bool = True,
    ) -> tuple[np.ndarray, ...]:
        """Pack new interaction matrices into this plan's exact panel layout.

        :arg matrices: one ``(n_src, n_tgt)`` matrix per pattern originally
            passed to :class:`List1FoldPlan`, in the same order.
        :arg check_symmetry: when ``True``, raise :class:`ValueError` if any
            matrix has non-negligible entries outside the active parity blocks
            recorded when this plan was built.
        :returns: tuple of packed table arrays suitable for
            :meth:`set_packed_tables` or :meth:`combine_packed_tables`.
        """
        if len(matrices) != len(self._pattern_specs):
            raise ValueError(
                f"expected {len(self._pattern_specs)} matrices matching the "
                f"plan's patterns, got {len(matrices)}"
            )
        tol = max(
            self._zero_block_tol,
            1.0e-12 if self.real_dtype.char == "d" else 1.0e-5,
        )
        out: list[np.ndarray] = []
        for idx, (mat, spec) in enumerate(
            zip(matrices, self._pattern_specs, strict=True)
        ):
            arr = np.asarray(mat)
            if arr.shape != (self.n_src, self.n_tgt):
                raise ValueError(
                    f"matrix {idx} has shape {arr.shape}, expected "
                    f"{(self.n_src, self.n_tgt)}"
                )
            if not spec.active:
                if (
                    check_symmetry
                    and arr.size
                    and float(np.max(np.abs(arr))) > 0.0
                ):
                    raise ValueError(
                        f"matrix {idx} is nonzero for a pattern that was zero "
                        "when this plan was built"
                    )
                continue
            rmat = self._real_matrix(arr)
            if check_symmetry:
                rel = _diff_block_rel_max(rmat, self._src_par, self._tgt.parity)
                outside = ~spec.active_diffs
                if outside.any() and float(rel[outside].max()) > tol:
                    raise ValueError(
                        f"matrix {idx} has entries of relative size "
                        f"{float(rel[outside].max()):.2e} outside this plan's "
                        "active mirror-symmetry parity blocks"
                    )
            packed, _ = self._pack(rmat, self.layouts[spec.layout_id], spec.block)
            out.append(packed)
        return tuple(out)

    def set_packed_tables(self, tables: Sequence[np.ndarray]) -> None:
        """Replace this plan's packed parity-block tables in place.

        Updates the buffers referenced by bound host runners directly without
        rebuilding box-pair indices or rebinding compiled kernels. Cached
        OpenCL runners synchronize their device buffers on the next launch.
        """
        if len(tables) != len(self._packed_tables):
            raise ValueError(
                f"expected {len(self._packed_tables)} packed tables, "
                f"got {len(tables)}"
            )
        with self._lock:
            prepared: list[np.ndarray] = []
            for idx, (dst, src) in enumerate(
                zip(self._packed_tables, tables, strict=True)
            ):
                src_arr = np.asarray(src, dtype=dst.dtype)
                if src_arr.shape != dst.shape:
                    raise ValueError(
                        f"packed table {idx} has shape {src_arr.shape}, "
                        f"expected {dst.shape}"
                    )
                prepared.append(src_arr)
            for dst, src_arr in zip(
                self._packed_tables, prepared, strict=True
            ):
                np.copyto(dst, src_arr)
            self._table_version += 1

    def combine_packed_tables(
        self,
        coeffs: Sequence[float | complex],
        term_tables: Sequence[Sequence[np.ndarray]],
        *,
        remainder_tables: Sequence[np.ndarray] | None = None,
        remainder_matrices: Sequence[np.ndarray] | None = None,
        check_symmetry: bool = True,
    ) -> None:
        """Set this plan's packed tables in place to ``sum_m c_m * T_m (+ R)``.

        Enables sub-millisecond parameter updates when a kernel table admits a
        parameter-linear expansion plus an optional smooth remainder.

        :arg coeffs: scalar combination coefficients ``c_m`` (real when the
            plan's working dtype is real).
        :arg term_tables: sequence of packed-table tuples, one per basis term
            (each from :meth:`packed_tables` or :meth:`pack_matrices`).
        :arg remainder_tables: optional pre-packed remainder tuple to add.
        :arg remainder_matrices: optional dense modal remainder matrices to
            pack via :meth:`pack_matrices` and add (mutually exclusive with
            *remainder_tables*).
        :arg check_symmetry: forwarded to :meth:`pack_matrices` when
            *remainder_matrices* is provided.
        """
        if remainder_tables is not None and remainder_matrices is not None:
            raise ValueError(
                "pass at most one of remainder_tables and remainder_matrices"
            )
        n_terms = len(coeffs)
        if n_terms != len(term_tables):
            raise ValueError(
                f"len(coeffs)={n_terms} does not match "
                f"len(term_tables)={len(term_tables)}"
            )
        if n_terms == 0 and remainder_tables is None and remainder_matrices is None:
            raise ValueError(
                "combine_packed_tables requires at least one term or remainder"
            )
        rem_packed: Sequence[np.ndarray] | None = remainder_tables
        if remainder_matrices is not None:
            rem_packed = self.pack_matrices(
                remainder_matrices, check_symmetry=check_symmetry
            )
        n_tabs = len(self._packed_tables)
        for m, t_seq in enumerate(term_tables):
            if len(t_seq) != n_tabs:
                raise ValueError(
                    f"term_tables[{m}] has {len(t_seq)} tables, expected {n_tabs}"
                )
        if rem_packed is not None and len(rem_packed) != n_tabs:
            raise ValueError(
                f"remainder has {len(rem_packed)} tables, expected {n_tabs}"
            )
        if self.parts == 1 and any(
            float(np.imag(c)) != 0.0 for c in coeffs
        ):
            raise ValueError("complex coefficients require a complex-dtype plan")
        c_list = [
            complex(c) if self.parts == 2 else float(np.real(c)) for c in coeffs
        ]

        with self._lock:
            # Validate all input shapes before mutating any live packed buffer.
            for i, dst in enumerate(self._packed_tables):
                for m in range(n_terms):
                    tm = term_tables[m][i]
                    if tm.shape != dst.shape:
                        raise ValueError(
                            f"term_tables[{m}][{i}] has shape {tm.shape}, "
                            f"expected {dst.shape}"
                        )
                if rem_packed is not None:
                    ri = rem_packed[i]
                    if ri.shape != dst.shape:
                        raise ValueError(
                            f"remainder[{i}] has shape {ri.shape}, "
                            f"expected {dst.shape}"
                        )
            blas_axpy = None
            if self.parts == 1:
                from scipy.linalg import blas as _scipy_blas

                blas_axpy = (
                    _scipy_blas.daxpy
                    if self.real_dtype == np.dtype(np.float64)
                    else _scipy_blas.saxpy
                )
            for i, dst in enumerate(self._packed_tables):
                if n_terms == 0:
                    dst.fill(0)
                else:
                    first_c = c_list[0]
                    t0 = term_tables[0][i]
                    if self.parts == 1:
                        np.multiply(t0, first_c, out=dst)
                        dst_flat = dst.ravel()
                        for m in range(1, n_terms):
                            cm = c_list[m]
                            if cm != 0.0:
                                assert blas_axpy is not None
                                blas_axpy(term_tables[m][i].ravel(), dst_flat, a=cm)
                    else:
                        acc = np.zeros_like(dst)
                        for m in range(n_terms):
                            tm = term_tables[m][i]
                            cm = complex(c_list[m])
                            if cm.real != 0.0:
                                acc += cm.real * tm
                            if cm.imag != 0.0:
                                acc[:, :, 0::2] -= cm.imag * tm[:, :, 1::2]
                                acc[:, :, 1::2] += cm.imag * tm[:, :, 0::2]
                        np.copyto(dst, acc)
                if rem_packed is not None:
                    dst[...] += rem_packed[i]
            self._table_version += 1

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
        symmetrize_list1_block_3d,
    )


def __getattr__(name: str) -> Any:
    """Lazily expose graded-tree dense fold helpers without circular imports."""
    if name in ("GradedDenseFold", "symmetrize_list1_block_3d"):
        from volumential.fmm import _list1_graded_fold

        return getattr(_list1_graded_fold, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FoldPattern",
    "FoldReport",
    "GradedDenseFold",
    "List1Fold",
    "List1FoldPlan",
    "List1FoldUnsupportedError",
    "auto_folds_orbit_tables",
    "auto_folds_uniform_grid",
    "fold_plan_bytes",
    "folds_uniform_grid",
    "parity_sign",
    "symmetrize_list1_block_3d",
    "validate_list1_fold",
]
