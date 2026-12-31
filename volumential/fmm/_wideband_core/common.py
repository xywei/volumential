# SPDX-License-Identifier: MIT
"""Dim-generic tree, validation, dtype, normalization, and driver core (2D & 3D).

Unifies the duplicated configuration validation, precision/dtype resolution
(``complex128`` / ``complex64``), coordinate and dipole normalization, adaptive
quadtree/octree + Lists 1--4 CSR assembly (delegating compiled tree building to
:func:`volumential.fmm.adaptive_native_fmm.direct.build_adaptive_tree`), and
thread-safe evaluation orchestration shared by :mod:`wideband_helmholtz_2d` and
:mod:`wideband_helmholtz_3d`.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Literal

import numpy as np

from volumential.tree.adaptive import (
    adaptive_tree_to_pair_dict,
    build_adaptive_tree_numpy,
)
from volumential.tree.geometry import normalize_points


WidebandDTypeLike = np.dtype[Any] | type | str


def rows_view(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Lazily construct a :class:`loopty.Rows` wrapper without top-level import."""
    from loopty import Rows

    return Rows(values, offsets=offsets)


def make_readonly(*arrays: np.ndarray) -> None:
    """Mark fixed index arrays read-only for Loopty ``auto_checking_once``."""
    for arr in arrays:
        arr.setflags(write=False)


def resolve_wideband_dtype(
    dtype: WidebandDTypeLike,
) -> tuple[np.dtype[Any], np.dtype[Any], str, str]:
    """Resolve working complex/real dtypes (``fp64`` or ``fp32``)."""
    dt = np.dtype(dtype)
    if dt in (np.dtype(np.complex128), np.dtype(np.float64)):
        return np.dtype(np.complex128), np.dtype(np.float64), "<c16", "<f8"
    if dt in (np.dtype(np.complex64), np.dtype(np.float32)):
        return np.dtype(np.complex64), np.dtype(np.float32), "<c8", "<f4"
    raise ValueError(
        f"Unsupported wideband Helmholtz dtype {dtype!r}; "
        "expected complex128/float64 or complex64/float32."
    )


def validate_wideband_config(
    *,
    dim: int,
    k: complex,
    tol: float,
    ncrit: int | None,
    max_level: int,
    max_level_upper: int,
    normalization: str,
    valid_normalizations: tuple[str, ...],
    points_layout: str,
    valid_layouts: tuple[str, ...],
    crossover_kh: float | None,
    num_threads: int | None,
    dtype: WidebandDTypeLike,
) -> None:
    """Validate common 2D/3D wideband Helmholtz FMM configuration parameters."""
    kc = complex(k)
    if not (math.isfinite(kc.real) and math.isfinite(kc.imag)):
        raise ValueError(f"k must be finite, got {k!r}")
    if abs(kc) == 0.0:
        raise ValueError(f"k must be nonzero for Helmholtz{dim}D")
    if kc.imag < -1e-15:
        raise ValueError(
            f"Im(k) must be non-negative for outgoing Helmholtz kernel, got {kc!r}"
        )
    if dim == 2 and kc.real < -1e-15:
        raise ValueError(f"Re(k) must be non-negative, got {kc!r}")
    if not (0.0 < tol < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    if ncrit is not None and ncrit < 1:
        raise ValueError(f"ncrit must be >= 1, got {ncrit!r}")
    if not (1 <= max_level <= max_level_upper):
        raise ValueError(
            f"max_level must lie in [1, {max_level_upper}], got {max_level!r}"
        )
    if normalization not in valid_normalizations:
        raise ValueError(f"Unsupported normalization {normalization!r}")
    if points_layout not in valid_layouts:
        raise ValueError(f"Unknown points_layout={points_layout!r}")
    if crossover_kh is not None and crossover_kh <= 0.0:
        raise ValueError(f"crossover_kh must be positive, got {crossover_kh!r}")
    if num_threads is not None and num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads!r}")
    resolve_wideband_dtype(dtype)


_F64_DTYPE: np.dtype[Any] = np.dtype(np.float64)
_C128_DTYPE: np.dtype[Any] = np.dtype(np.complex128)


def normalize_points_dim(
    pts: np.ndarray,
    *,
    dim: int,
    layout: Any,
    name: str,
    real_dtype: np.dtype[Any] = _F64_DTYPE,
) -> tuple[np.ndarray, ...]:
    """Validate and unpack 2D/3D point coordinates into contiguous real arrays."""
    coords, _ = normalize_points(pts, dim=dim, layout=layout, name=name)
    dt = np.dtype(real_dtype)
    return tuple(np.ascontiguousarray(coords[ax], dtype=dt) for ax in range(dim))


def normalize_dipoles_dim(
    dim: int,
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: Any,
    *,
    complex_dtype: np.dtype[Any] = _C128_DTYPE,
    real_dtype: np.dtype[Any] = _F64_DTYPE,
) -> tuple[np.ndarray, ...] | None:
    """Normalize optional 2D/3D dipole inputs into split ``(pxr, pxi, ...)``."""
    if dipoles is not None and (dipstr is not None or dipvec is not None):
        raise ValueError(
            "Provide either 'dipoles' or ('dipstr', 'dipvec'), not both."
        )
    cdt = np.dtype(complex_dtype)
    rdt = np.dtype(real_dtype)
    dxn = f"{dim}xN"
    nxd = f"Nx{dim}"
    if dipoles is not None:
        arr = np.asarray(dipoles, dtype=cdt)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be a 2D array, got shape {arr.shape}")
        if layout == dxn or (layout == "auto" and arr.shape == (dim, n_src)):
            if arr.shape != (dim, n_src):
                raise ValueError(
                    f"dipoles expected shape ({dim}, {n_src}), got {arr.shape}"
                )
            vec = arr
        elif layout == nxd or (layout == "auto" and arr.shape == (n_src, dim)):
            if arr.shape != (n_src, dim):
                raise ValueError(
                    f"dipoles expected shape ({n_src}, {dim}), got {arr.shape}"
                )
            vec = arr.T
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        out: list[np.ndarray] = []
        for ax in range(dim):
            out.append(np.ascontiguousarray(vec[ax].real, dtype=rdt))
            out.append(np.ascontiguousarray(vec[ax].imag, dtype=rdt))
        return tuple(out)

    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=cdt).ravel()
    if ds.size != n_src:
        raise ValueError(f"dipstr length {ds.size} != n_src={n_src}")
    vecs = normalize_points_dim(
        dipvec, dim=dim, layout=layout, name="dipvec", real_dtype=rdt
    )
    if vecs[0].size != n_src:
        raise ValueError(f"dipvec length {vecs[0].size} != n_src={n_src}")
    out = []
    for ax in range(dim):
        comp = ds * vecs[ax]
        out.append(np.ascontiguousarray(comp.real, dtype=rdt))
        out.append(np.ascontiguousarray(comp.imag, dtype=rdt))
    return tuple(out)


def build_adaptive_tree_pair_dict(
    dim: int,
    src_coords: tuple[np.ndarray, ...],
    tgt_coords: tuple[np.ndarray, ...],
    *,
    same_src_tgt: bool,
    root_center: tuple[float, ...],
    root_side: float,
    ncrit: int,
    max_level: int,
    use_native_c: bool,
    key_style: Literal["wh2d", "wh3d"],
) -> dict[str, Any]:
    """Build adaptive 2D quadtree / 3D octree and Lists 1--4 via shared core.

    Uses the compiled AOT C99+OpenMP adaptive tree builder from
    :mod:`volumential.fmm.adaptive_native_fmm.direct` when available and
    ``max_level <= 24``, falling back cleanly to
    :func:`volumential.tree.adaptive.build_adaptive_tree_numpy`.
    """
    src_f64 = np.vstack([np.asarray(c, dtype=np.float64) for c in src_coords])
    tgt_f64 = (
        None
        if same_src_tgt
        else np.vstack([np.asarray(c, dtype=np.float64) for c in tgt_coords])
    )
    n_src = int(src_f64.shape[1])
    n_tgt = n_src if same_src_tgt else int(tgt_f64.shape[1])  # type: ignore[union-attr]

    tree = None
    if use_native_c and max_level <= 24 and n_src > 0 and n_tgt > 0:
        try:
            from volumential.fmm.adaptive_native_fmm.direct import (
                build_adaptive_tree,
            )

            tree = build_adaptive_tree(
                src_f64,
                tgt_f64,
                max_leaf_size=int(ncrit),
                max_level=int(max_level),
                backend="auto",
                layout="dxN",
            )
        except (ImportError, RuntimeError):
            tree = None

    if tree is None:
        tree = build_adaptive_tree_numpy(
            dim,
            src_f64,
            tgt_f64,
            np.array(root_center, dtype=np.float64),
            float(root_side),
            int(ncrit),
            int(max_level),
        )
    res = adaptive_tree_to_pair_dict(tree, key_style=key_style)
    res["root_side"] = float(tree.root_extent)
    return res


def compute_bounding_box(
    src_coords: tuple[np.ndarray, ...],
    tgt_coords: tuple[np.ndarray, ...],
    *,
    same_src_tgt: bool,
    pad_rel: float,
    min_span: float,
) -> tuple[tuple[float, ...], float]:
    """Compute dim-generic bounding square/cube ``(root_center, root_side)``."""
    dim = len(src_coords)
    n_src = int(src_coords[0].size)
    n_tgt = int(tgt_coords[0].size)
    if n_src == 0 and n_tgt == 0:
        return (0.0,) * dim, 1.0
    centers: list[float] = []
    span = min_span
    for ax in range(dim):
        all_c = (
            src_coords[ax]
            if same_src_tgt
            else np.concatenate([src_coords[ax], tgt_coords[ax]])
        )
        cmin = float(np.min(all_c))
        cmax = float(np.max(all_c))
        centers.append(0.5 * (cmin + cmax))
        span = max(span, cmax - cmin)
    if span == 0.0:
        span = 1.0
    return tuple(centers), span * (1.0 + pad_rel)


def build_list1_csr(
    n_boxes: int,
    is_leaf: np.ndarray,
    tgt_start: np.ndarray,
    tgt_end: np.ndarray,
    l1_t: np.ndarray,
    l1_s: np.ndarray,
    *,
    sort_by_tgt_start: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build target-leaf CSR ``(tgt_leaves, l1_ptr, l1_src_boxes)`` for List 1."""
    tgt_leaves = np.flatnonzero((is_leaf == 1) & (tgt_end > tgt_start)).astype(
        np.int32
    )
    if sort_by_tgt_start and tgt_leaves.size > 0:
        tgt_leaves = tgt_leaves[np.argsort(tgt_start[tgt_leaves])]
    tgt_leaves = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
    if l1_t.size > 0 and tgt_leaves.size > 0:
        box_to_li = np.full(n_boxes, -1, dtype=np.int32)
        box_to_li[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
        li_idx = box_to_li[l1_t]
        order = np.argsort(li_idx, kind="stable")
        l1_src_boxes = np.ascontiguousarray(l1_s[order], dtype=np.int32)
        cnts = np.bincount(li_idx[order], minlength=tgt_leaves.size)
        l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
        np.cumsum(cnts, out=l1_ptr[1:])
        return tgt_leaves, l1_ptr, l1_src_boxes
    return (
        tgt_leaves,
        np.zeros(tgt_leaves.size + 1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )


def group_pairs_by_level_csr(
    key_boxes: np.ndarray,
    val_boxes: np.ndarray,
    box_levels: np.ndarray,
    max_level: int,
    *,
    key_is_level_box: bool,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group ``(key_boxes, val_boxes)`` pairs by level into CSR tuples."""
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if key_boxes.size == 0:
        return out
    lvls = box_levels[key_boxes if key_is_level_box else val_boxes]
    for ell in range(2, max_level + 1):
        m = lvls == ell
        if not np.any(m):
            continue
        uniq_k, inv = np.unique(key_boxes[m], return_inverse=True)
        ord_ = np.argsort(inv, kind="stable")
        cnt = np.bincount(inv[ord_], minlength=uniq_k.size)
        ptr = np.zeros(uniq_k.size + 1, dtype=np.int32)
        np.cumsum(cnt, out=ptr[1:])
        out[ell] = (
            np.ascontiguousarray(uniq_k, dtype=np.int32),
            ptr,
            np.ascontiguousarray(val_boxes[m][ord_], dtype=np.int32),
        )
    return out


def prepare_direct_inputs(
    *,
    dim: int,
    sources: np.ndarray,
    charges: np.ndarray | None,
    targets: np.ndarray | None,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    k: complex,
    pg: int,
    points_layout: Any,
    target_indices: np.ndarray | None,
    dtype: WidebandDTypeLike = np.complex128,
) -> dict[str, Any]:
    """Validate and normalize inputs shared by 2D & 3D direct Helmholtz eval."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kc = complex(k)
    if abs(kc) == 0.0:
        raise ValueError("k must be nonzero")
    if kc.imag < -1e-15:
        raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
    cdt, rdt, c_str, r_str = resolve_wideband_dtype(dtype)

    s_coords = normalize_points_dim(
        sources, dim=dim, layout=points_layout, name="sources", real_dtype=rdt
    )
    n_src = int(s_coords[0].size)
    if targets is None:
        same_src_tgt = True
        t_full = s_coords
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        t_full = normalize_points_dim(
            targets, dim=dim, layout=points_layout, name="targets", real_dtype=rdt
        )
        n_tgt_full = int(t_full[0].size)

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        t_coords = tuple(np.ascontiguousarray(c[tidx], dtype=rdt) for c in t_full)
        self_skip = tidx if same_src_tgt else None
    else:
        t_coords = t_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(t_coords[0].size)

    has_chg = charges is not None
    dip_norm = normalize_dipoles_dim(
        dim,
        n_src,
        dipstr,
        dipvec,
        dipoles,
        points_layout,
        complex_dtype=cdt,
        real_dtype=rdt,
    )
    has_dip = dip_norm is not None
    if not has_chg and not has_dip:
        raise ValueError("At least one of 'charges' or dipoles must be provided.")

    if has_chg:
        chg_arr = np.asarray(charges, dtype=cdt).ravel()
        if chg_arr.size != n_src:
            raise ValueError(f"charges length {chg_arr.size} != n_src={n_src}")
        cr = np.ascontiguousarray(chg_arr.real, dtype=rdt)
        ci = np.ascontiguousarray(chg_arr.imag, dtype=rdt)
    else:
        chg_arr = None
        cr = ci = np.empty(1, dtype=rdt)

    if has_dip and dip_norm is not None:
        dip_parts = dip_norm
    else:
        dip_parts = tuple(np.empty(1, dtype=rdt) for _ in range(2 * dim))

    return {
        "kc": kc,
        "cdt": cdt,
        "rdt": rdt,
        "c_str": c_str,
        "r_str": r_str,
        "s_coords": s_coords,
        "t_coords": t_coords,
        "n_src": n_src,
        "n_eval": n_eval,
        "self_skip": self_skip,
        "has_chg": has_chg,
        "chg_arr": chg_arr,
        "cr": cr,
        "ci": ci,
        "has_dip": has_dip,
        "dip_parts": dip_parts,
    }


class WidebandHelmholtzBase:
    """Shared base orchestration for 2D & 3D wideband Helmholtz FMM solvers."""

    _dim: int
    _config: Any
    _k: complex
    _alpha: complex
    _cdt: np.dtype[Any]
    _rdt: np.dtype[Any]
    _c_str: str
    _r_str: str
    _num_threads: int
    _lib: Any | None
    _backend: str
    _n_src: int
    _n_tgt: int
    _same_src_tgt: bool
    _n_boxes: int
    _n_leaves: int
    _max_level: int
    _ncrit: int
    _tree_s: float
    _setup_s: float
    _src_perm: np.ndarray
    _tgt_perm: np.ndarray
    _eval_lock: threading.Lock

    @property
    def backend(self) -> str:
        """Return the active execution backend (``'c99_openmp'`` or ``'numpy'``)."""
        return self._backend

    def _prepare_eval_buffers(
        self,
        charges: np.ndarray | None,
        dipstr: np.ndarray | None,
        dipvec: np.ndarray | None,
        dipoles: np.ndarray | None,
        pg: int,
    ) -> dict[str, Any]:
        """Validate and permute evaluation inputs into leaf-contiguous arrays."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        has_chg = charges is not None
        dip_norm = normalize_dipoles_dim(
            self._dim,
            self._n_src,
            dipstr,
            dipvec,
            dipoles,
            self._config.points_layout,
            complex_dtype=self._cdt,
            real_dtype=self._rdt,
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        rdt = self._rdt
        cdt = self._cdt
        if has_chg:
            chg_arr = np.asarray(charges, dtype=cdt).ravel()
            if chg_arr.size != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.size} != n_src={self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr_ord = np.ascontiguousarray(chg_ord.real, dtype=rdt)
            ci_ord = np.ascontiguousarray(chg_ord.imag, dtype=rdt)
        else:
            chg_ord = None
            cr_ord = ci_ord = np.empty(1, dtype=rdt)

        if has_dip and dip_norm is not None:
            dip_ord = tuple(
                np.ascontiguousarray(arr[self._src_perm], dtype=rdt)
                for arr in dip_norm
            )
            dip_c = tuple(
                (dip_ord[2 * ax] + 1j * dip_ord[2 * ax + 1]).astype(cdt)
                for ax in range(self._dim)
            )
        else:
            dip_ord = tuple(np.empty(1, dtype=rdt) for _ in range(2 * self._dim))
            dip_c = None

        n_tgt = self._n_tgt
        pot_r = np.zeros(n_tgt, dtype=rdt)
        pot_i = np.zeros(n_tgt, dtype=rdt)
        grads = tuple(
            np.zeros(n_tgt, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
            for _ in range(2 * self._dim)
        )
        return {
            "has_chg": has_chg,
            "chg_ord": chg_ord,
            "cr": cr_ord,
            "ci": ci_ord,
            "has_dip": has_dip,
            "dip_ord": dip_ord,
            "dip_c": dip_c,
            "pot_r": pot_r,
            "pot_i": pot_i,
            "grads": grads,
        }

    def _finalize_outputs(
        self,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        grads: tuple[np.ndarray, ...],
        pg: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Apply normalization and scatter results back to original target order."""
        cdt = self._cdt
        n_tgt = self._n_tgt
        alpha = self._alpha
        pot_out = np.empty(n_tgt, dtype=cdt)
        pot_out[self._tgt_perm] = ((pot_r + 1j * pot_i) * alpha).astype(cdt)
        if pg != 2:
            return pot_out, None
        grad_out = np.empty((self._dim, n_tgt), dtype=cdt)
        for ax in range(self._dim):
            gr = grads[2 * ax]
            gi = grads[2 * ax + 1]
            grad_out[ax, self._tgt_perm] = ((gr + 1j * gi) * alpha).astype(cdt)
        return pot_out, grad_out

    def _assemble_timings(
        self,
        *,
        near_s: float,
        far_s: float,
        stage_times: tuple[float, float, float, float, float, float, float],
        eval_s: float,
    ) -> dict[str, float]:
        """Assemble standard stage timing dictionary."""
        p2m_s, upward_s, m2l_s, downward_s, l2p_s, list3_s, list4_s = stage_times
        return {
            "tree_s": self._tree_s,
            "setup_s": self._setup_s,
            "near_s": near_s,
            "far_s": far_s,
            "p2m_s": p2m_s,
            "upward_s": upward_s,
            "m2l_s": m2l_s,
            "downward_s": downward_s,
            "l2p_s": l2p_s,
            "list3_s": list3_s,
            "list4_s": list4_s,
            "eval_s": eval_s,
            "total_s": self._tree_s + self._setup_s + eval_s,
        }

    def _assemble_stats(
        self,
        *,
        low_lvls: list[int],
        high_lvls: list[int],
        level_orders: dict[int, int],
        level_sig_sizes: dict[int, int],
        peak_far_bytes: int,
    ) -> dict[str, Any]:
        """Assemble standard diagnostic stats dictionary."""
        return {
            "n_src": self._n_src,
            "n_tgt": self._n_tgt,
            "n_boxes": self._n_boxes,
            "n_leaves": self._n_leaves,
            "max_level": self._max_level,
            "ncrit": self._ncrit,
            "n_low_levels": len(low_lvls),
            "n_high_levels": len(high_lvls),
            "crossover_level": max(high_lvls) if high_lvls else None,
            "backend": self._backend,
            "dtype": str(self._cdt),
            "num_threads": self._num_threads,
            "level_orders": level_orders,
            "level_sig_sizes": level_sig_sizes,
            "peak_far_bytes": peak_far_bytes,
        }

    def _empty_eval_result(self, result_cls: Any, pg: int, t0: float) -> Any:
        """Return empty-input result container with zeroed arrays and metadata."""
        n_tgt = self._n_tgt
        eval_s = time.perf_counter() - t0
        return result_cls(
            potential=np.zeros(n_tgt, dtype=self._cdt),
            grad=(
                np.zeros((self._dim, n_tgt), dtype=self._cdt) if pg == 2 else None
            ),
            timings=self._assemble_timings(
                near_s=0.0,
                far_s=0.0,
                stage_times=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                eval_s=eval_s,
            ),
            stats=self._assemble_stats(
                low_lvls=[],
                high_lvls=[],
                level_orders={},
                level_sig_sizes={},
                peak_far_bytes=0,
            ),
        )
