# SPDX-License-Identifier: MIT
"""Dim-generic tree, validation, dtype, normalization, and driver core (2D & 3D)."""

from __future__ import annotations

import importlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.tree.adaptive import (
    adaptive_tree_to_pair_dict,
    build_adaptive_tree_numpy,
)
from volumential.tree.geometry import normalize_points


WidebandDTypeLike = np.dtype[Any] | type | str
_F64_DTYPE: np.dtype[Any] = np.dtype(np.float64)
_C128_DTYPE: np.dtype[Any] = np.dtype(np.complex128)


def cast_contiguous(arr: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Return a C-contiguous array cast to ``dtype``."""
    return np.ascontiguousarray(arr, dtype=dtype)


def rows_view(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Lazily construct a :class:`loopty.Rows` wrapper without top-level import."""
    from loopty import Rows

    return Rows(values, offsets=offsets)


def make_readonly(*arrays: np.ndarray) -> None:
    """Mark fixed index arrays read-only for Loopty ``auto_checking_once``."""
    for arr in arrays:
        arr.setflags(write=False)


class PeakByteTracker:
    """Track live and peak byte footprint during level-streaming FMM passes."""

    __slots__ = ("live", "peak")

    def __init__(self) -> None:
        self.live = 0
        self.peak = 0

    def add(self, nbytes: int) -> None:
        """Record an allocation of *nbytes* and update the peak."""
        self.live += nbytes
        self.peak = max(self.peak, self.live)

    def sub(self, nbytes: int) -> None:
        """Record a release of *nbytes*."""
        self.live = max(0, self.live - nbytes)


def load_wideband_c_lib(
    module_path: str, loader_name: str, real_dtype_str: str = "<f8"
) -> Any | None:
    """Lazily import and load a compiled 2D/3D wideband StageBundle handle."""
    try:
        mod = importlib.import_module(module_path)
    except ImportError:
        return None
    return getattr(mod, loader_name)(real_dtype_str)


def wideband_c_lib_available(module_path: str, avail_name: str) -> bool:
    """Return ``True`` when the compiled 2D/3D wideband backend is available."""
    try:
        mod = importlib.import_module(module_path)
    except ImportError:
        return False
    return bool(getattr(mod, avail_name)())


def build_optional_list1_csr(
    include_near_field: bool,
    n_boxes: int,
    is_leaf: np.ndarray,
    tgt_start: np.ndarray,
    tgt_end: np.ndarray,
    l1_t: np.ndarray,
    l1_s: np.ndarray,
    *,
    sort_by_tgt_start: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build List-1 CSR when ``include_near_field`` is True, else empty CSR."""
    if include_near_field:
        return build_list1_csr(
            n_boxes, is_leaf, tgt_start, tgt_end, l1_t, l1_s,
            sort_by_tgt_start=sort_by_tgt_start,
        )
    return (
        np.empty(0, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )


@dataclass(frozen=True)
class WidebandHelmholtzConfigBase:
    """Shared frozen configuration fields for 2D & 3D wideband Helmholtz FMM."""

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 24
    normalization: Any = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: Any = "auto"
    dtype: np.dtype[Any] | type | str = "complex128"
    include_near_field: bool = True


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
    *, dim: int, k: complex, tol: float, ncrit: int | None,
    max_level: int, max_level_upper: int, normalization: str,
    valid_normalizations: tuple[str, ...], points_layout: str,
    valid_layouts: tuple[str, ...], crossover_kh: float | None,
    num_threads: int | None, dtype: WidebandDTypeLike,
    include_near_field: bool = True,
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
    if not isinstance(include_near_field, bool):
        raise ValueError(
            f"include_near_field must be a bool, got {include_near_field!r}"
        )
    resolve_wideband_dtype(dtype)


def normalize_points_dim(
    pts: np.ndarray, *, dim: int, layout: Any, name: str,
    real_dtype: np.dtype[Any] = _F64_DTYPE,
) -> tuple[np.ndarray, ...]:
    """Validate and unpack 2D/3D point coordinates into contiguous real arrays."""
    coords, _ = normalize_points(pts, dim=dim, layout=layout, name=name)
    dt = np.dtype(real_dtype)
    return tuple(np.ascontiguousarray(coords[ax], dtype=dt) for ax in range(dim))


def normalize_dipoles_dim(
    dim: int, n_src: int, dipstr: np.ndarray | None, dipvec: np.ndarray | None,
    dipoles: np.ndarray | None, layout: Any, *,
    complex_dtype: np.dtype[Any] = _C128_DTYPE,
    real_dtype: np.dtype[Any] = _F64_DTYPE,
) -> tuple[np.ndarray, ...] | None:
    """Normalize optional 2D/3D dipole inputs into split ``(pxr, pxi, ...)``."""
    if dipoles is not None and (dipstr is not None or dipvec is not None):
        raise ValueError(
            "Provide either 'dipoles' or ('dipstr', 'dipvec'), not both."
        )
    cdt, rdt = np.dtype(complex_dtype), np.dtype(real_dtype)
    if dipoles is not None:
        arr = np.asarray(dipoles, dtype=cdt)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be a 2D array, got shape {arr.shape}")
        dxn, nxd = f"{dim}xN", f"Nx{dim}"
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
        return tuple(
            np.ascontiguousarray(part, dtype=rdt)
            for ax in range(dim)
            for part in (vec[ax].real, vec[ax].imag)
        )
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
    return tuple(
        np.ascontiguousarray(part, dtype=rdt)
        for ax in range(dim)
        for comp in (ds * vecs[ax],)
        for part in (comp.real, comp.imag)
    )


def build_adaptive_tree_pair_dict(
    dim: int, src_coords: tuple[np.ndarray, ...],
    tgt_coords: tuple[np.ndarray, ...], *, same_src_tgt: bool,
    root_center: tuple[float, ...], root_side: float, ncrit: int,
    max_level: int, use_native_c: bool, key_style: Literal["wh2d", "wh3d"],
) -> dict[str, Any]:
    """Build adaptive 2D quadtree / 3D octree and Lists 1--4 via shared core."""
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
                src_f64, tgt_f64, max_leaf_size=int(ncrit),
                max_level=int(max_level), backend="auto", layout="dxN",
            )
        except (ImportError, RuntimeError):
            tree = None
    if tree is None:
        tree = build_adaptive_tree_numpy(
            dim, src_f64, tgt_f64, np.array(root_center, dtype=np.float64),
            float(root_side), int(ncrit), int(max_level),
        )
    res = adaptive_tree_to_pair_dict(tree, key_style=key_style)
    res["root_side"] = float(tree.root_extent)
    return res


def compute_bounding_box(
    src_coords: tuple[np.ndarray, ...], tgt_coords: tuple[np.ndarray, ...], *,
    same_src_tgt: bool, pad_rel: float, min_span: float,
) -> tuple[tuple[float, ...], float]:
    """Compute dim-generic bounding square/cube ``(root_center, root_side)``."""
    dim = len(src_coords)
    if src_coords[0].size == 0 and tgt_coords[0].size == 0:
        return (0.0,) * dim, 1.0
    centers: list[float] = []
    span = min_span
    for ax in range(dim):
        all_c = (
            src_coords[ax]
            if same_src_tgt
            else np.concatenate([src_coords[ax], tgt_coords[ax]])
        )
        cmin, cmax = float(np.min(all_c)), float(np.max(all_c))
        centers.append(0.5 * (cmin + cmax))
        span = max(span, cmax - cmin)
    return tuple(centers), (1.0 if span == 0.0 else span) * (1.0 + pad_rel)


def build_list1_csr(
    n_boxes: int, is_leaf: np.ndarray, tgt_start: np.ndarray,
    tgt_end: np.ndarray, l1_t: np.ndarray, l1_s: np.ndarray, *,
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
        l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
        cnt = np.bincount(li_idx[order], minlength=tgt_leaves.size)
        np.cumsum(cnt, out=l1_ptr[1:])
        return tgt_leaves, l1_ptr, np.ascontiguousarray(l1_s[order], dtype=np.int32)
    return (
        tgt_leaves,
        np.zeros(tgt_leaves.size + 1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )


def group_pairs_by_level_csr(
    key_boxes: np.ndarray, val_boxes: np.ndarray, box_levels: np.ndarray,
    max_level: int, *, key_is_level_box: bool,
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
        ptr = np.zeros(uniq_k.size + 1, dtype=np.int32)
        np.cumsum(np.bincount(inv[ord_], minlength=uniq_k.size), out=ptr[1:])
        out[ell] = (
            np.ascontiguousarray(uniq_k, dtype=np.int32),
            ptr,
            np.ascontiguousarray(val_boxes[m][ord_], dtype=np.int32),
        )
    return out


def prepare_direct_inputs(
    *, dim: int, sources: np.ndarray, charges: np.ndarray | None,
    targets: np.ndarray | None, dipstr: np.ndarray | None,
    dipvec: np.ndarray | None, dipoles: np.ndarray | None, k: complex,
    pg: int, points_layout: Any, target_indices: np.ndarray | None,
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
    same_src_tgt = targets is None
    t_full = (
        s_coords
        if same_src_tgt
        else normalize_points_dim(
            targets, dim=dim, layout=points_layout, name="targets", real_dtype=rdt
        )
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
        dim, n_src, dipstr, dipvec, dipoles, points_layout,
        complex_dtype=cdt, real_dtype=rdt,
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
    dip_parts = (
        dip_norm
        if (has_dip and dip_norm is not None)
        else tuple(np.empty(1, dtype=rdt) for _ in range(2 * dim))
    )
    return {
        "kc": kc, "cdt": cdt, "rdt": rdt, "c_str": c_str, "r_str": r_str,
        "s_coords": s_coords, "t_coords": t_coords, "n_src": n_src,
        "n_eval": n_eval, "self_skip": self_skip, "has_chg": has_chg,
        "chg_arr": chg_arr, "cr": cr, "ci": ci, "has_dip": has_dip,
        "dip_parts": dip_parts,
    }


def finalize_direct_outputs(
    pot_r: np.ndarray, pot_i: np.ndarray, grads: tuple[np.ndarray, ...],
    alpha: complex, cdt: np.dtype[Any], pg: int, dim: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Scale and pack direct-eval real/imag buffers into complex outputs."""
    pot = ((pot_r + 1j * pot_i) * alpha).astype(cdt, copy=False)
    if pg != 2:
        return pot, None
    grad = np.empty((dim, pot.size), dtype=cdt)
    for ax in range(dim):
        grad[ax] = ((grads[2 * ax] + 1j * grads[2 * ax + 1]) * alpha).astype(
            cdt, copy=False
        )
    return pot, grad


def run_direct_helmholtz_common(
    *, dim: int, sources: np.ndarray, charges: np.ndarray | None,
    targets: np.ndarray | None, dipstr: np.ndarray | None,
    dipvec: np.ndarray | None, dipoles: np.ndarray | None, k: complex, pg: int,
    normalization: str, valid_normalizations: tuple[str, ...], alpha: complex,
    use_native_c: bool, num_threads: int | None, points_layout: Any,
    target_indices: np.ndarray | None, dtype: WidebandDTypeLike,
    load_lib: Callable[[str], Any | None],
    run_kernel: Callable[
        [Any, dict[str, Any], int, np.ndarray, np.ndarray, tuple[np.ndarray, ...]],
        None,
    ],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Shared 2D/3D direct Helmholtz validation, allocation, and finalization."""
    from volumential.fmm._wideband_core._runtime import apply_num_threads

    if normalization not in valid_normalizations:
        raise ValueError(f"Unsupported normalization {normalization!r}")
    inp = prepare_direct_inputs(
        dim=dim, sources=sources, charges=charges, targets=targets,
        dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, k=k, pg=pg,
        points_layout=points_layout, target_indices=target_indices, dtype=dtype,
    )
    cdt, rdt, n_eval = inp["cdt"], inp["rdt"], inp["n_eval"]
    if n_eval == 0 or inp["n_src"] == 0:
        return (
            np.zeros(n_eval, dtype=cdt),
            np.zeros((dim, n_eval), dtype=cdt) if pg == 2 else None,
        )
    lib = load_lib(inp["r_str"])
    if lib is None:
        raise RuntimeError(
            f"Compiled Loopty {dim}D wideband StageBundle is unavailable."
        )
    nt = (int(num_threads) if num_threads is not None else 0) if use_native_c else 1
    apply_num_threads(nt)
    pot_r, pot_i = np.zeros(n_eval, dtype=rdt), np.zeros(n_eval, dtype=rdt)
    grads = tuple(
        np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
        for _ in range(2 * dim)
    )
    run_kernel(lib, inp, nt, pot_r, pot_i, grads)
    return finalize_direct_outputs(pot_r, pot_i, grads, alpha, cdt, pg, dim)


class WidebandHelmholtzBase:
    """Shared base orchestration for 2D & 3D wideband Helmholtz FMM solvers."""

    _dim: int
    _config: Any
    _cfg: Any
    _k: complex
    _tol: float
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
    _parent: np.ndarray
    _level: np.ndarray
    _children: np.ndarray
    _is_leaf: np.ndarray
    _src_start: np.ndarray
    _src_end: np.ndarray
    _tgt_start: np.ndarray
    _tgt_end: np.ndarray
    _ix: np.ndarray
    _iy: np.ndarray
    _iz: np.ndarray
    _cx_f64: np.ndarray
    _cy_f64: np.ndarray
    _cz_f64: np.ndarray
    _cx: np.ndarray
    _cy: np.ndarray
    _cz: np.ndarray
    _sx_ord: np.ndarray
    _sy_ord: np.ndarray
    _sz_ord: np.ndarray
    _tx_ord: np.ndarray
    _ty_ord: np.ndarray
    _tz_ord: np.ndarray
    _eval_lock: threading.Lock

    def _init_common_setup(
        self,
        sources: np.ndarray,
        targets: np.ndarray | None,
        config: Any,
        *,
        alpha: complex,
        load_lib: Callable[[str], Any | None],
        pts_dtype: np.dtype[Any] | None,
        pad_rel: float,
        min_span: float,
        auto_ncrit: Callable[[int, int, float, float], int],
    ) -> tuple[
        tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[float, ...], float
    ]:
        """Initialize shared config, dtype, normalized coords, bbox, and ncrit."""
        self._config = self._cfg = config
        self._eval_lock = threading.Lock()
        self._k = complex(config.k)
        self._tol = float(config.tol)
        self._alpha = alpha
        self._cdt, self._rdt, self._c_str, self._r_str = resolve_wideband_dtype(
            config.dtype
        )
        self._num_threads = (
            int(config.num_threads) if config.num_threads is not None else 0
        )
        self._lib = load_lib(self._r_str)
        self._backend = (
            "c99_openmp"
            if (self._lib is not None and config.use_native_c)
            else "loopty_serial"
        )
        p_dt = self._rdt if pts_dtype is None else pts_dtype
        s_coords = normalize_points_dim(
            sources, dim=self._dim, layout=config.points_layout,
            name="sources", real_dtype=p_dt,
        )
        self._n_src = int(s_coords[0].size)
        if targets is None:
            self._same_src_tgt = True
            t_coords, self._n_tgt = s_coords, self._n_src
        else:
            self._same_src_tgt = False
            t_coords = normalize_points_dim(
                targets, dim=self._dim, layout=config.points_layout,
                name="targets", real_dtype=p_dt,
            )
            self._n_tgt = int(t_coords[0].size)
        center, root_side = compute_bounding_box(
            s_coords, t_coords, same_src_tgt=self._same_src_tgt,
            pad_rel=pad_rel, min_span=min_span,
        )
        kd = abs(self._k) * root_side
        self._ncrit = (
            int(config.ncrit)
            if config.ncrit is not None
            else auto_ncrit(self._n_src, self._n_tgt, self._tol, kd)
        )
        return s_coords, t_coords, center, root_side

    @property
    def backend(self) -> str:
        """Return active backend (``'c99_openmp'`` or ``'loopty_serial'``)."""
        return self._backend

    def _prepare_eval_buffers(
        self, charges: np.ndarray | None, dipstr: np.ndarray | None,
        dipvec: np.ndarray | None, dipoles: np.ndarray | None, pg: int,
    ) -> dict[str, Any]:
        """Validate and permute evaluation inputs into leaf-contiguous arrays."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        has_chg = charges is not None
        dip_norm = normalize_dipoles_dim(
            self._dim, self._n_src, dipstr, dipvec, dipoles,
            self._config.points_layout,
            complex_dtype=self._cdt, real_dtype=self._rdt,
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )
        rdt, cdt = self._rdt, self._cdt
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
                np.ascontiguousarray(a[self._src_perm], dtype=rdt)
                for a in dip_norm
            )
            dip_c = tuple(
                (dip_ord[2 * ax] + 1j * dip_ord[2 * ax + 1]).astype(cdt)
                for ax in range(self._dim)
            )
        else:
            dip_ord = tuple(np.empty(1, dtype=rdt) for _ in range(2 * self._dim))
            dip_c = None
        n_tgt = self._n_tgt
        grads = tuple(
            np.zeros(n_tgt, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
            for _ in range(2 * self._dim)
        )
        return {
            "has_chg": has_chg, "chg_ord": chg_ord, "cr": cr_ord, "ci": ci_ord,
            "has_dip": has_dip, "dip_ord": dip_ord, "dip_c": dip_c,
            "pot_r": np.zeros(n_tgt, dtype=rdt), "pot_i": np.zeros(n_tgt, dtype=rdt),
            "grads": grads,
        }

    def _finalize_outputs(
        self, pot_r: np.ndarray, pot_i: np.ndarray,
        grads: tuple[np.ndarray, ...], pg: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Apply normalization and scatter results back to original target order."""
        cdt, alpha = self._cdt, self._alpha
        pot_out = np.empty(self._n_tgt, dtype=cdt)
        pot_out[self._tgt_perm] = ((pot_r + 1j * pot_i) * alpha).astype(cdt)
        if pg != 2:
            return pot_out, None
        grad_out = np.empty((self._dim, self._n_tgt), dtype=cdt)
        for ax in range(self._dim):
            grad_out[ax, self._tgt_perm] = (
                (grads[2 * ax] + 1j * grads[2 * ax + 1]) * alpha
            ).astype(cdt)
        return pot_out, grad_out

    def _assemble_timings(
        self, *, near_s: float, far_s: float,
        stage_times: tuple[float, float, float, float, float, float, float],
        eval_s: float,
    ) -> dict[str, float]:
        """Assemble standard stage timing dictionary."""
        p2m_s, up_s, m2l_s, dn_s, l2p_s, l3_s, l4_s = stage_times
        return {
            "tree_s": self._tree_s, "setup_s": self._setup_s,
            "near_s": near_s, "far_s": far_s, "p2m_s": p2m_s,
            "upward_s": up_s, "m2l_s": m2l_s, "downward_s": dn_s,
            "l2p_s": l2p_s, "list3_s": l3_s, "list4_s": l4_s,
            "eval_s": eval_s, "total_s": self._tree_s + self._setup_s + eval_s,
        }

    def _assemble_stats(
        self, *, low_lvls: list[int], high_lvls: list[int],
        level_orders: dict[int, int], level_sig_sizes: dict[int, int],
        peak_far_bytes: int, include_near_field: bool = True,
    ) -> dict[str, Any]:
        """Assemble standard diagnostic stats dictionary."""
        return {
            "n_src": self._n_src, "n_tgt": self._n_tgt,
            "n_boxes": self._n_boxes, "n_leaves": self._n_leaves,
            "max_level": self._max_level, "ncrit": self._ncrit,
            "n_low_levels": len(low_lvls), "n_high_levels": len(high_lvls),
            "crossover_level": max(high_lvls) if high_lvls else None,
            "backend": self._backend, "dtype": str(self._cdt),
            "num_threads": self._num_threads, "level_orders": level_orders,
            "level_sig_sizes": level_sig_sizes, "peak_far_bytes": peak_far_bytes,
            "include_near_field": bool(include_near_field),
        }

    def _empty_eval_result(
        self, result_cls: Any, pg: int, t0: float, *,
        include_near_field: bool = True,
    ) -> Any:
        """Return empty-input result container with zeroed arrays and metadata."""
        return result_cls(
            potential=np.zeros(self._n_tgt, dtype=self._cdt),
            grad=(
                np.zeros((self._dim, self._n_tgt), dtype=self._cdt)
                if pg == 2
                else None
            ),
            timings=self._assemble_timings(
                near_s=0.0, far_s=0.0,
                stage_times=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                eval_s=time.perf_counter() - t0,
            ),
            stats=self._assemble_stats(
                low_lvls=[], high_lvls=[], level_orders={},
                level_sig_sizes={}, peak_far_bytes=0,
                include_near_field=include_near_field,
            ),
        )

    def _bind_tree_common(
        self, s_coords: tuple[np.ndarray, ...], t_coords: tuple[np.ndarray, ...],
        center: tuple[float, ...], root_side: float, *,
        key_style: Literal["wh2d", "wh3d"],
    ) -> dict[str, Any]:
        """Build adaptive tree and bind shared 2D/3D tree attributes."""
        td = build_adaptive_tree_pair_dict(
            self._dim, s_coords, t_coords, same_src_tgt=self._same_src_tgt,
            root_center=center, root_side=root_side, ncrit=self._ncrit,
            max_level=self._config.max_level,
            use_native_c=bool(self._config.use_native_c), key_style=key_style,
        )
        rdt = self._rdt
        self._n_boxes = int(td["n_boxes"])
        self._max_level = int(td["max_level"])
        self._parent, self._level = td["parent"], td["level"]
        self._children, self._is_leaf = td["children"], td["is_leaf"]
        self._n_leaves = int(td.get("n_leaves", np.sum(self._is_leaf)))
        self._src_start, self._src_end = td["src_start"], td["src_end"]
        self._tgt_start, self._tgt_end = td["tgt_start"], td["tgt_end"]
        self._src_perm, self._tgt_perm = td["src_perm"], td["tgt_perm"]
        self._ix, self._iy = td["ix"], td["iy"]
        self._cx_f64 = cast_contiguous(td["cx"], _F64_DTYPE)
        self._cy_f64 = cast_contiguous(td["cy"], _F64_DTYPE)
        self._cx = cast_contiguous(self._cx_f64, rdt)
        self._cy = cast_contiguous(self._cy_f64, rdt)
        self._sx_ord = cast_contiguous(s_coords[0][self._src_perm], rdt)
        self._sy_ord = cast_contiguous(s_coords[1][self._src_perm], rdt)
        self._tx_ord = (
            self._sx_ord
            if self._same_src_tgt
            else cast_contiguous(t_coords[0][self._tgt_perm], rdt)
        )
        self._ty_ord = (
            self._sy_ord
            if self._same_src_tgt
            else cast_contiguous(t_coords[1][self._tgt_perm], rdt)
        )
        if self._dim == 3:
            self._iz = td["iz"]
            self._cz_f64 = cast_contiguous(td["cz"], _F64_DTYPE)
            self._cz = cast_contiguous(self._cz_f64, rdt)
            self._sz_ord = cast_contiguous(s_coords[2][self._src_perm], rdt)
            self._tz_ord = (
                self._sz_ord
                if self._same_src_tgt
                else cast_contiguous(t_coords[2][self._tgt_perm], rdt)
            )
        return td

    def _evaluate_common(
        self, charges: np.ndarray | None, dipstr: np.ndarray | None,
        dipvec: np.ndarray | None, dipoles: np.ndarray | None, pg: int, *,
        include_near_field: bool | None = None,
        result_cls: Any,
        run_near: Callable[[Any, dict[str, Any], float, float], None],
        run_far: Callable[
            [Any, dict[str, Any], float, float, int, bool], tuple[Any, ...]
        ],
        level_orders: Callable[[], dict[int, int]],
        level_sig_sizes: Callable[[], dict[int, int]],
    ) -> Any:
        """Shared locked 2D/3D FMM evaluation orchestration template."""
        from volumential.fmm._wideband_core._runtime import apply_num_threads

        if include_near_field is not None and not isinstance(
            include_near_field, bool
        ):
            raise ValueError(
                "include_near_field must be a bool or None, "
                f"got {include_near_field!r}"
            )
        cfg_near = bool(getattr(self._config, "include_near_field", True))
        use_near = cfg_near if include_near_field is None else include_near_field
        if use_near and not cfg_near:
            raise ValueError(
                "Cannot evaluate with include_near_field=True when the solver "
                "was configured with include_near_field=False; construct the "
                "solver with include_near_field=True."
            )

        t_start = time.perf_counter()
        bufs = self._prepare_eval_buffers(charges, dipstr, dipvec, dipoles, pg)
        if self._n_tgt == 0 or self._n_src == 0:
            return self._empty_eval_result(
                result_cls, pg, t_start, include_near_field=use_near
            )
        with self._eval_lock:
            lib = self._lib
            if lib is None:
                raise RuntimeError(
                    f"Compiled Loopty {self._dim}D wideband StageBundle unavailable."
                )
            nt = self._num_threads if self._config.use_native_c else 1
            par_flag = self._config.use_native_c and (nt != 1)
            apply_num_threads(nt)
            kr, ki = self._k.real, self._k.imag
            if use_near:
                t0 = time.perf_counter()
                run_near(lib, bufs, kr, ki)
                near_s = time.perf_counter() - t0
            else:
                near_s = 0.0
            t_far0 = time.perf_counter()
            if self._max_level >= 2:
                *stage_t, peak_bytes = run_far(lib, bufs, kr, ki, nt, par_flag)
            else:
                stage_t, peak_bytes = [0.0] * 7, 0
            far_s = time.perf_counter() - t_far0

        pot_out, grad_out = self._finalize_outputs(
            bufs["pot_r"], bufs["pot_i"], bufs["grads"], pg
        )
        ops = getattr(self, "_level_ops", {})
        low_lvls = [ell for ell, op in ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in ops.items() if op.is_high]
        return result_cls(
            potential=pot_out, grad=grad_out,
            timings=self._assemble_timings(
                near_s=near_s, far_s=far_s,
                stage_times=tuple(stage_t),  # type: ignore[arg-type]
                eval_s=time.perf_counter() - t_start,
            ),
            stats=self._assemble_stats(
                low_lvls=low_lvls, high_lvls=high_lvls,
                level_orders=level_orders(), level_sig_sizes=level_sig_sizes(),
                peak_far_bytes=peak_bytes, include_near_field=use_near,
            ),
        )
