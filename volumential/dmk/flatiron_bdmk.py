# SPDX-License-Identifier: MIT
"""Typed ``@loopty.foreign`` FFI bridge to Flatiron Institute's ``BoxDMK``."""

from __future__ import annotations

import inspect
import itertools
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import to_host
from volumential.dmk._flatiron_bdmk_probe import (
    _PROBE_DLOPEN_C_SOURCE,  # noqa: F401
    _get_symbol_probe_compiled,  # noqa: F401
    _probe_shared_library_symbol,
)
from volumential.dmk.kernels import LaplaceDMKKernel, YukawaDMKKernel
from volumential.dmk.solver import _build_leaf_gather_indices


if TYPE_CHECKING:
    import loopty
    import loopty.backends.foreign_ffi

    import pyopencl as cl
    import pyopencl.array

BDMK_KERNEL_IDS: dict[str, int] = {"yukawa": 0, "laplace": 1, "sqrt_laplace": 2}
BDMK_SUMPY_SCALES: dict[tuple[str, int], float] = {
    ("yukawa", 2): 1.0 / (2.0 * math.pi), ("yukawa", 3): 1.0 / (4.0 * math.pi),
    ("laplace", 2): -1.0 / (2.0 * math.pi), ("laplace", 3): 1.0 / (4.0 * math.pi),
    ("sqrt_laplace", 2): 1.0, ("sqrt_laplace", 3): 1.0,
}
_BDMK_ALIASES = {
    "yukawa": "yukawa", "laplace": "laplace",
    "sqrtlaplace": "sqrt_laplace", "sqrt_laplace": "sqrt_laplace",
}
_F_ARRAYS = (
    "centers", "fvals", "pot", "grad", "hess", "targs", "pote", "grade", "hesse",
)
_WRITES = ("pot", "grad", "hess", "pote", "grade", "hesse", "tottimeinfo")
_I32_SCALARS = frozenset({
    "nd", "ndim", "ikernel", "ipoly", "norder", "npbox", "nboxes", "nlevels",
    "ltree", "ifpgh", "ntarg", "ifpghtarg",
})
_F64_SCALARS = frozenset({"eps", "beta"})
_PARAM_ORDER = (
    "nd", "ndim", "eps", "ikernel", "beta", "ipoly", "norder", "npbox", "nboxes",
    "nlevels", "ltree", "itree", "iptr", "centers", "boxsize", "fvals", "ifpgh",
    "pot", "grad", "hess", "ntarg", "targs", "ifpghtarg", "pote", "grade", "hesse",
    "tottimeinfo",
)


def _require_pyopencl_array() -> Any:
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def build_boxdmk_foreign_spec(
    library: str | os.PathLike[str] | None = None, *,
    symbol: str = "boxdmk_bdmk", abi: Literal["c", "fortran"] = "c",
) -> loopty.ForeignFunc:
    """Build the declarative ``@loopty.foreign`` contract for ``boxdmk_bdmk``."""
    from loopty import Arr, Fin, Real, dims, foreign
    from loopty.ir.lir import I32

    if abi not in ("c", "fortran"):
        raise ValueError(
            f"Unsupported BoxDMK ABI {abi!r}; expected 'c' or 'fortran'"
        )
    is_f = abi == "fortran"
    (
        d_nd, d_ndim, d_npb, d_nb, d_nlev, d_lt, d_ntb, d_gnp, d_gnb,
        d_nh, d_hnp, d_hnb, d_pnt, d_gnt, d_hnt,
    ) = dims(
        "nd ndim npbox nboxes nlevels ltree s_ntarg_buf s_grad_np s_grad_nb "
        "s_nhess s_hess_np s_hess_nb s_pote_nt s_grade_nt s_hesse_nt"
    )
    i32_t = I32 if is_f else Arr[Fin[1], I32]  # type: ignore[valid-type]
    f64_t = Real if is_f else Arr[Fin[1], Real]  # type: ignore[valid-type]
    bsize_d = Fin[d_nlev + 1] if is_f else Fin[d_nlev]
    anns: dict[str, Any] = {
        **dict.fromkeys(_I32_SCALARS, i32_t),
        **dict.fromkeys(_F64_SCALARS, f64_t),
        "itree": Arr[Fin[d_lt], I32], "iptr": Arr[Fin[8], I32],  # type: ignore[valid-type]
        "centers": Arr[Fin[d_ndim], Fin[d_nb], Real],
        "boxsize": Arr[bsize_d, Real],
        "fvals": Arr[Fin[d_nd], Fin[d_npb], Fin[d_nb], Real],
        "pot": Arr[Fin[d_nd], Fin[d_npb], Fin[d_nb], Real],
        "grad": Arr[Fin[d_nd], Fin[d_ndim], Fin[d_gnp], Fin[d_gnb], Real],
        "hess": Arr[Fin[d_nd], Fin[d_nh], Fin[d_hnp], Fin[d_hnb], Real],
        "targs": Arr[Fin[d_ndim], Fin[d_ntb], Real],
        "pote": Arr[Fin[d_nd], Fin[d_pnt], Real],
        "grade": Arr[Fin[d_nd], Fin[d_ndim], Fin[d_gnt], Real],
        "hesse": Arr[Fin[d_nd], Fin[d_nh], Fin[d_hnt], Real],
        "tottimeinfo": Arr[Fin[20], Real],
        "return": None,
    }
    reads = (
        ("itree", "iptr", "centers", "boxsize", "fvals", "targs")
        if is_f else tuple(p for p in _PARAM_ORDER if p not in _WRITES)
    )
    fn_name = "boxdmk_bdmk_fortran" if is_f else "boxdmk_bdmk"

    def _stub(*_a: Any, **_kw: Any) -> None:
        return None

    _stub.__name__ = fn_name
    _stub.__annotations__ = anns
    _stub.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(
                p, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=anns[p]
            )
            for p in _PARAM_ORDER
        ],
        return_annotation=None,
    )
    kw: dict[str, Any] = {
        "symbol": symbol,
        "library": Path(os.fspath(library)) if library is not None else None,
        "abi": abi, "reads": reads, "writes": _WRITES,
        "thread_safe": False, "pure": False,
    }
    if not is_f:
        kw["layout"] = dict.fromkeys(_F_ARRAYS, "F")
    return foreign(**kw)(_stub)


@dataclass(frozen=True)
class BoxDMKForeignLibrary:
    """Loaded Flatiron ``BoxDMK`` library compiled via ``@loopty.foreign``."""

    library_path: str
    symbol: str
    spec: loopty.ForeignFunc
    compiled: loopty.backends.foreign_ffi.CompiledForeignFunc

    @property
    def boxdmk_bdmk(self) -> loopty.backends.foreign_ffi.CompiledForeignFunc:
        """Compiled ``@loopty.foreign`` callable for ``boxdmk_bdmk``."""
        return self.compiled

    @property
    def evidence(self) -> tuple[str, ...]:
        """Honest Loopty provenance tuple (``("external-ffi-unverified",)``)."""
        return self.compiled.evidence

    def _prepare_kwargs(self, **kw: Any) -> dict[str, Any]:
        """Validate scalar-vs-buffer shapes and pack ABI-exact kwargs."""
        nd, ndim, npb, nb = (
            int(kw["nd"]), int(kw["ndim"]), int(kw["npbox"]), int(kw["nboxes"])
        )
        nlev, lt, ifpgh, nt, ifpt = (
            int(kw["nlevels"]), int(kw["ltree"]), int(kw["ifpgh"]),
            int(kw["ntarg"]), int(kw["ifpghtarg"]),
        )
        nh = ndim * (ndim + 1) // 2
        checks = (
            ("itree", (lt,), True), ("boxsize", (nlev + 1,), True),
            ("centers", (ndim, nb), True), ("fvals", (nd, npb, nb), True),
            ("pot", (nd, npb, nb), True),
            ("grad", (nd, ndim, npb, nb), ifpgh >= 2),
            ("hess", (nd, nh, npb, nb), ifpgh >= 3),
            ("pote", (nd, nt), nt > 0 and ifpt >= 1),
            ("grade", (nd, ndim, nt), nt > 0 and ifpt >= 2),
            ("hesse", (nd, nh, nt), nt > 0 and ifpt >= 3),
        )
        for nm, exp, active in checks:
            if active and kw[nm].shape != exp:
                raise ValueError(f"{nm} shape {kw[nm].shape} != {exp}")
        if nt > 0 and kw["targs"].shape[1:] != (nt,):
            raise ValueError(
                f"targs trailing extent {kw['targs'].shape[1:]} != {(nt,)}"
            )
        is_f = self.spec.abi == "fortran"
        out: dict[str, Any] = {}
        for p in _PARAM_ORDER:
            v = kw[p]
            if p in _I32_SCALARS:
                out[p] = int(v) if is_f else np.array([int(v)], dtype=np.int32)
            elif p in _F64_SCALARS:
                out[p] = float(v) if is_f else np.array([float(v)], dtype=np.float64)
            else:
                out[p] = v
        return out

    def call(self, **kwargs: Any) -> dict[str, np.ndarray]:
        """Invoke ``boxdmk_bdmk`` through Loopty's checked ``CallPlan``."""
        return self.compiled(**self._prepare_kwargs(**kwargs))

    def bind(self, **kwargs: Any) -> loopty.backends.foreign_ffi.BoundForeignCall:
        """Bind buffers once and return a reusable Loopty ``BoundForeignCall``."""
        return self.compiled.bind(**self._prepare_kwargs(**kwargs))

    def __call__(self, **kwargs: Any) -> dict[str, np.ndarray]:
        """Alias for :meth:`call`."""
        return self.call(**kwargs)


def _normalize_bdmk_kernel(
    kernel: Any, dim: int | None, lam: float | None
) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, str):
        name = _BDMK_ALIASES.get(kernel.strip().lower().replace("-", "_"), "")
        if not name:
            raise ValueError(
                f"Unsupported BoxDMK kernel {kernel!r}; expected 'laplace', "
                "'yukawa', or 'sqrt_laplace'."
            )
        if dim is None:
            raise ValueError("dim must be provided when kernel is given as a string")
        k_dim, lam_in = int(dim), lam
    elif isinstance(kernel, (LaplaceDMKKernel, LaplaceKernel)):
        name, k_dim, lam_in = "laplace", int(kernel.dim), None
    elif isinstance(kernel, (YukawaDMKKernel, YukawaKernel)):
        name, k_dim = "yukawa", int(kernel.dim)
        lam_in = (
            float(kernel.lam)
            if (isinstance(kernel, YukawaDMKKernel) and lam is None) else lam
        )
    else:
        raise ValueError(
            f"Unsupported BoxDMK kernel {kernel!r}; expected 'laplace', 'yukawa', "
            "'sqrt_laplace', or a matching DMK/Sumpy kernel."
        )
    if not isinstance(kernel, str) and dim is not None and int(dim) != k_dim:
        raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
    if k_dim not in (2, 3):
        raise ValueError(f"BoxDMK supports dim in (2, 3), got {k_dim}")
    if name == "yukawa":
        if lam_in is None or not math.isfinite(float(lam_in)) or float(lam_in) <= 0:
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return name, k_dim, float(lam_in)
    return name, k_dim, None


def load_boxdmk_library(
    lib_path: str | os.PathLike[str] | None = None, *,
    symbol: str = "boxdmk_bdmk", abi: Literal["c", "fortran"] = "c",
) -> BoxDMKForeignLibrary:
    """Discover ``libboxdmk`` and bind ``boxdmk_bdmk`` via ``@loopty.foreign``."""
    from loopty.backends.foreign_ffi import compile_foreign_func

    sfx = ".dylib" if sys.platform == "darwin" else ".so"
    raw = (
        os.fspath(lib_path) if lib_path is not None
        else (os.environ.get("BOXDMK_LIB") or os.environ.get("BDMK_LIB"))
    )
    cands = (
        ([raw] + ([] if raw.endswith(sfx) else [raw + sfx])) if raw
        else [f"libboxdmk{sfx}", "libboxdmk"]
    )
    exp_sym = build_boxdmk_foreign_spec(symbol=symbol, abi=abi).c_symbol
    errs: list[str] = []
    resolved: str | None = None
    for cand in cands:
        st, msg = _probe_shared_library_symbol(cand, exp_sym)
        if st == 0:
            resolved = cand
            break
        if st == 2:
            raise ImportError(
                f"Loaded BoxDMK library {cand!r} does not export symbol "
                f"{exp_sym!r} ({msg}). Rebuild Flatiron BoxDMK with bdmk_c_api.f90."
            )
        errs.append(f"{cand}: {msg}")
    if resolved is None:
        raise ImportError(
            "Flatiron BoxDMK backend requires 'libboxdmk' "
            "(https://github.com/flatironinstitute/BoxDMK; "
            f"tried: {'; '.join(errs)}). Set BOXDMK_LIB or pass `backend`."
        )
    spec = build_boxdmk_foreign_spec(resolved, symbol=symbol, abi=abi)
    return BoxDMKForeignLibrary(
        resolved, spec.c_symbol, spec, compile_foreign_func(spec, cache=True)
    )


@dataclass(frozen=True)
class BDMKTreeLayout:
    """Flatiron ``BoxDMK`` 1-based Fortran tree structure and node-order maps."""

    ndim: int
    q_order: int
    npbox: int
    nboxes: int
    nlevels: int
    ltree: int
    itree: np.ndarray
    iptr: np.ndarray
    centers: np.ndarray
    boxsize: np.ndarray
    root_center: np.ndarray
    root_extent: float
    boxtree_to_bdmk: np.ndarray
    bdmk_to_boxtree: np.ndarray
    leaf_bdmk_boxes: np.ndarray
    leaf_f_gather_idx: np.ndarray
    user_source_ids: np.ndarray
    sorted_target_ids: np.ndarray
    n_pts: int


def boxtree_to_bdmk_tree(
    queue: cl.CommandQueue, tree: Any, q_order: int | None = None
) -> BDMKTreeLayout:
    """Convert a Volumential :class:`boxtree.Tree` into a :class:`BDMKTreeLayout`."""
    ndim, nboxes = int(tree.dimensions), int(tree.nboxes)
    if ndim not in (2, 3):
        raise ValueError(f"Flatiron BoxDMK supports dim in (2, 3), got {ndim}")
    if nboxes < 1:
        raise ValueError("tree must contain at least one box")
    b_lev = to_host(queue, tree.box_levels).astype(np.int64)
    b_ctr = to_host(queue, tree.box_centers).astype(np.float64)
    b_cid = to_host(queue, tree.box_child_ids).astype(np.int64)
    b_pid = to_host(queue, tree.box_parent_ids).astype(np.int64)
    b_sst = to_host(queue, tree.box_source_starts).astype(np.int64)
    b_scn = to_host(queue, tree.box_source_counts_nonchild).astype(np.int64)
    r_ext, nlevels = float(tree.root_extent), int(np.max(b_lev))
    roots = np.flatnonzero(b_lev == 0)
    if roots.size != 1:
        raise ValueError(f"Expected 1 level-0 root box, found {roots.size}")
    r_ctr = np.ascontiguousarray(b_ctr[:, int(roots[0])], np.float64)

    lev_lists: list[np.ndarray] = []
    laddr = np.empty((2, nlevels + 1), dtype=np.int32, order="F")
    cur = 0
    for lv in range(nlevels + 1):
        ids = np.flatnonzero(b_lev == lv).astype(np.int64)
        lev_lists.append(ids)
        cnt = int(ids.size)
        laddr[:, lv] = (cur + 1, cur + cnt) if cnt else (1, 0)
        cur += cnt
    b2bt = np.ascontiguousarray(np.concatenate(lev_lists), np.int64)
    bt2b = np.empty(nboxes, dtype=np.int64)
    bt2b[b2bt] = np.arange(nboxes, dtype=np.int64)
    centers = np.asfortranarray(b_ctr[:, b2bt] - r_ctr[:, None], np.float64)
    boxsize = np.ascontiguousarray(
        [r_ext * (0.5**lv) for lv in range(nlevels + 1)], np.float64
    )
    mc, mnb = 1 << ndim, 3**ndim
    segs = (2 * (nlevels + 1), nboxes, nboxes, nboxes, mc * nboxes, nboxes,
            mnb * nboxes)
    iptr = np.empty(8, dtype=np.int32)
    iptr[0], iptr[1:] = 1, 1 + np.cumsum(segs, dtype=np.int32)
    ltree = int(iptr[7] - 1)

    ilevel = b_lev[b2bt].astype(np.int32)
    iparent = np.full(nboxes, -1, np.int32)
    nchild = np.zeros(nboxes, np.int32)
    ichild = np.full((mc, nboxes), -1, dtype=np.int32, order="F")
    for b in range(nboxes):
        bt = int(b2bt[b])
        if ilevel[b] > 0:
            iparent[b] = int(bt2b[int(b_pid[bt])]) + 1
        valid = b_cid[:, bt][b_cid[:, bt] != 0]
        nchild[b] = int(valid.size)
        pc = b_ctr[:, bt]
        for ch in valid.tolist():
            slot = sum((1 << d) for d in range(ndim) if b_ctr[d, ch] > pc[d])
            ichild[slot, b] = int(bt2b[ch]) + 1

    ncoll = np.zeros(nboxes, np.int32)
    coll = np.full((mnb, nboxes), -1, dtype=np.int32, order="F")
    r_min = np.full(ndim, -0.5 * r_ext, np.float64)
    offs = list(itertools.product((-1, 0, 1), repeat=ndim))
    for lv in range(nlevels + 1):
        b0, b1 = int(laddr[0, lv]) - 1, int(laddr[1, lv])
        if b1 <= b0:
            continue
        gi = np.rint(
            (centers[:, b0:b1] - r_min[:, None]) / float(boxsize[lv]) - 0.5
        ).astype(np.int64)
        coords = [tuple(gi[:, i].tolist()) for i in range(b1 - b0)]
        lut = {g: b0 + i for i, g in enumerate(coords)}
        for i, g in enumerate(coords):
            b, ci = b0 + i, 0
            for dg in offs:
                nb_b = lut.get(tuple(a + d for a, d in zip(g, dg, strict=True)))
                if nb_b is not None:
                    coll[ci, b] = nb_b + 1
                    ci += 1
            ncoll[b] = ci

    itree = np.ascontiguousarray(
        np.concatenate([
            laddr.ravel("F"), ilevel, iparent, nchild,
            ichild.ravel("F"), ncoll, coll.ravel("F"),
        ]),
        dtype=np.int32,
    )
    leaves = np.flatnonzero(nchild == 0).astype(np.int64)
    if leaves.size == 0:
        raise ValueError("tree has no leaf boxes")
    tsrc = np.ascontiguousarray(np.stack(
        [to_host(queue, tree.sources[a]).astype(np.float64) for a in range(ndim)], 0
    ))
    n_pts = int(tsrc.shape[1])
    if q_order is None:
        nq0 = int(b_scn[int(b2bt[leaves[0]])])
        qi = round(nq0 ** (1.0 / ndim))
        if qi**ndim != nq0:
            raise ValueError(
                f"leaf count {nq0} is not a {ndim}D power; pass q_order"
            )
    else:
        qi = int(q_order)
    if qi < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    gidx = _build_leaf_gather_indices(
        tsrc, b2bt[leaves], b_ctr, b_lev, b_sst, b_scn, r_ext,
        np.ascontiguousarray(leggauss(qi)[0], np.float64),
        order="F", check_unique=True,
    )
    u_raw = getattr(tree, "user_source_ids", None)
    uids = (
        to_host(queue, u_raw).astype(np.int64) if u_raw is not None
        else np.arange(n_pts, dtype=np.int64)
    )
    sids = np.empty(n_pts, dtype=np.int64)
    sids[uids] = np.arange(n_pts, dtype=np.int64)
    return BDMKTreeLayout(
        ndim, qi, qi**ndim, nboxes, nlevels, ltree, itree,
        np.ascontiguousarray(iptr, np.int32), centers, boxsize, r_ctr, r_ext,
        bt2b, b2bt, leaves, np.ascontiguousarray(gidx, np.int64), uids, sids, n_pts,
    )


@dataclass(frozen=True)
class BDMKResult:
    """Structured output returned by :meth:`FlatironBoxDMKSolver.evaluate_full`."""

    pot: np.ndarray | pyopencl.array.Array
    grad: np.ndarray | pyopencl.array.Array | None = None
    hess: np.ndarray | pyopencl.array.Array | None = None
    pote: np.ndarray | pyopencl.array.Array | None = None
    grade: np.ndarray | pyopencl.array.Array | None = None
    hesse: np.ndarray | pyopencl.array.Array | None = None
    timeinfo: np.ndarray | None = None


class FlatironBoxDMKSolver:
    """Table-free volume-potential solver backed by Flatiron ``BoxDMK``."""

    def __init__(
        self, queue: cl.CommandQueue, tree: Any, kernel: Any, *,
        q_order: int | None = None, eps: float = 1e-9, lam: float | None = None,
        ipoly: int = 0, backend: Callable[..., Any] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        backend_scale: float | str = "auto",
    ) -> None:
        idim = int(tree.dimensions)
        kname, kdim, lval = _normalize_bdmk_kernel(kernel, idim, lam)
        if kdim != idim:
            raise ValueError(f"kernel dim ({kdim}) != tree.dimensions ({idim})")
        ev = float(eps)
        if not math.isfinite(ev) or ev < 8e-13 or ev >= 1.0:
            raise ValueError(f"BoxDMK eps must be in [8e-13, 1.0), got {eps!r}")
        if int(ipoly) != 0:
            raise ValueError(
                f"FlatironBoxDMKSolver only supports ipoly=0, got {ipoly!r}"
            )
        self.queue, self.tree, self.dim = queue, tree, kdim
        self.kernel_name, self.ikernel = kname, BDMK_KERNEL_IDS[kname]
        self.lam, self.eps, self.ipoly = lval, ev, 0
        if backend_scale == "auto":
            self.backend_scale = float(BDMK_SUMPY_SCALES[(kname, kdim)])
        elif isinstance(backend_scale, (int, float, np.number)):
            self.backend_scale = float(backend_scale)
        else:
            raise ValueError(f"invalid backend_scale={backend_scale!r}")
        self.layout = boxtree_to_bdmk_tree(queue, tree, q_order=q_order)
        self.q_order, self.n_pts = self.layout.q_order, self.layout.n_pts
        self._backend_callable = backend
        self._lib = None if backend is not None else load_boxdmk_library(lib_path)

    @property
    def evidence(self) -> tuple[str, ...]:
        """Loopty FFI provenance tuple when backed by a compiled foreign library."""
        return self._lib.evidence if self._lib is not None else ()

    def _wrap_out(
        self, arr: np.ndarray, *, return_device: bool
    ) -> np.ndarray | pyopencl.array.Array:
        ac = np.ascontiguousarray(arr, dtype=np.float64)
        if return_device:
            return _require_pyopencl_array().to_device(self.queue, ac)
        return ac

    def evaluate_full(
        self, density: np.ndarray | pyopencl.array.Array, *, ifpgh: int = 1,
        targets: np.ndarray | pyopencl.array.Array | None = None,
        ifpghtarg: int = 0, in_tree_order: bool = False, return_device: bool = True,
    ) -> BDMKResult:
        """Evaluate volume potential, optional derivatives, and off-grid targets."""
        ig = int(ifpgh)
        if ig not in (1, 2, 3):
            raise ValueError(f"ifpgh must be 1, 2, or 3, got {ifpgh!r}")
        lo = self.layout
        raw_d = to_host(self.queue, density)
        if np.iscomplexobj(raw_d):
            raise ValueError(f"real-valued densities required, got {raw_d.dtype}")
        fh = raw_d.astype(np.float64, copy=False)
        if fh.ndim == 1 and fh.shape == (lo.n_pts,):
            single, f2 = True, fh[None, :]
        elif fh.ndim == 2 and fh.shape[1] == lo.n_pts and fh.shape[0] >= 1:
            single, f2 = False, fh
        else:
            raise ValueError(f"invalid density shape {fh.shape} for {lo.n_pts}")

        nd, ndim = int(f2.shape[0]), lo.ndim
        nh = ndim * (ndim + 1) // 2
        ft = f2 if in_tree_order else f2[:, lo.user_source_ids]
        fvals = np.zeros((nd, lo.npbox, lo.nboxes), dtype=np.float64, order="F")
        fvals[:, :, lo.leaf_bdmk_boxes] = ft[:, lo.leaf_f_gather_idx.T]

        nt, itg = 0, 0
        t_sh = np.zeros((ndim, 1), dtype=np.float64, order="F")
        if targets is not None:
            rt = to_host(self.queue, targets)
            if np.iscomplexobj(rt):
                raise ValueError(f"real-valued targets required, got {rt.dtype}")
            th = rt.astype(np.float64, copy=False)
            if th.ndim != 2 or th.shape[0] != ndim:
                raise ValueError(f"targets shape {th.shape} != ({ndim}, ntarg)")
            nt = int(th.shape[1])
            itg = 1 if int(ifpghtarg) == 0 else int(ifpghtarg)
            if itg not in (1, 2, 3):
                raise ValueError(f"ifpghtarg must be 0..3, got {ifpghtarg!r}")
            if nt > 0:
                t_sh = np.asfortranarray(th - lo.root_center[:, None], np.float64)
            else:
                itg = 0

        nig = max(ig, itg)
        def _fz(s: tuple[int, ...], d: tuple[int, ...], on: bool) -> np.ndarray:
            return np.zeros(s if on else d, dtype=np.float64, order="F")

        pot_r = np.zeros((nd, lo.npbox, lo.nboxes), dtype=np.float64, order="F")
        grd_r = _fz((nd, ndim, lo.npbox, lo.nboxes), (nd, ndim, 1, 1), nig >= 2)
        hes_r = _fz((nd, nh, lo.npbox, lo.nboxes), (nd, nh, 1, 1), nig >= 3)
        pte_r = _fz((nd, nt), (nd, 1), nt > 0 and itg >= 1)
        gre_r = _fz((nd, ndim, nt), (nd, ndim, 1), nt > 0 and itg >= 2)
        hse_r = _fz((nd, nh, nt), (nd, nh, 1), nt > 0 and itg >= 3)
        tinfo = np.zeros(20, dtype=np.float64)

        call_kw = {
            "nd": nd, "ndim": ndim, "eps": self.eps, "ikernel": self.ikernel,
            "beta": 0.0 if self.lam is None else float(self.lam),
            "ipoly": self.ipoly, "norder": lo.q_order, "npbox": lo.npbox,
            "nboxes": lo.nboxes, "nlevels": lo.nlevels, "ltree": lo.ltree,
            "itree": lo.itree, "iptr": lo.iptr, "centers": lo.centers,
            "boxsize": lo.boxsize, "fvals": fvals, "ifpgh": nig, "pot": pot_r,
            "grad": grd_r, "hess": hes_r, "ntarg": nt, "targs": t_sh,
            "ifpghtarg": itg, "pote": pte_r, "grade": gre_r, "hesse": hse_r,
            "tottimeinfo": tinfo,
        }
        if self._backend_callable is not None:
            self._backend_callable(**call_kw)
        else:
            assert self._lib is not None
            self._lib.call(**call_kw)

        sc, gt, lvs = self.backend_scale, lo.leaf_f_gather_idx.T, lo.leaf_bdmk_boxes
        def _sc_leaf(raw: np.ndarray, nc: int | None) -> Any:
            if nc is None:
                ta = np.empty((nd, lo.n_pts), np.float64)
                ta[:, gt] = sc * raw[:, :, lvs]
                fin = ta if in_tree_order else ta[:, lo.sorted_target_ids]
            else:
                ta = np.empty((nd, nc, lo.n_pts), np.float64)
                ta[:, :, gt] = sc * raw[:, :, :, lvs]
                fin = ta if in_tree_order else ta[:, :, lo.sorted_target_ids]
            return self._wrap_out(fin[0] if single else fin,
                                  return_device=return_device)

        def _wt(raw: np.ndarray, on: bool) -> Any:
            if not on:
                return None
            s = sc * raw
            return self._wrap_out(s[0] if single else s, return_device=return_device)

        return BDMKResult(
            pot=_sc_leaf(pot_r, None),
            grad=_sc_leaf(grd_r, ndim) if ig >= 2 else None,
            hess=_sc_leaf(hes_r, nh) if ig >= 3 else None,
            pote=_wt(pte_r, nt > 0 and itg >= 1),
            grade=_wt(gre_r, nt > 0 and itg >= 2),
            hesse=_wt(hse_r, nt > 0 and itg >= 3),
            timeinfo=tinfo,
        )

    def evaluate(
        self, density: np.ndarray | pyopencl.array.Array, *, ifpgh: int = 1,
        targets: np.ndarray | pyopencl.array.Array | None = None,
        ifpghtarg: int = 0, in_tree_order: bool = False, return_device: bool = True,
    ) -> np.ndarray | pyopencl.array.Array | BDMKResult:
        """Evaluate volume potential (returning ``pot`` or :class:`BDMKResult`)."""
        res = self.evaluate_full(
            density, ifpgh=ifpgh, targets=targets, ifpghtarg=ifpghtarg,
            in_tree_order=in_tree_order, return_device=return_device,
        )
        return res.pot if (int(ifpgh) == 1 and targets is None) else res


def make_flatiron_bdmk_solver(
    queue: cl.CommandQueue, tree: Any, kernel: Any, **kwargs: Any
) -> FlatironBoxDMKSolver:
    """Factory constructing a configured :class:`FlatironBoxDMKSolver`."""
    return FlatironBoxDMKSolver(queue, tree, kernel, **kwargs)


__all__ = [
    "BDMK_KERNEL_IDS", "BDMK_SUMPY_SCALES", "BDMKResult", "BDMKTreeLayout",
    "BoxDMKForeignLibrary", "FlatironBoxDMKSolver", "boxtree_to_bdmk_tree",
    "build_boxdmk_foreign_spec", "load_boxdmk_library", "make_flatiron_bdmk_solver",
]
