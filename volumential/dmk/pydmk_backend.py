# SPDX-License-Identifier: MIT
"""Optional Flatiron ``pydmk`` backend and benchmark reference for Volumential DMK.

Wraps Flatiron Institute's Dual-Space Multilevel Kernel-Splitting library
(``pydmk``: ``pdmk`` / ``bdmk``) — or an injectable compatible callable — in
two complementary modes:

1. **Point-particle DMK** (:class:`PyDMKParticleSolver`): evaluates punctured
   free-space particle sums for 2D/3D Laplace (``ikernel=1``), Yukawa
   (``ikernel=0``), and square-root Laplace (``ikernel=2``), providing a direct
   correctness and speed reference for Volumential's device-resident Loopy
   :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.
2. **Volume-potential List-1-corrected bridge** (:class:`PyDMKVolumeSolver` and
   :func:`make_pydmk_volume_solver`): evaluates ``pdmk`` on the :math:`q^d`
   Gauss--Legendre quadrature nodes and applies Volumential's fused
   ``(M_vol - M_pt_quad)`` Loopy canonical-orbit List 1 correction
   (:class:`~volumential.tables.list1.FusedPointQuadList1Correction`).
3. **Comparison & benchmark helper** (:func:`compare_with_pydmk`): measures
   median wall time and relative :math:`L_2` / :math:`L_\\infty` agreement
   between Volumential's Loopy DMK solver and ``pydmk``.
"""

from __future__ import annotations

import inspect
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.special import k0

import pyopencl as cl
import pyopencl.array as cla

from volumential.dmk.kernels import LaplaceDMKKernel, YukawaDMKKernel
from volumential.tables.list1 import FusedPointQuadList1Correction
from volumential.tables.table import (
    _extract_table_kernel_provenance,
    _normalize_table_list,
)

#: Standard Flatiron DMK ``ikernel`` integer identifiers.
PYDMK_KERNEL_IDS: dict[str, int] = {
    "yukawa": 0,
    "laplace": 1,
    "sqrt_laplace": 2,
}


def _to_host(ary: Any, queue: cl.CommandQueue | None) -> np.ndarray:
    if isinstance(ary, cla.Array):
        return np.asarray(ary.get(queue) if queue is not None else ary.get())
    return np.asarray(ary)


def _normalize_pydmk_kernel(
    kernel: Any, dim: int | None, lam: float | None
) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, LaplaceDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim, None
    if isinstance(kernel, YukawaDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_val = float(kernel.lam) if lam is None else float(lam)
        return "yukawa", k_dim, lam_val
    if isinstance(kernel, LaplaceKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim, None
    if isinstance(kernel, YukawaKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        if lam is None or float(lam) <= 0.0:
            raise ValueError("lam must be positive for Yukawa kernels")
        return "yukawa", k_dim, float(lam)
    if isinstance(kernel, str):
        raw = kernel.strip().lower().replace("-", "_")
        aliases = {
            "sqrtlaplace": "sqrt_laplace",
            "sqrt_laplace": "sqrt_laplace",
            "laplace": "laplace",
            "yukawa": "yukawa",
        }
        if raw not in aliases:
            raise ValueError(
                f"Unsupported pydmk kernel {kernel!r}; expected 'laplace', "
                "'yukawa', or 'sqrt_laplace'."
            )
        if dim is None:
            raise ValueError("dim must be provided when kernel is given as a string")
        k_dim = int(dim)
        if k_dim not in (2, 3):
            raise ValueError(f"pydmk supports dim in (2, 3), got {k_dim}")
        name = aliases[raw]
        if name == "yukawa":
            if lam is None or not math.isfinite(float(lam)) or float(lam) <= 0.0:
                raise ValueError("lam must be finite and positive for Yukawa kernels")
            return name, k_dim, float(lam)
        return name, k_dim, None
    raise ValueError(
        f"Unsupported pydmk kernel {kernel!r}; expected 'laplace', 'yukawa', "
        "'sqrt_laplace', or a matching DMK/Sumpy kernel."
    )


def _eval_pydmk_green(
    kernel_name: str, dim: int, dx: np.ndarray, *, lam: float | None = None
) -> np.ndarray:
    """Evaluate Volumential's physical free-space Green's function on ``dx (dim, M)``."""
    r = np.sqrt(np.sum(dx * dx, axis=0))
    if kernel_name == "laplace":
        if dim == 2:
            return (-0.5 / math.pi) * np.log(r)
        return (0.25 / math.pi) / r
    if kernel_name == "yukawa":
        assert lam is not None
        if dim == 2:
            return (0.5 / math.pi) * k0(lam * r)
        return np.exp(-lam * r) / (4.0 * math.pi * r)
    if kernel_name == "sqrt_laplace":
        if dim == 2:
            return (0.5 / math.pi) / r
        return (0.5 / (math.pi * math.pi)) / (r * r)
    raise ValueError(f"Unsupported pydmk kernel {kernel_name!r}")


def _load_pydmk_routine(fn_name: str = "pdmk") -> Callable[..., Any]:
    """Import ``pdmk`` or ``bdmk`` from optional ``pydmk`` (or ``dmk``) package."""
    for mod_name in ("pydmk", "dmk"):
        try:
            mod = __import__(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, fn_name, None)
        if fn is not None:
            return fn
    raise ImportError(
        f"PyDMK backend requires the optional Flatiron DMK Python bindings "
        f"('dmk' or 'pydmk', exposing {fn_name!r}). Install Flatiron's DMK "
        "Python bindings from source (https://github.com/flatironinstitute/dmk) "
        "or pass a custom `backend` callable."
    )


def _is_official_dmk_pdmk(fn: Callable[..., Any]) -> bool:
    """Return ``True`` when *fn* uses Flatiron ``dmk`` 1.0.0's 10-argument signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        mod = sys.modules.get(getattr(fn, "__module__", ""))
        return mod is not None and (
            hasattr(mod, "PDMKParams") or hasattr(mod, "pdmk_params")
        )
    params = list(sig.parameters.values())
    if len(params) >= 10:
        names = [p.name for p in params[:4]]
        if names[:2] == ["comm", "params"] or names[:4] == [
            "comm",
            "params",
            "n_src",
            "r_src",
        ]:
            return True
    return False


def _build_official_dmk_params(
    fn: Callable[..., Any],
    *,
    dim: int,
    ikernel: int,
    eps: float,
    lam: float | None,
    iperiod: int,
) -> Any:
    """Build an initialized Flatiron ``dmk`` 1.0.0 ``PdmkParams`` object."""
    mod = sys.modules.get(getattr(fn, "__module__", "")) or sys.modules.get("dmk")
    init_default = getattr(mod, "pdmk_init_default_params", None) if mod is not None else None
    params_cls = None
    if mod is not None:
        params_cls = (
            getattr(mod, "PdmkParams", None)
            or getattr(mod, "PDMKParams", None)
            or getattr(mod, "pdmk_params", None)
        )

    kernel_enum_names = {
        0: "DMK_YUKAWA",
        1: "DMK_LAPLACE",
        2: "DMK_SQRT_LAPLACE",
    }
    kernel_val: Any = ikernel
    if mod is not None:
        kernel_val = getattr(mod, kernel_enum_names.get(ikernel, ""), ikernel)

    params: Any = None
    if callable(init_default):
        params = init_default()
    elif params_cls is not None:
        try:
            params = params_cls()
        except TypeError:
            params = params_cls(
                n_dim=dim,
                eps=eps,
                kernel=kernel_val,
                pgh_src=1,
                pgh_trg=0,
            )

    if params is not None:
        for attr, val in (
            ("n_dim", dim),
            ("ndim", dim),
            ("eps", eps),
            ("kernel", kernel_val),
            ("ikernel", ikernel),
            ("pgh_src", 1),
            ("pgh_trg", 0),
            ("eval_src", 1),
            ("eval_trg", 0),
            ("ifpgh", 1),
            ("iperiod", iperiod),
            ("use_periodic", bool(iperiod)),
        ):
            if hasattr(params, attr):
                setattr(params, attr, val)
        if hasattr(params, "n_per_leaf") and int(getattr(params, "n_per_leaf", 0) or 0) <= 0:
            setattr(params, "n_per_leaf", 80)
        if lam is not None:
            if hasattr(params, "fparam"):
                cur = getattr(params, "fparam")
                if isinstance(cur, np.ndarray) and cur.size > 0:
                    cur[0] = lam
                else:
                    setattr(params, "fparam", lam)
            if hasattr(params, "beta"):
                setattr(params, "beta", lam)
        return params

    return SimpleNamespace(
        n_dim=dim,
        ndim=dim,
        eps=eps,
        kernel=kernel_val,
        ikernel=ikernel,
        fparam=lam,
        beta=lam,
        pgh_src=1,
        pgh_trg=0,
        eval_src=1,
        eval_trg=0,
        n_per_leaf=80,
        iperiod=iperiod,
        use_periodic=bool(iperiod),
    )


def _get_mpi_comm() -> Any:
    """Return ``None`` (official Flatiron ``dmk`` self-communicator mode).

    The upstream ``dmk.pdmk`` ctypes wrapper expects an integer MPI handle or
    ``None`` (never an ``mpi4py.MPI.Comm`` object directly). Single-rank
    Volumential calls therefore use the documented ``None`` self-communicator.
    """
    return None


def _validate_pydmk_table_provenance(
    tables: list[Any],
    kernel_name: str,
    *,
    lam: float | None = None,
) -> None:
    """Verify every near-field table matches *(kernel_name, lam)*."""
    expected_families = {
        "laplace": "Laplace",
        "yukawa": "Yukawa",
    }
    expected_family = expected_families.get(kernel_name)

    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if tbl_dtype.kind == "c":
            raise ValueError(
                f"near_field_table[{idx}] has complex dtype {tbl_dtype} for "
                f"real pydmk kernel {kernel_name!r}"
            )

        tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
        if expected_family is not None:
            if tbl_family is None:
                raise ValueError(
                    f"near_field_table[{idx}] does not carry kernel provenance metadata; "
                    f"cannot verify it matches {expected_family}"
                )
            if tbl_family != expected_family:
                raise ValueError(
                    f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                    f"match {kernel_name!r} (expected {expected_family!r})"
                )
            if kernel_name == "yukawa":
                assert lam is not None
                if "lam" not in tbl_params:
                    raise ValueError(
                        f"near_field_table[{idx}] does not record Yukawa parameter 'lam'; "
                        f"cannot verify it matches lam={lam}"
                    )
                tval = float(np.real(tbl_params["lam"]))
                if abs(tval - float(lam)) > 1e-12 * max(1.0, abs(float(lam))):
                    raise ValueError(
                        f"near_field_table[{idx}] parameter lam={tval} does not "
                        f"match Yukawa lam={lam}"
                    )
        elif tbl_family in ("Laplace", "Yukawa", "Helmholtz", "Biharmonic"):
            raise ValueError(
                f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                f"match {kernel_name!r}"
            )


def _extract_pydmk_pot(res: Any) -> np.ndarray:
    """Extract a 1D potential array from a ``pydmk`` return value."""
    if hasattr(res, "pot"):
        return np.asarray(res.pot, dtype=np.float64)
    if isinstance(res, dict) and "pot" in res:
        return np.asarray(res["pot"], dtype=np.float64)
    return np.asarray(res, dtype=np.float64)


class PyDMKParticleSolver:
    """Point-particle wrapper around Flatiron ``pydmk.pdmk`` (or compatible mock).

    Evaluates punctured free-space particle interactions

    .. math::

        u(\\mathbf{x}_i) = \\sum_{j \\neq i} G(\\mathbf{x}_i - \\mathbf{x}_j) q_j

    for 2D/3D Laplace (``ikernel=1``), Yukawa (``ikernel=0``), and square-root
    Laplace (``ikernel=2``), scaled automatically to Volumential's physical
    Green's function conventions via a two-point probe when
    ``backend_scale="auto"``.

    Parameters
    ----------
    kernel:
        ``"laplace"``, ``"yukawa"``, ``"sqrt_laplace"``, or a matching
        :mod:`volumential.dmk.kernels` / :mod:`sumpy.kernel` object.
    dim:
        Spatial dimension (2 or 3); inferred when *kernel* carries ``.dim``.
    eps:
        Requested DMK accuracy (default ``1e-9``).
    lam:
        Yukawa screening parameter :math:`\\lambda > 0` (required for Yukawa).
    iperiod:
        Periodicity flag passed to ``pdmk`` (``0`` for free space).
    backend:
        Optional callable overriding ``pydmk.pdmk``.
    bdmk_backend:
        Optional callable overriding ``pydmk.bdmk`` for box-source evaluation.
    backend_scale:
        Multiplicative normalization mapping *backend* output to Volumential's
        physical Green's function (``"auto"`` calibrates via a two-point probe).
    """

    def __init__(
        self,
        kernel: Any,
        *,
        dim: int | None = None,
        eps: float = 1e-9,
        lam: float | None = None,
        iperiod: int = 0,
        backend: Callable[..., Any] | None = None,
        bdmk_backend: Callable[..., Any] | None = None,
        backend_scale: float | str = "auto",
    ) -> None:
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(kernel, dim, lam)
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")

        self.kernel_name = kernel_name
        self.dim = k_dim
        self.ikernel = PYDMK_KERNEL_IDS[kernel_name]
        self.lam = lam_val
        self.eps = float(eps)
        self.iperiod = int(iperiod)

        self._pdmk = backend if backend is not None else _load_pydmk_routine("pdmk")
        self._bdmk = bdmk_backend

        if backend_scale == "auto":
            self.backend_scale = self._calibrate_backend_scale()
        elif isinstance(backend_scale, (int, float, np.number)):
            self.backend_scale = float(backend_scale)
        else:
            raise ValueError(
                f"backend_scale must be 'auto' or a float, got {backend_scale!r}"
            )

    def _call_pdmk(self, sources: np.ndarray, charges: np.ndarray) -> np.ndarray:
        src_f = np.asfortranarray(sources, dtype=np.float64)
        chg = np.ascontiguousarray(charges, dtype=np.float64)
        if _is_official_dmk_pdmk(self._pdmk):
            n_src = int(src_f.shape[1])
            params = _build_official_dmk_params(
                self._pdmk,
                dim=self.dim,
                ikernel=self.ikernel,
                eps=self.eps,
                lam=self.lam,
                iperiod=self.iperiod,
            )
            comm = _get_mpi_comm()
            # Upstream dmk.pdmk passes r_src through ctypes.from_buffer, which
            # requires a C-contiguous interleaved (n_src * dim,) float64 buffer.
            r_src_c = np.ascontiguousarray(sources.T, dtype=np.float64).ravel()
            pot_src = np.zeros(n_src, dtype=np.float64)
            r_trg = np.empty(0, dtype=np.float64)
            pot_trg = np.empty(0, dtype=np.float64)
            res = self._pdmk(
                comm, params, n_src, r_src_c, chg, None, 0, r_trg, pot_src, pot_trg
            )
            if res is None:
                pot = pot_src
            elif isinstance(res, (int, np.integer)):
                if int(res) != 0:
                    raise RuntimeError(f"dmk.pdmk failed with nonzero status {res}")
                pot = pot_src
            else:
                pot = _extract_pydmk_pot(res)
            if pot.shape != (n_src,):
                raise ValueError(
                    f"pydmk backend returned shape {pot.shape}, expected {(n_src,)}"
                )
            return pot

        kwargs: dict[str, Any] = {
            "sources": src_f,
            "charges": chg,
            "ikernel": self.ikernel,
            "eps": self.eps,
            "iperiod": self.iperiod,
            "ifpgh": 1,
        }
        if self.lam is not None:
            kwargs["beta"] = self.lam
        try:
            res = self._pdmk(**kwargs)
        except TypeError:
            # Fallback for wrappers that omit ifpgh or use positional (sources, charges)
            accepts_iperiod = False
            try:
                sig = inspect.signature(self._pdmk)
                accepts_iperiod = "iperiod" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_iperiod = False

            if self.iperiod != 0 and not accepts_iperiod:
                raise ValueError(
                    f"pydmk backend {self._pdmk!r} does not accept 'iperiod', "
                    f"so non-zero iperiod={self.iperiod} cannot be honored"
                ) from None

            minimal_kw: dict[str, Any] = {
                "ikernel": self.ikernel,
                "eps": self.eps,
            }
            if accepts_iperiod:
                minimal_kw["iperiod"] = self.iperiod
            if self.lam is not None:
                minimal_kw["beta"] = self.lam
            res = self._pdmk(src_f, chg, **minimal_kw)
        pot = _extract_pydmk_pot(res)
        if pot.shape != (src_f.shape[1],):
            raise ValueError(
                f"pydmk backend returned shape {pot.shape}, expected {(src_f.shape[1],)}"
            )
        return pot

    def _calibrate_backend_scale(self) -> float:
        # Keep both probe points strictly inside [0, 1)^dim (as required by
        # Flatiron's official dmk.pdmk binding) and away from r = 1 where
        # 2D Laplace -log(r)/(2*pi) vanishes.
        r_probe = (
            min(0.5, 0.5 / max(self.lam, 1.0))
            if self.kernel_name == "yukawa" and self.lam is not None
            else 0.5
        )
        pts = np.full((self.dim, 2), 0.25, dtype=np.float64, order="F")
        pts[0, 1] = 0.25 + r_probe
        dx = np.zeros((self.dim, 1), dtype=np.float64)
        dx[0, 0] = r_probe
        out = self._call_pdmk(pts, np.array([1.0, 0.0], dtype=np.float64))
        measured = float(out[1])
        ref = float(_eval_pydmk_green(self.kernel_name, self.dim, dx, lam=self.lam)[0])
        if not math.isfinite(measured) or abs(measured) == 0.0:
            raise RuntimeError(
                f"pydmk probe for {self.dim}D {self.kernel_name} returned invalid value {measured!r}"
            )
        return ref / measured

    def evaluate(self, sources: np.ndarray, charges: np.ndarray) -> np.ndarray:
        """Evaluate punctured particle potential at *sources* ``(dim, N)`` for *charges* ``(N,)``."""
        src = np.asarray(sources, dtype=np.float64)
        if src.ndim != 2 or src.shape[0] != self.dim:
            raise ValueError(
                f"sources must have shape ({self.dim}, N), got {src.shape}"
            )
        chg = np.asarray(charges, dtype=np.float64)
        if chg.shape != (src.shape[1],):
            raise ValueError(
                f"charges must have shape {(src.shape[1],)}, got {chg.shape}"
            )
        return self.backend_scale * self._call_pdmk(src, chg)

    def evaluate_box_source(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``pydmk.bdmk`` (or injected *bdmk_backend*) directly."""
        fn = self._bdmk if self._bdmk is not None else _load_pydmk_routine("bdmk")
        kwargs.setdefault("ikernel", self.ikernel)
        kwargs.setdefault("eps", self.eps)
        if self.lam is not None:
            kwargs.setdefault("beta", self.lam)
        return fn(*args, **kwargs)


class PyDMKVolumeSolver:
    """List-1-corrected volume-potential solver bridging ``pydmk`` and Volumential.

    Evaluates ``pydmk`` on the :math:`q^d` weighted Gauss--Legendre quadrature
    nodes of a Volumential :class:`boxtree.Tree` and replaces List 1 point
    interactions with Volumential's singular volume near-field table in a single
    fused Loopy canonical-orbit pass
    (:class:`~volumential.tables.list1.FusedPointQuadList1Correction`).
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        kernel: Any,
        near_field_table: Any,
        *,
        dim: int | None = None,
        eps: float = 1e-9,
        lam: float | None = None,
        backend: Callable[..., Any] | None = None,
        backend_scale: float | str = "auto",
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        inferred_dim = int(tree.dimensions) if dim is None else int(dim)
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(kernel, inferred_dim, lam)
        if k_dim != int(tree.dimensions):
            raise ValueError(
                f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})"
            )
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError(
                "PyDMKVolumeSolver requires a coincident tree (sources_are_targets=True)"
            )

        self.queue = queue
        self.tree = tree
        self.trav = trav
        self.dim = k_dim
        self.kernel_name = kernel_name
        self.lam = lam_val
        self.eps = float(eps)
        self.n_pts = int(tree.nsources)
        self.eval_dtype = np.dtype(np.float64)

        self.particle_solver = PyDMKParticleSolver(
            kernel_name,
            dim=k_dim,
            eps=eps,
            lam=lam_val,
            backend=backend,
            backend_scale=backend_scale,
        )
        self.backend_scale = self.particle_solver.backend_scale

        self.sources_tree = np.asfortranarray(
            np.stack(
                [_to_host(tree.sources[a], queue).astype(np.float64) for a in range(k_dim)],
                axis=0,
            )
        )
        if getattr(tree, "user_source_ids", None) is not None:
            self.user_source_ids = _to_host(tree.user_source_ids, queue).astype(np.int64)
        else:
            self.user_source_ids = np.arange(self.n_pts, dtype=np.int64)
        if getattr(tree, "sorted_target_ids", None) is not None:
            self.sorted_target_ids = _to_host(tree.sorted_target_ids, queue).astype(
                np.int64
            )
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv

        tables = _normalize_table_list(near_field_table)
        _validate_pydmk_table_provenance(tables, kernel_name, lam=lam_val)

        if kernel_name == "laplace":
            scale_rule = "log_const" if k_dim == 2 else "homogeneous"
            scaling_power = 2.0
            log_coeff = (-0.5 / math.pi) if k_dim == 2 else 0.0
        elif kernel_name == "sqrt_laplace":
            scale_rule = "homogeneous"
            scaling_power = 1.0
            log_coeff = 0.0
        else:
            scale_rule = "none"
            scaling_power = 0.0
            log_coeff = 0.0

        self._list1_corr = FusedPointQuadList1Correction(
            queue,
            tree,
            trav,
            tables,
            lambda dx: _eval_pydmk_green(kernel_name, k_dim, dx, lam=lam_val),
            eval_dtype=self.eval_dtype,
            scale_rule=scale_rule,
            scaling_power=scaling_power,
            log_coeff=log_coeff,
            quad_order=quad_order,
            potential_kind=potential_kind,
            transform=transform,
            case_encoding_bias=case_encoding_bias,
        )
        self.quad_order = self._list1_corr.quad_order
        self.q_weights_tree = self._list1_corr.q_weights_tree

    def evaluate(
        self,
        density: np.ndarray | cla.Array,
        weights: np.ndarray | cla.Array | None = None,
        *,
        in_tree_order: bool = False,
        return_device: bool = False,
    ) -> np.ndarray | cla.Array:
        """Evaluate the volume potential for *density* on the boxtree quadrature nodes."""
        queue = self.queue
        f_host = _to_host(density, queue).astype(np.float64, copy=False)
        if f_host.shape != (self.n_pts,):
            raise ValueError(
                f"density must have shape {(self.n_pts,)}, got {f_host.shape}"
            )
        f_tree = f_host if in_tree_order else f_host[self.user_source_ids]

        if weights is None:
            w_tree = self.q_weights_tree
        else:
            w_host = _to_host(weights, queue).astype(np.float64, copy=False)
            if w_host.shape != (self.n_pts,):
                raise ValueError(
                    f"weights must have shape {(self.n_pts,)}, got {w_host.shape}"
                )
            w_tree = w_host if in_tree_order else w_host[self.user_source_ids]
            if not np.allclose(w_tree, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError(
                    "Explicit weights must match the canonical leaf Gauss-Legendre "
                    "quadrature weights used by FusedPointQuadList1Correction "
                    "(within rtol=1e-12, atol=1e-13)."
                )

        u_pt = self.particle_solver.evaluate(self.sources_tree, f_tree * w_tree)

        out_dev = cla.to_device(queue, np.ascontiguousarray(u_pt, dtype=np.float64))
        f_dev = cla.to_device(queue, np.ascontiguousarray(f_tree, dtype=np.float64))
        evt = self._list1_corr.accumulate(f_dev, out_dev, queue=queue)
        evt.wait()
        if in_tree_order and return_device:
            return out_dev
        out_tree = out_dev.get(queue)
        out_final = out_tree if in_tree_order else out_tree[self.sorted_target_ids]
        return (
            cla.to_device(queue, np.ascontiguousarray(out_final))
            if return_device
            else out_final
        )


def make_pydmk_volume_solver(
    queue: cl.CommandQueue,
    tree: Any,
    trav: Any,
    kernel: Any,
    near_field_table: Any,
    **kwargs: Any,
) -> PyDMKVolumeSolver:
    """Factory constructing a configured :class:`PyDMKVolumeSolver`."""
    return PyDMKVolumeSolver(
        queue,
        tree,
        trav,
        kernel,
        near_field_table,
        **kwargs,
    )


@dataclass(frozen=True)
class DMKComparisonResult:
    """Timing and accuracy summary comparing Volumential Loopy DMK with ``pydmk``."""

    volumential_time_s: float
    pydmk_time_s: float
    speedup: float
    rel_l2_error: float
    rel_linf_error: float
    volumential_pot: np.ndarray
    pydmk_pot: np.ndarray


def compare_with_pydmk(
    volumential_solver: Any,
    pydmk_solver: PyDMKParticleSolver | PyDMKVolumeSolver,
    density: np.ndarray | cla.Array,
    *,
    weights: np.ndarray | cla.Array | None = None,
    n_warmup: int = 1,
    n_runs: int = 3,
) -> DMKComparisonResult:
    """Benchmark and cross-check Volumential's Loopy DMK solver against ``pydmk``.

    Supports both:

    * **Volume DMK** comparison: *volumential_solver* from
      :func:`~volumential.dmk.volume_list1.make_volume_dmk_solver` against
      :class:`PyDMKVolumeSolver` (passing *density* and optional *weights*).
    * **Point-particle DMK** comparison: *volumential_solver*
      (:class:`~volumential.dmk.solver.DMKBoxTreeSolver`) against
      :class:`PyDMKParticleSolver` (passing *density* as particle charges).
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0, got {n_warmup}")

    queue = getattr(volumential_solver, "queue", None)
    f_host = _to_host(density, queue).astype(np.float64, copy=False)
    w_host = (
        None
        if weights is None
        else _to_host(weights, queue).astype(np.float64, copy=False)
    )

    if isinstance(pydmk_solver, PyDMKVolumeSolver):
        w_use_vol = (
            w_host
            if w_host is not None
            else pydmk_solver.q_weights_tree[pydmk_solver.sorted_target_ids]
        )
        src_tree: np.ndarray | None = None
        chg_tree: np.ndarray | None = None
        s_ids: np.ndarray | None = None
    else:
        w_use_vol = None
        tree = volumential_solver.tree
        src_tree = np.asfortranarray(
            np.stack(
                [
                    _to_host(tree.sources[a], queue).astype(np.float64)
                    for a in range(pydmk_solver.dim)
                ],
                axis=0,
            )
        )
        u_ids = getattr(volumential_solver, "user_source_ids_host", None)
        s_ids = getattr(volumential_solver, "sorted_target_ids_host", None)
        chg_tree = f_host[u_ids] if u_ids is not None else f_host

    def _run_volumential() -> np.ndarray:
        if isinstance(pydmk_solver, PyDMKVolumeSolver):
            res = volumential_solver.evaluate(f_host, q_weights=w_use_vol)
        else:
            res = volumential_solver.evaluate(f_host)
        if queue is not None:
            queue.finish()
        return _to_host(res, queue).astype(np.float64, copy=False)

    def _run_pydmk() -> np.ndarray:
        if isinstance(pydmk_solver, PyDMKVolumeSolver):
            return np.asarray(
                pydmk_solver.evaluate(f_host, weights=w_host), dtype=np.float64
            )
        assert src_tree is not None and chg_tree is not None
        pot_tree = pydmk_solver.evaluate(src_tree, chg_tree)
        return pot_tree[s_ids] if s_ids is not None else pot_tree

    for _ in range(n_warmup):
        _run_volumential()
        _run_pydmk()

    vol_times: list[float] = []
    pydmk_times: list[float] = []
    vol_pot: np.ndarray | None = None
    pydmk_pot: np.ndarray | None = None

    for _ in range(n_runs):
        t0 = time.perf_counter()
        vol_pot = _run_volumential()
        vol_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        pydmk_pot = _run_pydmk()
        pydmk_times.append(time.perf_counter() - t1)

    assert vol_pot is not None and pydmk_pot is not None
    diff = vol_pot - pydmk_pot
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(pydmk_pot)), 1e-30))
    rel_linf = float(
        np.max(np.abs(diff)) / max(float(np.max(np.abs(pydmk_pot))), 1e-30)
    )
    vol_med = float(np.median(vol_times))
    pydmk_med = float(np.median(pydmk_times))
    speedup = pydmk_med / vol_med if vol_med > 0.0 else float("inf")

    return DMKComparisonResult(
        volumential_time_s=vol_med,
        pydmk_time_s=pydmk_med,
        speedup=speedup,
        rel_l2_error=rel_l2,
        rel_linf_error=rel_linf,
        volumential_pot=vol_pot,
        pydmk_pot=pydmk_pot,
    )


__all__ = [
    "DMKComparisonResult",
    "PYDMK_KERNEL_IDS",
    "PyDMKParticleSolver",
    "PyDMKVolumeSolver",
    "compare_with_pydmk",
    "make_pydmk_volume_solver",
]
