# SPDX-License-Identifier: MIT
"""Typed ``@loopty.foreign`` FFI bridge to Flatiron Institute's ``BoxDMK`` library.

Provides a zero-table volume-potential evaluator wrapping ``boxdmk_bdmk`` from
``flatironinstitute/BoxDMK`` (``libboxdmk.so`` / ``libboxdmk.dylib``) directly
on uniform or 2:1-graded adaptive Volumential :class:`boxtree.Tree` meshes:

* :func:`build_boxdmk_foreign_spec`: declares the typed ``@loopty.foreign``
  contract (with explicit C/Fortran contiguity, read/write footprints, and
  ``"external-ffi-unverified"`` provenance) for ``boxdmk_bdmk`` (``bind(C)``)
  or Fortran ``bdmk_``.
* :class:`BoxDMKForeignLibrary` and :func:`load_boxdmk_library`: discovers and
  validates ``libboxdmk`` via *lib_path*, ``BOXDMK_LIB``, or ``BDMK_LIB`` and
  compiles a cached Loopty ``CallPlan``-checked FFI wrapper (zero raw
  ``ctypes.CDLL`` glue).
* :func:`boxtree_to_bdmk_tree` and :class:`BDMKTreeLayout`: converts a
  Volumential :class:`boxtree.Tree` into Flatiron ``BoxDMK``'s 1-based Fortran
  level-sorted ``itree`` / ``iptr(1..8)`` layout with origin-centered
  ``centers`` and exact F-order (``x`` fastest) to Volumential particle-order
  gather/scatter maps.
* :class:`FlatironBoxDMKSolver` and :func:`make_flatiron_bdmk_solver`:
  evaluates single- or multi-RHS 2D/3D Laplace, Yukawa, and square-root
  Laplace volume potentials (plus optional gradients, Hessians, and off-grid
  target evaluations) normalized to Volumential / :mod:`sumpy` physical Green's
  function conventions.
"""

from __future__ import annotations

import functools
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
from volumential.dmk.kernels import LaplaceDMKKernel, YukawaDMKKernel
from volumential.dmk.solver import _build_leaf_gather_indices


if TYPE_CHECKING:
    import loopty
    import loopty.backends.foreign_ffi

    import pyopencl as cl
    import pyopencl.array


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for device output wrapping."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


#: Flatiron ``BoxDMK`` ``ikernel`` integer identifiers.
BDMK_KERNEL_IDS: dict[str, int] = {
    "yukawa": 0,
    "laplace": 1,
    "sqrt_laplace": 2,
}

#: Multiplicative normalization mapping raw ``BoxDMK`` output to :mod:`sumpy`.
BDMK_SUMPY_SCALES: dict[tuple[str, int], float] = {
    ("yukawa", 2): 1.0 / (2.0 * math.pi),
    ("yukawa", 3): 1.0 / (4.0 * math.pi),
    ("laplace", 2): -1.0 / (2.0 * math.pi),
    ("laplace", 3): 1.0 / (4.0 * math.pi),
    ("sqrt_laplace", 2): 1.0,
    ("sqrt_laplace", 3): 1.0,
}

_BDMK_ALIASES: dict[str, str] = {
    "yukawa": "yukawa",
    "laplace": "laplace",
    "sqrtlaplace": "sqrt_laplace",
    "sqrt_laplace": "sqrt_laplace",
}

_PROBE_DLOPEN_C_SOURCE: str = """
static void _vol_boxdmk_write_err(
    const char *msg, int64_t err_cap, uint32_t *err_bytes
) {
    if (err_cap <= 0 || err_bytes == NULL) return;
    int64_t i = 0;
    if (msg != NULL) {
        for (; i + 1 < err_cap && msg[i] != '\\0'; ++i) {
            err_bytes[i] = (uint32_t)(unsigned char)msg[i];
        }
    }
    err_bytes[i] = 0u;
}

int32_t vol_boxdmk_probe_symbol(
    int64_t path_len,
    const uint32_t *path_bytes,
    int64_t sym_len,
    const uint32_t *sym_bytes,
    int64_t err_cap,
    uint32_t *err_bytes
) {
    char path_buf[4096];
    char sym_buf[256];
    if (path_len <= 0 || path_len >= (int64_t)sizeof(path_buf)) {
        _vol_boxdmk_write_err(
            "library path empty or too long", err_cap, err_bytes
        );
        return 1;
    }
    if (sym_len <= 0 || sym_len >= (int64_t)sizeof(sym_buf)) {
        _vol_boxdmk_write_err(
            "symbol name empty or too long", err_cap, err_bytes
        );
        return 2;
    }
    for (int64_t i = 0; i < path_len; ++i) {
        path_buf[i] = (char)(path_bytes[i] & 0xffu);
    }
    path_buf[path_len] = '\\0';
    for (int64_t i = 0; i < sym_len; ++i) {
        sym_buf[i] = (char)(sym_bytes[i] & 0xffu);
    }
    sym_buf[sym_len] = '\\0';

    dlerror();
    void *handle = dlopen(path_buf, RTLD_LAZY | RTLD_LOCAL);
    if (handle == NULL) {
        const char *msg = dlerror();
        _vol_boxdmk_write_err(
            msg != NULL ? msg : "dlopen failed", err_cap, err_bytes
        );
        return 1;
    }
    dlerror();
    void *sym = dlsym(handle, sym_buf);
    const char *sym_err = dlerror();
    if (sym == NULL || sym_err != NULL) {
        _vol_boxdmk_write_err(
            sym_err != NULL ? sym_err : "symbol not found", err_cap, err_bytes
        );
        dlclose(handle);
        return 2;
    }
    dlclose(handle);
    _vol_boxdmk_write_err("", err_cap, err_bytes);
    return 0;
}
"""


@functools.lru_cache(maxsize=1)
def _get_symbol_probe_compiled() -> loopty.backends.foreign_ffi.CompiledForeignFunc:
    """Compile and cache the ``@loopty.foreign`` ``dlopen``/``dlsym`` probe."""
    from loopty import Arr, Fin, Int, dims, foreign
    from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule
    from loopty.backends.foreign_ffi import compile_foreign_func
    from loopty.ir.lir import I32, U32

    probe_mod = AOTExternalCModule(
        name="vol_boxdmk_dlopen_probe",
        c_source=_PROBE_DLOPEN_C_SOURCE,
        functions=(
            AOTExternalCFunc(
                name="vol_boxdmk_probe_symbol",
                arg_names=(
                    "path_len",
                    "path_bytes",
                    "sym_len",
                    "sym_bytes",
                    "err_cap",
                    "err_bytes",
                ),
                arg_dtypes=("i64", "u32*", "i64", "u32*", "i64", "u32*"),
                restype="i32",
                readonly=(False, True, False, True, False, False),
                description=(
                    "Probe shared library loadability and symbol export via "
                    "POSIX dlopen/dlsym without aborting on missing libraries."
                ),
            ),
        ),
        includes=("<dlfcn.h>", "<stddef.h>", "<stdint.h>"),
        link_libs=("dl",) if sys.platform.startswith("linux") else (),
    )

    p_len, s_len, e_cap = dims("p_len s_len e_cap")

    @foreign(
        symbol="vol_boxdmk_probe_symbol",
        library=probe_mod,
        abi="c",
        reads=("path_bytes", "sym_bytes"),
        writes=("err_bytes",),
        thread_safe=False,
        pure=False,
    )
    def _vol_boxdmk_probe(
        path_len: Int,
        path_bytes: Arr[Fin[p_len], U32],  # type: ignore[valid-type]
        sym_len: Int,
        sym_bytes: Arr[Fin[s_len], U32],  # type: ignore[valid-type]
        err_cap: Int,
        err_bytes: Arr[Fin[e_cap], U32],  # type: ignore[valid-type]
    ) -> I32: ...  # type: ignore[valid-type]

    return compile_foreign_func(_vol_boxdmk_probe, cache=True)


def _probe_shared_library_symbol(
    candidate: str, symbol: str
) -> tuple[int, str]:
    """Return ``(status, message)`` where status is 0=ok, 1=dlopen, 2=dlsym."""
    if (os.sep in candidate or "/" in candidate) and not os.path.exists(candidate):
        return (1, "No such file or directory")

    path_raw = os.fsencode(candidate)
    sym_raw = symbol.encode("utf-8")
    if not path_raw:
        return (1, "Empty library path")
    if not sym_raw:
        return (2, "Empty symbol name")

    path_arr = np.ascontiguousarray(
        np.frombuffer(path_raw, dtype=np.uint8).astype(np.uint32)
    )
    sym_arr = np.ascontiguousarray(
        np.frombuffer(sym_raw, dtype=np.uint8).astype(np.uint32)
    )
    err_arr = np.zeros(512, dtype=np.uint32)
    probe_fn = _get_symbol_probe_compiled()
    rc = int(
        probe_fn(
            int(path_arr.size),
            path_arr,
            int(sym_arr.size),
            sym_arr,
            int(err_arr.size),
            err_arr,
        )
    )
    zero_locs = np.flatnonzero(err_arr == 0)
    end = int(zero_locs[0]) if zero_locs.size else int(err_arr.size)
    msg = bytes((err_arr[:end] & 0xFF).astype(np.uint8)).decode(
        "utf-8", errors="replace"
    )
    return (rc, msg)


def build_boxdmk_foreign_spec(
    library: str | os.PathLike[str] | None = None,
    *,
    symbol: str = "boxdmk_bdmk",
    abi: Literal["c", "fortran"] = "c",
) -> loopty.ForeignFunc:
    """Build the declarative ``@loopty.foreign`` contract for ``boxdmk_bdmk``.

    Parameters
    ----------
    library:
        Optional shared-library path or soname passed to ``dlopen``. Pass
        ``None`` to inspect the standalone contract without binding a file.
    symbol:
        Foreign symbol name. Flatiron's ``src/bdmk/bdmk_c_api.f90`` exports
        ``"boxdmk_bdmk"`` via Fortran ``bind(C)`` (no trailing underscore,
        using ``abi="c"`` with 1-element pointer buffers for the 14 by-reference
        Fortran scalars). Direct Fortran symbols without ``bind(C)`` (such as
        ``"bdmk"`` / ``"bdmk_"``) can be bound with ``abi="fortran"``.
    abi:
        Foreign calling convention: ``"c"`` (default, exact ``bind(C)``
        ``boxdmk_bdmk`` ABI) or ``"fortran"`` (pass-by-pointer scalars with
        trailing-underscore symbol mangling).

    Returns
    -------
    loopty.ForeignFunc
        Typed Loopty foreign contract carrying ``"external-ffi-unverified"``
        provenance, C/F contiguity annotations, and read/write footprints.
    """
    from loopty import Arr, Fin, Real, dims, foreign
    from loopty.ir.lir import I32

    lib_arg: Path | None = Path(os.fspath(library)) if library is not None else None

    if abi == "fortran":
        (
            d_nd,
            d_ndim,
            d_npbox,
            d_nboxes,
            d_nlevels,
            d_ltree,
            s_grad_np,
            s_grad_nb,
            s_nhess,
            s_hess_np,
            s_hess_nb,
            s_ntarg_buf,
            s_pote_nt,
            s_grade_nt,
            s_hesse_nt,
        ) = dims(
            "nd ndim npbox nboxes nlevels ltree "
            "s_grad_np s_grad_nb s_nhess s_hess_np s_hess_nb "
            "s_ntarg_buf s_pote_nt s_grade_nt s_hesse_nt"
        )

        @foreign(
            symbol=symbol,
            library=lib_arg,
            abi="fortran",
            reads=("itree", "iptr", "centers", "boxsize", "fvals", "targs"),
            writes=(
                "pot",
                "grad",
                "hess",
                "pote",
                "grade",
                "hesse",
                "tottimeinfo",
            ),
            thread_safe=False,
            pure=False,
        )
        def boxdmk_bdmk_fortran(
            nd: I32,  # type: ignore[valid-type]
            ndim: I32,  # type: ignore[valid-type]
            eps: Real,
            ikernel: I32,  # type: ignore[valid-type]
            beta: Real,
            ipoly: I32,  # type: ignore[valid-type]
            norder: I32,  # type: ignore[valid-type]
            npbox: I32,  # type: ignore[valid-type]
            nboxes: I32,  # type: ignore[valid-type]
            nlevels: I32,  # type: ignore[valid-type]
            ltree: I32,  # type: ignore[valid-type]
            itree: Arr[Fin[d_ltree], I32],  # type: ignore[valid-type]
            iptr: Arr[Fin[8], I32],  # type: ignore[valid-type]
            centers: Arr[Fin[d_ndim], Fin[d_nboxes], Real],  # type: ignore[valid-type]
            boxsize: Arr[Fin[d_nlevels + 1], Real],  # type: ignore[valid-type]
            fvals: Arr[Fin[d_nd], Fin[d_npbox], Fin[d_nboxes], Real],  # type: ignore[valid-type]
            ifpgh: I32,  # type: ignore[valid-type]
            pot: Arr[Fin[d_nd], Fin[d_npbox], Fin[d_nboxes], Real],  # type: ignore[valid-type]
            grad: Arr[  # pyright: ignore[reportInvalidTypeForm]
                Fin[d_nd], Fin[d_ndim], Fin[s_grad_np], Fin[s_grad_nb], Real  # pyright: ignore[reportInvalidTypeForm]
            ],
            hess: Arr[  # pyright: ignore[reportInvalidTypeForm]
                Fin[d_nd], Fin[s_nhess], Fin[s_hess_np], Fin[s_hess_nb], Real  # pyright: ignore[reportInvalidTypeForm]
            ],
            ntarg: I32,  # type: ignore[valid-type]
            targs: Arr[Fin[d_ndim], Fin[s_ntarg_buf], Real],  # type: ignore[valid-type]
            ifpghtarg: I32,  # type: ignore[valid-type]
            pote: Arr[Fin[d_nd], Fin[s_pote_nt], Real],  # type: ignore[valid-type]
            grade: Arr[Fin[d_nd], Fin[d_ndim], Fin[s_grade_nt], Real],  # type: ignore[valid-type]
            hesse: Arr[Fin[d_nd], Fin[s_nhess], Fin[s_hesse_nt], Real],  # type: ignore[valid-type]
            tottimeinfo: Arr[Fin[20], Real],  # type: ignore[valid-type]
        ) -> None: ...

        return boxdmk_bdmk_fortran

    if abi != "c":
        raise ValueError(
            f"Unsupported BoxDMK ABI {abi!r}; expected 'c' or 'fortran'"
        )

    (
        s_nd,
        s_ndim,
        s_npbox,
        s_nboxes,
        s_nlev_p1,
        s_ltree,
        s_ntarg_buf,
        s_grad_np,
        s_grad_nb,
        s_nhess,
        s_hess_np,
        s_hess_nb,
        s_pote_nt,
        s_grade_nt,
        s_hesse_nt,
    ) = dims(
        "s_nd s_ndim s_npbox s_nboxes s_nlev_p1 s_ltree "
        "s_ntarg_buf s_grad_np s_grad_nb s_nhess s_hess_np s_hess_nb "
        "s_pote_nt s_grade_nt s_hesse_nt"
    )

    f_layout: dict[str, str] = {
        "centers": "F",
        "fvals": "F",
        "pot": "F",
        "grad": "F",
        "hess": "F",
        "targs": "F",
        "pote": "F",
        "grade": "F",
        "hesse": "F",
    }

    @foreign(
        symbol=symbol,
        library=lib_arg,
        abi="c",
        layout=f_layout,
        reads=(
            "nd",
            "ndim",
            "eps",
            "ikernel",
            "beta",
            "ipoly",
            "norder",
            "npbox",
            "nboxes",
            "nlevels",
            "ltree",
            "itree",
            "iptr",
            "centers",
            "boxsize",
            "fvals",
            "ifpgh",
            "ntarg",
            "targs",
            "ifpghtarg",
        ),
        writes=(
            "pot",
            "grad",
            "hess",
            "pote",
            "grade",
            "hesse",
            "tottimeinfo",
        ),
        thread_safe=False,
        pure=False,
    )
    def boxdmk_bdmk(
        nd: Arr[Fin[1], I32],  # type: ignore[valid-type]
        ndim: Arr[Fin[1], I32],  # type: ignore[valid-type]
        eps: Arr[Fin[1], Real],  # type: ignore[valid-type]
        ikernel: Arr[Fin[1], I32],  # type: ignore[valid-type]
        beta: Arr[Fin[1], Real],  # type: ignore[valid-type]
        ipoly: Arr[Fin[1], I32],  # type: ignore[valid-type]
        norder: Arr[Fin[1], I32],  # type: ignore[valid-type]
        npbox: Arr[Fin[1], I32],  # type: ignore[valid-type]
        nboxes: Arr[Fin[1], I32],  # type: ignore[valid-type]
        nlevels: Arr[Fin[1], I32],  # type: ignore[valid-type]
        ltree: Arr[Fin[1], I32],  # type: ignore[valid-type]
        itree: Arr[Fin[s_ltree], I32],  # type: ignore[valid-type]
        iptr: Arr[Fin[8], I32],  # type: ignore[valid-type]
        centers: Arr[Fin[s_ndim], Fin[s_nboxes], Real],  # type: ignore[valid-type]
        boxsize: Arr[Fin[s_nlev_p1], Real],  # type: ignore[valid-type]
        fvals: Arr[Fin[s_nd], Fin[s_npbox], Fin[s_nboxes], Real],  # type: ignore[valid-type]
        ifpgh: Arr[Fin[1], I32],  # type: ignore[valid-type]
        pot: Arr[Fin[s_nd], Fin[s_npbox], Fin[s_nboxes], Real],  # type: ignore[valid-type]
        grad: Arr[  # pyright: ignore[reportInvalidTypeForm]
            Fin[s_nd], Fin[s_ndim], Fin[s_grad_np], Fin[s_grad_nb], Real  # pyright: ignore[reportInvalidTypeForm]
        ],
        hess: Arr[  # pyright: ignore[reportInvalidTypeForm]
            Fin[s_nd], Fin[s_nhess], Fin[s_hess_np], Fin[s_hess_nb], Real  # pyright: ignore[reportInvalidTypeForm]
        ],
        ntarg: Arr[Fin[1], I32],  # type: ignore[valid-type]
        targs: Arr[Fin[s_ndim], Fin[s_ntarg_buf], Real],  # type: ignore[valid-type]
        ifpghtarg: Arr[Fin[1], I32],  # type: ignore[valid-type]
        pote: Arr[Fin[s_nd], Fin[s_pote_nt], Real],  # type: ignore[valid-type]
        grade: Arr[Fin[s_nd], Fin[s_ndim], Fin[s_grade_nt], Real],  # type: ignore[valid-type]
        hesse: Arr[Fin[s_nd], Fin[s_nhess], Fin[s_hesse_nt], Real],  # type: ignore[valid-type]
        tottimeinfo: Arr[Fin[20], Real],  # type: ignore[valid-type]
    ) -> None: ...

    return boxdmk_bdmk


@dataclass(frozen=True)
class BoxDMKForeignLibrary:
    """Loaded Flatiron ``BoxDMK`` library compiled via ``@loopty.foreign``.

    Wraps a :class:`~loopty.backends.foreign_ffi.CompiledForeignFunc` with
    compiled C99 ``CallPlan`` shape, C/Fortran contiguity, and non-aliasing
    entry checks plus honest ``"external-ffi-unverified"`` provenance.
    """

    #: Resolved shared-library path or soname loaded via ``dlopen``.
    library_path: str
    #: Exported foreign linker symbol (e.g. ``"boxdmk_bdmk"`` or ``"bdmk_"``).
    symbol: str
    #: Declarative ``@loopty.foreign`` contract for the bound routine.
    spec: loopty.ForeignFunc
    #: Compiled Loopty ``CallPlan``-checked FFI wrapper.
    compiled: loopty.backends.foreign_ffi.CompiledForeignFunc

    @property
    def boxdmk_bdmk(self) -> loopty.backends.foreign_ffi.CompiledForeignFunc:
        """Compiled ``@loopty.foreign`` callable for ``boxdmk_bdmk``."""
        return self.compiled

    @property
    def evidence(self) -> tuple[str, ...]:
        """Honest Loopty provenance tuple (``("external-ffi-unverified",)``)."""
        return self.compiled.evidence

    def _prepare_kwargs(
        self,
        *,
        nd: int,
        ndim: int,
        eps: float,
        ikernel: int,
        beta: float,
        ipoly: int,
        norder: int,
        npbox: int,
        nboxes: int,
        nlevels: int,
        ltree: int,
        itree: np.ndarray,
        iptr: np.ndarray,
        centers: np.ndarray,
        boxsize: np.ndarray,
        fvals: np.ndarray,
        ifpgh: int,
        pot: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        ntarg: int,
        targs: np.ndarray,
        ifpghtarg: int,
        pote: np.ndarray,
        grade: np.ndarray,
        hesse: np.ndarray,
        tottimeinfo: np.ndarray,
    ) -> dict[str, Any]:
        """Validate scalar-vs-buffer shapes and pack ABI-exact kwargs."""
        if itree.shape != (ltree,):
            raise ValueError(
                f"itree shape {itree.shape} does not match ltree={ltree}"
            )
        if boxsize.shape != (nlevels + 1,):
            raise ValueError(
                f"boxsize shape {boxsize.shape} does not match "
                f"nlevels + 1 = {nlevels + 1}"
            )
        if centers.shape != (ndim, nboxes):
            raise ValueError(
                f"centers shape {centers.shape} does not match "
                f"(ndim, nboxes)={(ndim, nboxes)}"
            )
        if fvals.shape != (nd, npbox, nboxes):
            raise ValueError(
                f"fvals shape {fvals.shape} does not match "
                f"(nd, npbox, nboxes)={(nd, npbox, nboxes)}"
            )
        if pot.shape != (nd, npbox, nboxes):
            raise ValueError(
                f"pot shape {pot.shape} does not match "
                f"(nd, npbox, nboxes)={(nd, npbox, nboxes)}"
            )
        nhess = ndim * (ndim + 1) // 2
        if ifpgh >= 2 and grad.shape != (nd, ndim, npbox, nboxes):
            raise ValueError(
                f"grad shape {grad.shape} does not match "
                f"(nd, ndim, npbox, nboxes)={(nd, ndim, npbox, nboxes)}"
            )
        if ifpgh >= 3 and hess.shape != (nd, nhess, npbox, nboxes):
            raise ValueError(
                f"hess shape {hess.shape} does not match "
                f"(nd, nhess, npbox, nboxes)={(nd, nhess, npbox, nboxes)}"
            )
        if ntarg > 0 and targs.shape[1:] != (ntarg,):
            raise ValueError(
                f"targs trailing extent {targs.shape[1:]} does not match "
                f"ntarg={ntarg}"
            )
        if ntarg > 0 and ifpghtarg >= 1 and pote.shape != (nd, ntarg):
            raise ValueError(
                f"pote shape {pote.shape} does not match (nd, ntarg)={(nd, ntarg)}"
            )
        if ntarg > 0 and ifpghtarg >= 2 and grade.shape != (nd, ndim, ntarg):
            raise ValueError(
                f"grade shape {grade.shape} does not match "
                f"(nd, ndim, ntarg)={(nd, ndim, ntarg)}"
            )
        if ntarg > 0 and ifpghtarg >= 3 and hesse.shape != (nd, nhess, ntarg):
            raise ValueError(
                f"hesse shape {hesse.shape} does not match "
                f"(nd, nhess, ntarg)={(nd, nhess, ntarg)}"
            )

        if self.spec.abi == "fortran":
            return {
                "nd": int(nd),
                "ndim": int(ndim),
                "eps": float(eps),
                "ikernel": int(ikernel),
                "beta": float(beta),
                "ipoly": int(ipoly),
                "norder": int(norder),
                "npbox": int(npbox),
                "nboxes": int(nboxes),
                "nlevels": int(nlevels),
                "ltree": int(ltree),
                "itree": itree,
                "iptr": iptr,
                "centers": centers,
                "boxsize": boxsize,
                "fvals": fvals,
                "ifpgh": int(ifpgh),
                "pot": pot,
                "grad": grad,
                "hess": hess,
                "ntarg": int(ntarg),
                "targs": targs,
                "ifpghtarg": int(ifpghtarg),
                "pote": pote,
                "grade": grade,
                "hesse": hesse,
                "tottimeinfo": tottimeinfo,
            }

        def _i32(val: int) -> np.ndarray:
            return np.array([int(val)], dtype=np.int32)

        def _f64(val: float) -> np.ndarray:
            return np.array([float(val)], dtype=np.float64)

        return {
            "nd": _i32(nd),
            "ndim": _i32(ndim),
            "eps": _f64(eps),
            "ikernel": _i32(ikernel),
            "beta": _f64(beta),
            "ipoly": _i32(ipoly),
            "norder": _i32(norder),
            "npbox": _i32(npbox),
            "nboxes": _i32(nboxes),
            "nlevels": _i32(nlevels),
            "ltree": _i32(ltree),
            "itree": itree,
            "iptr": iptr,
            "centers": centers,
            "boxsize": boxsize,
            "fvals": fvals,
            "ifpgh": _i32(ifpgh),
            "pot": pot,
            "grad": grad,
            "hess": hess,
            "ntarg": _i32(ntarg),
            "targs": targs,
            "ifpghtarg": _i32(ifpghtarg),
            "pote": pote,
            "grade": grade,
            "hesse": hesse,
            "tottimeinfo": tottimeinfo,
        }

    def call(
        self,
        *,
        nd: int,
        ndim: int,
        eps: float,
        ikernel: int,
        beta: float,
        ipoly: int,
        norder: int,
        npbox: int,
        nboxes: int,
        nlevels: int,
        ltree: int,
        itree: np.ndarray,
        iptr: np.ndarray,
        centers: np.ndarray,
        boxsize: np.ndarray,
        fvals: np.ndarray,
        ifpgh: int,
        pot: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        ntarg: int,
        targs: np.ndarray,
        ifpghtarg: int,
        pote: np.ndarray,
        grade: np.ndarray,
        hesse: np.ndarray,
        tottimeinfo: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Invoke ``boxdmk_bdmk`` through Loopty's checked ``CallPlan``."""
        kwargs = self._prepare_kwargs(
            nd=nd,
            ndim=ndim,
            eps=eps,
            ikernel=ikernel,
            beta=beta,
            ipoly=ipoly,
            norder=norder,
            npbox=npbox,
            nboxes=nboxes,
            nlevels=nlevels,
            ltree=ltree,
            itree=itree,
            iptr=iptr,
            centers=centers,
            boxsize=boxsize,
            fvals=fvals,
            ifpgh=ifpgh,
            pot=pot,
            grad=grad,
            hess=hess,
            ntarg=ntarg,
            targs=targs,
            ifpghtarg=ifpghtarg,
            pote=pote,
            grade=grade,
            hesse=hesse,
            tottimeinfo=tottimeinfo,
        )
        return self.compiled(**kwargs)

    def bind(
        self,
        *,
        nd: int,
        ndim: int,
        eps: float,
        ikernel: int,
        beta: float,
        ipoly: int,
        norder: int,
        npbox: int,
        nboxes: int,
        nlevels: int,
        ltree: int,
        itree: np.ndarray,
        iptr: np.ndarray,
        centers: np.ndarray,
        boxsize: np.ndarray,
        fvals: np.ndarray,
        ifpgh: int,
        pot: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        ntarg: int,
        targs: np.ndarray,
        ifpghtarg: int,
        pote: np.ndarray,
        grade: np.ndarray,
        hesse: np.ndarray,
        tottimeinfo: np.ndarray,
    ) -> loopty.backends.foreign_ffi.BoundForeignCall:
        """Bind buffers once and return a reusable Loopty ``BoundForeignCall``."""
        kwargs = self._prepare_kwargs(
            nd=nd,
            ndim=ndim,
            eps=eps,
            ikernel=ikernel,
            beta=beta,
            ipoly=ipoly,
            norder=norder,
            npbox=npbox,
            nboxes=nboxes,
            nlevels=nlevels,
            ltree=ltree,
            itree=itree,
            iptr=iptr,
            centers=centers,
            boxsize=boxsize,
            fvals=fvals,
            ifpgh=ifpgh,
            pot=pot,
            grad=grad,
            hess=hess,
            ntarg=ntarg,
            targs=targs,
            ifpghtarg=ifpghtarg,
            pote=pote,
            grade=grade,
            hesse=hesse,
            tottimeinfo=tottimeinfo,
        )
        return self.compiled.bind(**kwargs)

    def __call__(self, **kwargs: Any) -> dict[str, np.ndarray]:
        """Alias for :meth:`call`."""
        return self.call(**kwargs)


def _normalize_bdmk_kernel(
    kernel: Any, dim: int | None, lam: float | None
) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, str):
        raw = kernel.strip().lower().replace("-", "_")
        if raw not in _BDMK_ALIASES:
            raise ValueError(
                f"Unsupported BoxDMK kernel {kernel!r}; expected 'laplace', "
                "'yukawa', or 'sqrt_laplace'."
            )
        if dim is None:
            raise ValueError("dim must be provided when kernel is given as a string")
        name, k_dim, lam_in = _BDMK_ALIASES[raw], int(dim), lam
    elif isinstance(kernel, (LaplaceDMKKernel, LaplaceKernel)):
        name, k_dim, lam_in = "laplace", int(kernel.dim), None
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
    elif isinstance(kernel, (YukawaDMKKernel, YukawaKernel)):
        name, k_dim = "yukawa", int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_in = (
            float(kernel.lam)
            if (isinstance(kernel, YukawaDMKKernel) and lam is None)
            else lam
        )
    else:
        raise ValueError(
            f"Unsupported BoxDMK kernel {kernel!r}; expected 'laplace', 'yukawa', "
            "'sqrt_laplace', or a matching DMK/Sumpy kernel."
        )

    if k_dim not in (2, 3):
        raise ValueError(f"BoxDMK supports dim in (2, 3), got {k_dim}")
    if name == "yukawa":
        if (
            lam_in is None
            or not math.isfinite(float(lam_in))
            or float(lam_in) <= 0.0
        ):
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return name, k_dim, float(lam_in)
    return name, k_dim, None


def load_boxdmk_library(
    lib_path: str | os.PathLike[str] | None = None,
    *,
    symbol: str = "boxdmk_bdmk",
    abi: Literal["c", "fortran"] = "c",
) -> BoxDMKForeignLibrary:
    """Discover ``libboxdmk`` and bind ``boxdmk_bdmk`` via ``@loopty.foreign``."""
    from loopty.backends.foreign_ffi import compile_foreign_func

    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    raw_override = (
        os.fspath(lib_path)
        if lib_path is not None
        else (os.environ.get("BOXDMK_LIB") or os.environ.get("BDMK_LIB"))
    )
    if raw_override:
        candidates = [raw_override] + (
            [] if raw_override.endswith(suffix) else [raw_override + suffix]
        )
    else:
        candidates = [f"libboxdmk{suffix}", "libboxdmk"]

    probe_spec = build_boxdmk_foreign_spec(symbol=symbol, abi=abi)
    expected_sym = probe_spec.c_symbol

    errors: list[str] = []
    resolved: str | None = None
    for cand in candidates:
        status, err_msg = _probe_shared_library_symbol(cand, expected_sym)
        if status == 0:
            resolved = cand
            break
        if status == 2:
            raise ImportError(
                f"Loaded BoxDMK library {cand!r} does not export symbol "
                f"{expected_sym!r} ({err_msg}). Rebuild Flatiron BoxDMK with "
                "bdmk_c_api.f90 (https://github.com/flatironinstitute/BoxDMK)."
            )
        errors.append(f"{cand}: {err_msg}")

    if resolved is None:
        raise ImportError(
            "Flatiron BoxDMK backend requires the compiled shared library "
            f"'libboxdmk' (tried: {'; '.join(errors)}). Build libboxdmk from "
            "https://github.com/flatironinstitute/BoxDMK and set BOXDMK_LIB "
            "(or BDMK_LIB) to its path, or pass a custom `backend` callable."
        )

    spec = build_boxdmk_foreign_spec(resolved, symbol=symbol, abi=abi)
    compiled = compile_foreign_func(spec, cache=True)
    return BoxDMKForeignLibrary(
        library_path=resolved,
        symbol=spec.c_symbol,
        spec=spec,
        compiled=compiled,
    )


@dataclass(frozen=True)
class BDMKTreeLayout:
    """Flatiron ``BoxDMK`` 1-based Fortran tree structure and node-order maps."""

    #: Spatial dimension (2 or 3).
    ndim: int
    #: Number of 1D Gauss-Legendre nodes per box axis.
    q_order: int
    #: Number of tensor-product nodes per leaf box (``q_order**ndim``).
    npbox: int
    #: Total number of boxes in the tree.
    nboxes: int
    #: Finest tree level (levels run ``0 .. nlevels``).
    nlevels: int
    #: Length of ``itree`` (satisfies ``iptr[7] == ltree + 1``).
    ltree: int
    #: Contiguous ``int32`` 1-based packed Fortran tree array of length ``ltree``.
    itree: np.ndarray
    #: Contiguous ``int32`` length-8 array of 1-based offsets into ``itree``.
    iptr: np.ndarray
    #: Fortran-order ``float64`` array ``(ndim, nboxes)`` of origin-shifted centers.
    centers: np.ndarray
    #: Contiguous ``float64`` array ``(nlevels + 1,)`` of edge lengths per level.
    boxsize: np.ndarray
    #: Physical center of the root box in Volumential coordinates, shape ``(ndim,)``.
    root_center: np.ndarray
    #: Physical edge length of the root box.
    root_extent: float
    #: 0-based index map ``boxtree_box_id -> bdmk_box_index``.
    boxtree_to_bdmk: np.ndarray
    #: 0-based index map ``bdmk_box_index -> boxtree_box_id``.
    bdmk_to_boxtree: np.ndarray
    #: 0-based BDMK box indices of all leaf boxes, shape ``(n_leaves,)``.
    leaf_bdmk_boxes: np.ndarray
    #: ``int64`` ``(n_leaves, npbox)`` map from Fortran leaf nodes to tree indices.
    leaf_f_gather_idx: np.ndarray
    #: Permutation from Volumential user order to tree order, shape ``(n_pts,)``.
    user_source_ids: np.ndarray
    #: Inverse permutation from tree order back to user order, shape ``(n_pts,)``.
    sorted_target_ids: np.ndarray
    #: Total number of quadrature points across all leaf boxes.
    n_pts: int


def boxtree_to_bdmk_tree(
    queue: cl.CommandQueue,
    tree: Any,
    q_order: int | None = None,
) -> BDMKTreeLayout:
    """Convert a Volumential :class:`boxtree.Tree` into a :class:`BDMKTreeLayout`."""
    ndim = int(tree.dimensions)
    if ndim not in (2, 3):
        raise ValueError(f"Flatiron BoxDMK supports dim in (2, 3), got {ndim}")
    nboxes = int(tree.nboxes)
    if nboxes < 1:
        raise ValueError("tree must contain at least one box")

    box_levels = to_host(queue, tree.box_levels).astype(np.int64)
    box_centers = to_host(queue, tree.box_centers).astype(np.float64)
    box_child_ids = to_host(queue, tree.box_child_ids).astype(np.int64)
    box_parent_ids = to_host(queue, tree.box_parent_ids).astype(np.int64)
    box_source_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
    box_source_counts = to_host(
        queue, tree.box_source_counts_nonchild
    ).astype(np.int64)
    root_extent = float(tree.root_extent)

    nlevels = int(np.max(box_levels))
    root_candidates = np.flatnonzero(box_levels == 0)
    if root_candidates.size != 1:
        raise ValueError(
            f"Expected exactly one level-0 root box, found {root_candidates.size}"
        )
    root_center = np.ascontiguousarray(
        box_centers[:, int(root_candidates[0])], dtype=np.float64
    )

    # Sort boxes level-by-level so laddr(2, 0:nlevels) is contiguous and 1-based.
    level_bt_lists: list[np.ndarray] = []
    laddr = np.empty((2, nlevels + 1), dtype=np.int32, order="F")
    cursor = 0
    for lev in range(nlevels + 1):
        bt_ids = np.flatnonzero(box_levels == lev).astype(np.int64)
        level_bt_lists.append(bt_ids)
        cnt = int(bt_ids.size)
        laddr[:, lev] = (cursor + 1, cursor + cnt) if cnt > 0 else (1, 0)
        cursor += cnt

    bdmk_to_boxtree = np.ascontiguousarray(
        np.concatenate(level_bt_lists), dtype=np.int64
    )
    boxtree_to_bdmk = np.empty(nboxes, dtype=np.int64)
    boxtree_to_bdmk[bdmk_to_boxtree] = np.arange(nboxes, dtype=np.int64)

    centers = np.asfortranarray(
        box_centers[:, bdmk_to_boxtree] - root_center[:, None], dtype=np.float64
    )
    boxsize = np.ascontiguousarray(
        [root_extent * (0.5**lev) for lev in range(nlevels + 1)], dtype=np.float64
    )

    mc, mnbors = 1 << ndim, 3**ndim
    # 1-based Fortran pointers:
    # laddr, ilevel, iparent, nchild, ichild, ncoll, coll, ltree+1.
    seg_sizes = (
        2 * (nlevels + 1), nboxes, nboxes, nboxes, mc * nboxes, nboxes,
        mnbors * nboxes,
    )
    iptr = np.empty(8, dtype=np.int32)
    iptr[0] = 1
    iptr[1:] = 1 + np.cumsum(seg_sizes, dtype=np.int32)
    ltree = int(iptr[7] - 1)

    ilevel = box_levels[bdmk_to_boxtree].astype(np.int32)
    iparent = np.full(nboxes, -1, dtype=np.int32)
    nchild = np.zeros(nboxes, dtype=np.int32)
    ichild = np.full((mc, nboxes), -1, dtype=np.int32, order="F")
    for b in range(nboxes):
        bt = int(bdmk_to_boxtree[b])
        if ilevel[b] > 0:
            iparent[b] = int(boxtree_to_bdmk[int(box_parent_ids[bt])]) + 1
        valid = box_child_ids[:, bt][box_child_ids[:, bt] != 0]
        nchild[b] = int(valid.size)
        p_ctr = box_centers[:, bt]
        for bt_ch in valid.tolist():
            c_ctr = box_centers[:, bt_ch]
            slot = sum((1 << d) for d in range(ndim) if c_ctr[d] > p_ctr[d])
            ichild[slot, b] = int(boxtree_to_bdmk[bt_ch]) + 1

    # Same-level colleagues via O(N) integer lattice lookup.
    ncoll = np.zeros(nboxes, dtype=np.int32)
    coll = np.full((mnbors, nboxes), -1, dtype=np.int32, order="F")
    root_min_shifted = np.full(ndim, -0.5 * root_extent, dtype=np.float64)
    offsets = list(itertools.product((-1, 0, 1), repeat=ndim))
    for lev in range(nlevels + 1):
        b_start, b_end = int(laddr[0, lev]) - 1, int(laddr[1, lev])
        if b_end <= b_start:
            continue
        bs = float(boxsize[lev])
        gidxs = np.rint(
            (centers[:, b_start:b_end] - root_min_shifted[:, None]) / bs - 0.5
        ).astype(np.int64)
        coords_lev = [tuple(gidxs[:, i].tolist()) for i in range(b_end - b_start)]
        grid_to_bdmk = {g: b_start + i for i, g in enumerate(coords_lev)}
        for i, gidx in enumerate(coords_lev):
            b = b_start + i
            c_idx = 0
            for delta in offsets:
                key = tuple(g + dg for g, dg in zip(gidx, delta, strict=True))
                nb_b = grid_to_bdmk.get(key)
                if nb_b is not None:
                    coll[c_idx, b] = nb_b + 1
                    c_idx += 1
            ncoll[b] = c_idx

    itree = np.ascontiguousarray(
        np.concatenate(
            [
                laddr.ravel(order="F"),
                ilevel,
                iparent,
                nchild,
                ichild.ravel(order="F"),
                ncoll,
                coll.ravel(order="F"),
            ]
        ),
        dtype=np.int32,
    )

    leaf_bdmk_boxes = np.flatnonzero(nchild == 0).astype(np.int64)
    if leaf_bdmk_boxes.size == 0:
        raise ValueError("tree has no leaf boxes")

    tree_sources = np.ascontiguousarray(
        np.stack(
            [
                to_host(queue, tree.sources[a]).astype(np.float64)
                for a in range(ndim)
            ],
            axis=0,
        )
    )
    n_pts = int(tree_sources.shape[1])

    if q_order is None:
        n_q0 = int(box_source_counts[int(bdmk_to_boxtree[leaf_bdmk_boxes[0]])])
        q_guess = round(n_q0 ** (1.0 / ndim))
        if q_guess**ndim != n_q0:
            raise ValueError(
                f"leaf point count {n_q0} is not a {ndim}D tensor power; "
                "pass q_order explicitly"
            )
        q_int = int(q_guess)
    else:
        q_int = int(q_order)
    if q_int < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")

    q_nodes_1d = np.ascontiguousarray(leggauss(q_int)[0], dtype=np.float64)
    leaf_f_gather_idx = _build_leaf_gather_indices(
        tree_sources,
        bdmk_to_boxtree[leaf_bdmk_boxes],
        box_centers,
        box_levels,
        box_source_starts,
        box_source_counts,
        root_extent,
        q_nodes_1d,
        order="F",
        check_unique=True,
    )

    u_raw = getattr(tree, "user_source_ids", None)
    user_source_ids = (
        to_host(queue, u_raw).astype(np.int64)
        if u_raw is not None
        else np.arange(n_pts, dtype=np.int64)
    )
    # Invert user_source_ids rather than tree.sorted_target_ids (may have ntargets).
    sorted_target_ids = np.empty(n_pts, dtype=np.int64)
    sorted_target_ids[user_source_ids] = np.arange(n_pts, dtype=np.int64)

    return BDMKTreeLayout(
        ndim=ndim,
        q_order=q_int,
        npbox=q_int**ndim,
        nboxes=nboxes,
        nlevels=nlevels,
        ltree=ltree,
        itree=itree,
        iptr=np.ascontiguousarray(iptr, dtype=np.int32),
        centers=centers,
        boxsize=boxsize,
        root_center=root_center,
        root_extent=root_extent,
        boxtree_to_bdmk=boxtree_to_bdmk,
        bdmk_to_boxtree=bdmk_to_boxtree,
        leaf_bdmk_boxes=leaf_bdmk_boxes,
        leaf_f_gather_idx=np.ascontiguousarray(leaf_f_gather_idx, dtype=np.int64),
        user_source_ids=user_source_ids,
        sorted_target_ids=sorted_target_ids,
        n_pts=n_pts,
    )


@dataclass(frozen=True)
class BDMKResult:
    """Structured output returned by :meth:`FlatironBoxDMKSolver.evaluate_full`."""

    #: Volume potential at leaf nodes with shape ``(n_pts,)`` or ``(nd, n_pts)``.
    pot: np.ndarray | pyopencl.array.Array
    #: Optional potential gradient at leaf nodes (``ifpgh >= 2``).
    grad: np.ndarray | pyopencl.array.Array | None = None
    #: Optional potential Hessian at leaf nodes (``ifpgh >= 3``).
    hess: np.ndarray | pyopencl.array.Array | None = None
    #: Optional potential at off-grid targets (``ifpghtarg >= 1``).
    pote: np.ndarray | pyopencl.array.Array | None = None
    #: Optional gradient at off-grid targets (``ifpghtarg >= 2``).
    grade: np.ndarray | pyopencl.array.Array | None = None
    #: Optional Hessian at off-grid targets (``ifpghtarg >= 3``).
    hesse: np.ndarray | pyopencl.array.Array | None = None
    #: Stage timing breakdown reported by ``boxdmk_bdmk``.
    timeinfo: np.ndarray | None = None


class FlatironBoxDMKSolver:
    """Table-free volume-potential solver backed by Flatiron ``BoxDMK``.

    Converts a Volumential :class:`boxtree.Tree` once into Flatiron
    ``BoxDMK``'s 1-based Fortran tree layout (:class:`BDMKTreeLayout`) and
    evaluates single- or multi-RHS 2D/3D Laplace, Yukawa, or square-root
    Laplace volume potentials, gradients, and Hessians without any precomputed
    near-field interaction tables.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        kernel: Any,
        *,
        q_order: int | None = None,
        eps: float = 1e-9,
        lam: float | None = None,
        ipoly: int = 0,
        backend: Callable[..., Any] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        backend_scale: float | str = "auto",
    ) -> None:
        inferred_dim = int(tree.dimensions)
        kernel_name, k_dim, lam_val = _normalize_bdmk_kernel(
            kernel, inferred_dim, lam
        )
        if k_dim != inferred_dim:
            raise ValueError(
                f"kernel dim ({k_dim}) != tree.dimensions ({inferred_dim})"
            )
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val < 8e-13 or eps_val >= 1.0:
            raise ValueError(
                "BoxDMK eps must be finite and in [8e-13, 1.0) "
                f"(upstream bdmk4.f requires eps >= 0.8e-12), got {eps!r}"
            )
        if int(ipoly) != 0:
            raise ValueError(
                "FlatironBoxDMKSolver only supports ipoly=0 (Legendre, matching "
                "Volumential's Gauss-Legendre leaf nodes); Chebyshev (ipoly=1) "
                f"interpolation is not implemented (got ipoly={ipoly!r})."
            )

        self.queue, self.tree = queue, tree
        self.dim, self.kernel_name = k_dim, kernel_name
        self.ikernel = BDMK_KERNEL_IDS[kernel_name]
        self.lam, self.eps, self.ipoly = lam_val, eps_val, int(ipoly)

        if backend_scale == "auto":
            self.backend_scale = float(BDMK_SUMPY_SCALES[(kernel_name, k_dim)])
        elif isinstance(backend_scale, (int, float, np.number)):
            self.backend_scale = float(backend_scale)
        else:
            raise ValueError(
                f"backend_scale must be 'auto' or a float, got {backend_scale!r}"
            )

        self.layout = boxtree_to_bdmk_tree(queue, tree, q_order=q_order)
        self.q_order, self.n_pts = self.layout.q_order, self.layout.n_pts
        self._backend_callable: Callable[..., Any] | None = backend
        self._lib: BoxDMKForeignLibrary | None = (
            None if backend is not None else load_boxdmk_library(lib_path)
        )

    @property
    def evidence(self) -> tuple[str, ...]:
        """Loopty FFI provenance tuple when backed by a compiled foreign library."""
        return self._lib.evidence if self._lib is not None else ()

    def _invoke_bdmk(
        self,
        *,
        nd: int,
        fvals: np.ndarray,
        ifpgh: int,
        pot: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        ntarg: int,
        targs: np.ndarray,
        ifpghtarg: int,
        pote: np.ndarray,
        grade: np.ndarray,
        hesse: np.ndarray,
        timeinfo: np.ndarray,
    ) -> None:
        layout = self.layout
        beta = 0.0 if self.lam is None else float(self.lam)

        if self._backend_callable is not None:
            self._backend_callable(
                nd=nd, ndim=layout.ndim, eps=self.eps, ikernel=self.ikernel,
                beta=beta, ipoly=self.ipoly, norder=layout.q_order,
                npbox=layout.npbox, nboxes=layout.nboxes, nlevels=layout.nlevels,
                ltree=layout.ltree, itree=layout.itree, iptr=layout.iptr,
                centers=layout.centers, boxsize=layout.boxsize, fvals=fvals,
                ifpgh=ifpgh, pot=pot, grad=grad, hess=hess, ntarg=ntarg,
                targs=targs, ifpghtarg=ifpghtarg, pote=pote, grade=grade,
                hesse=hesse, tottimeinfo=timeinfo,
            )
            return

        assert self._lib is not None
        self._lib.call(
            nd=nd,
            ndim=layout.ndim,
            eps=self.eps,
            ikernel=self.ikernel,
            beta=beta,
            ipoly=self.ipoly,
            norder=layout.q_order,
            npbox=layout.npbox,
            nboxes=layout.nboxes,
            nlevels=layout.nlevels,
            ltree=layout.ltree,
            itree=layout.itree,
            iptr=layout.iptr,
            centers=layout.centers,
            boxsize=layout.boxsize,
            fvals=fvals,
            ifpgh=ifpgh,
            pot=pot,
            grad=grad,
            hess=hess,
            ntarg=ntarg,
            targs=targs,
            ifpghtarg=ifpghtarg,
            pote=pote,
            grade=grade,
            hesse=hesse,
            tottimeinfo=timeinfo,
        )

    def _wrap_out(
        self, arr: np.ndarray, *, return_device: bool
    ) -> np.ndarray | pyopencl.array.Array:
        arr_c = np.ascontiguousarray(arr, dtype=np.float64)
        if not return_device:
            return arr_c
        cla_mod = _require_pyopencl_array()
        return cla_mod.to_device(self.queue, arr_c)

    def evaluate_full(
        self,
        density: np.ndarray | pyopencl.array.Array,
        *,
        ifpgh: int = 1,
        targets: np.ndarray | pyopencl.array.Array | None = None,
        ifpghtarg: int = 0,
        in_tree_order: bool = False,
        return_device: bool = True,
    ) -> BDMKResult:
        """Evaluate volume potential, optional derivatives, and off-grid targets."""
        ifpgh_i = int(ifpgh)
        if ifpgh_i not in (1, 2, 3):
            raise ValueError(f"ifpgh must be 1, 2, or 3, got {ifpgh!r}")

        layout = self.layout
        raw_density = to_host(self.queue, density)
        if np.iscomplexobj(raw_density):
            raise ValueError(
                "FlatironBoxDMKSolver only supports real-valued densities, "
                f"got complex dtype {raw_density.dtype}"
            )
        f_host = raw_density.astype(np.float64, copy=False)
        if f_host.ndim == 1:
            if f_host.shape != (layout.n_pts,):
                raise ValueError(
                    f"density must have shape {(layout.n_pts,)}, got {f_host.shape}"
                )
            single_rhs, f_2d = True, f_host[None, :]
        elif f_host.ndim == 2:
            if f_host.shape[1] != layout.n_pts:
                raise ValueError(
                    f"multi-RHS density must have shape (nd, {layout.n_pts}), "
                    f"got {f_host.shape}"
                )
            if f_host.shape[0] < 1:
                raise ValueError("multi-RHS density must have nd >= 1")
            single_rhs, f_2d = False, f_host
        else:
            raise ValueError(f"density must be 1D or 2D, got shape {f_host.shape}")

        nd, ndim = int(f_2d.shape[0]), layout.ndim
        nhess = ndim * (ndim + 1) // 2
        f_tree = f_2d if in_tree_order else f_2d[:, layout.user_source_ids]

        fvals = np.zeros(
            (nd, layout.npbox, layout.nboxes), dtype=np.float64, order="F"
        )
        fvals[:, :, layout.leaf_bdmk_boxes] = f_tree[:, layout.leaf_f_gather_idx.T]

        if targets is not None:
            raw_targets = to_host(self.queue, targets)
            if np.iscomplexobj(raw_targets):
                raise ValueError(
                    "FlatironBoxDMKSolver requires real-valued target coordinates, "
                    f"got complex dtype {raw_targets.dtype}"
                )
            t_host = raw_targets.astype(np.float64, copy=False)
            if t_host.ndim != 2 or t_host.shape[0] != ndim:
                raise ValueError(
                    f"targets must have shape ({ndim}, ntarg), got {t_host.shape}"
                )
            ntarg = int(t_host.shape[1])
            ifpghtarg_i = 1 if int(ifpghtarg) == 0 else int(ifpghtarg)
            if ifpghtarg_i not in (1, 2, 3):
                raise ValueError(
                    f"ifpghtarg must be 0, 1, 2, or 3, got {ifpghtarg!r}"
                )
            if ntarg > 0:
                targs_shifted = np.asfortranarray(
                    t_host - layout.root_center[:, None], dtype=np.float64
                )
            else:
                targs_shifted = np.zeros((ndim, 1), dtype=np.float64, order="F")
                ifpghtarg_i = 0
        else:
            ntarg, ifpghtarg_i = 0, 0
            targs_shifted = np.zeros((ndim, 1), dtype=np.float64, order="F")

        # BoxDMK interpolates target derivatives from leaf grad/hess arrays.
        native_ifpgh = max(ifpgh_i, ifpghtarg_i)

        def _fzeros(
            shape: tuple[int, ...],
            inactive_shape: tuple[int, ...],
            active: bool = True,
        ) -> np.ndarray:
            return np.zeros(
                shape if active else inactive_shape, dtype=np.float64, order="F"
            )

        pot_raw = np.zeros(
            (nd, layout.npbox, layout.nboxes), dtype=np.float64, order="F"
        )
        grad_raw = _fzeros(
            (nd, ndim, layout.npbox, layout.nboxes),
            (nd, ndim, 1, 1),
            native_ifpgh >= 2,
        )
        hess_raw = _fzeros(
            (nd, nhess, layout.npbox, layout.nboxes),
            (nd, nhess, 1, 1),
            native_ifpgh >= 3,
        )
        pote_raw = _fzeros(
            (nd, ntarg), (nd, 1), ntarg > 0 and ifpghtarg_i >= 1
        )
        grade_raw = _fzeros(
            (nd, ndim, ntarg), (nd, ndim, 1), ntarg > 0 and ifpghtarg_i >= 2
        )
        hesse_raw = _fzeros(
            (nd, nhess, ntarg), (nd, nhess, 1), ntarg > 0 and ifpghtarg_i >= 3
        )
        timeinfo = np.zeros(20, dtype=np.float64)

        self._invoke_bdmk(
            nd=nd, fvals=fvals, ifpgh=native_ifpgh, pot=pot_raw, grad=grad_raw,
            hess=hess_raw, ntarg=ntarg, targs=targs_shifted,
            ifpghtarg=ifpghtarg_i, pote=pote_raw, grade=grade_raw,
            hesse=hesse_raw, timeinfo=timeinfo,
        )

        scale = self.backend_scale
        gather_t, leaves = layout.leaf_f_gather_idx.T, layout.leaf_bdmk_boxes

        def _scatter_leaf(
            raw: np.ndarray, n_comp: int | None
        ) -> np.ndarray | pyopencl.array.Array:
            if n_comp is None:
                tree_arr = np.empty((nd, layout.n_pts), dtype=np.float64)
                tree_arr[:, gather_t] = scale * raw[:, :, leaves]
                final = (
                    tree_arr
                    if in_tree_order
                    else tree_arr[:, layout.sorted_target_ids]
                )
            else:
                tree_arr = np.empty((nd, n_comp, layout.n_pts), dtype=np.float64)
                tree_arr[:, :, gather_t] = scale * raw[:, :, :, leaves]
                final = (
                    tree_arr
                    if in_tree_order
                    else tree_arr[:, :, layout.sorted_target_ids]
                )
            return self._wrap_out(
                final[0] if single_rhs else final, return_device=return_device
            )

        def _wrap_targ(
            raw: np.ndarray, active: bool
        ) -> np.ndarray | pyopencl.array.Array | None:
            if not active:
                return None
            scaled = scale * raw
            return self._wrap_out(
                scaled[0] if single_rhs else scaled, return_device=return_device
            )

        return BDMKResult(
            pot=_scatter_leaf(pot_raw, None),
            grad=_scatter_leaf(grad_raw, ndim) if ifpgh_i >= 2 else None,
            hess=_scatter_leaf(hess_raw, nhess) if ifpgh_i >= 3 else None,
            pote=_wrap_targ(pote_raw, ntarg > 0 and ifpghtarg_i >= 1),
            grade=_wrap_targ(grade_raw, ntarg > 0 and ifpghtarg_i >= 2),
            hesse=_wrap_targ(hesse_raw, ntarg > 0 and ifpghtarg_i >= 3),
            timeinfo=timeinfo,
        )

    def evaluate(
        self,
        density: np.ndarray | pyopencl.array.Array,
        *,
        ifpgh: int = 1,
        targets: np.ndarray | pyopencl.array.Array | None = None,
        ifpghtarg: int = 0,
        in_tree_order: bool = False,
        return_device: bool = True,
    ) -> np.ndarray | pyopencl.array.Array | BDMKResult:
        """Evaluate volume potential (returning ``pot`` or :class:`BDMKResult`)."""
        res = self.evaluate_full(
            density,
            ifpgh=ifpgh,
            targets=targets,
            ifpghtarg=ifpghtarg,
            in_tree_order=in_tree_order,
            return_device=return_device,
        )
        return res.pot if (int(ifpgh) == 1 and targets is None) else res


def make_flatiron_bdmk_solver(
    queue: cl.CommandQueue,
    tree: Any,
    kernel: Any,
    **kwargs: Any,
) -> FlatironBoxDMKSolver:
    """Factory constructing a configured :class:`FlatironBoxDMKSolver`."""
    return FlatironBoxDMKSolver(queue, tree, kernel, **kwargs)


__all__ = [
    "BDMK_KERNEL_IDS",
    "BDMK_SUMPY_SCALES",
    "BDMKResult",
    "BDMKTreeLayout",
    "BoxDMKForeignLibrary",
    "FlatironBoxDMKSolver",
    "boxtree_to_bdmk_tree",
    "build_boxdmk_foreign_spec",
    "load_boxdmk_library",
    "make_flatiron_bdmk_solver",
]
