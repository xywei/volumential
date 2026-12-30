# SPDX-License-Identifier: MIT
"""Unit and compiled-stub integration tests for ``@loopty.foreign`` BoxDMK FFI."""

from __future__ import annotations

import ast
import inspect
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from loopty import ForeignFunc
from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL

from volumential.dmk import flatiron_bdmk
from volumential.dmk.flatiron_bdmk import (
    BDMK_SUMPY_SCALES,
    BDMKResult,
    BoxDMKForeignLibrary,
    FlatironBoxDMKSolver,
    build_boxdmk_foreign_spec,
    load_boxdmk_library,
    make_flatiron_bdmk_solver,
)


_STUB_BOXDMK_C = r"""
#include <stddef.h>
#include <stdint.h>

/*
 * Faithful 27-argument C ABI stub matching Flatiron BoxDMK's
 * ``src/bdmk/bdmk_c_api.f90`` (``bind(C, name="boxdmk_bdmk")``).
 *
 * Uses Fortran column-major indexing:
 * - centers(d, b)        = centers[d + ndim * b]
 * - fvals(r, k, b)       = fvals[r + nd * (k + npbox * b)]
 * - pot(r, k, b)         = pot[r + nd * (k + npbox * b)]
 * - grad(r, d, k, b)     = grad[r + nd * (d + ndim * (k + npbox * b))]
 * - hess(r, h, k, b)     = hess[r + nd * (h + nhess * (k + npbox * b))]
 * - targs(d, t)          = targs[d + ndim * t]
 * - pote(r, t)           = pote[r + nd * t]
 * - grade(r, d, t)       = grade[r + nd * (d + ndim * t)]
 * - hesse(r, h, t)       = hesse[r + nd * (h + nhess * t)]
 */
void boxdmk_bdmk(
    const int32_t *nd_p,
    const int32_t *ndim_p,
    const double *eps_p,
    const int32_t *ikernel_p,
    const double *beta_p,
    const int32_t *ipoly_p,
    const int32_t *norder_p,
    const int32_t *npbox_p,
    const int32_t *nboxes_p,
    const int32_t *nlevels_p,
    const int32_t *ltree_p,
    const int32_t *itree,
    const int32_t *iptr,
    const double *centers,
    const double *boxsize,
    const double *fvals,
    const int32_t *ifpgh_p,
    double *pot,
    double *grad,
    double *hess,
    const int32_t *ntarg_p,
    const double *targs,
    const int32_t *ifpghtarg_p,
    double *pote,
    double *grade,
    double *hesse,
    double *tottimeinfo
) {
    const int32_t nd = *nd_p;
    const int32_t ndim = *ndim_p;
    const double eps = *eps_p;
    const int32_t ikernel = *ikernel_p;
    const double beta = *beta_p;
    const int32_t ipoly = *ipoly_p;
    const int32_t norder = *norder_p;
    const int32_t npbox = *npbox_p;
    const int32_t nboxes = *nboxes_p;
    const int32_t nlevels = *nlevels_p;
    const int32_t ltree = *ltree_p;
    const int32_t ifpgh = *ifpgh_p;
    const int32_t ntarg = *ntarg_p;
    const int32_t ifpghtarg = *ifpghtarg_p;
    const int32_t nhess = (ndim * (ndim + 1)) / 2;

    const double kernel_shift = (double)(ikernel + 1) + 0.1 * beta;
    const double box0 = boxsize[0];

    for (int32_t b = 0; b < nboxes; ++b) {
        double c_sum = 0.0;
        for (int32_t d = 0; d < ndim; ++d) {
            c_sum += centers[d + ndim * b];
        }
        for (int32_t k = 0; k < npbox; ++k) {
            for (int32_t r = 0; r < nd; ++r) {
                const int64_t kb = (int64_t)k + (int64_t)npbox * (int64_t)b;
                const int64_t idx = (int64_t)r + (int64_t)nd * kb;
                const double fv = fvals[idx];
                pot[idx] = 2.0 * fv + 0.25 * c_sum + kernel_shift;
                if (ifpgh >= 2) {
                    for (int32_t d = 0; d < ndim; ++d) {
                        const int64_t gidx =
                            (int64_t)r
                            + (int64_t)nd * ((int64_t)d + (int64_t)ndim * kb);
                        grad[gidx] = (double)(d + 1) * fv + centers[d + ndim * b];
                    }
                }
                if (ifpgh >= 3) {
                    for (int32_t h = 0; h < nhess; ++h) {
                        const int64_t hidx =
                            (int64_t)r
                            + (int64_t)nd * ((int64_t)h + (int64_t)nhess * kb);
                        hess[hidx] = (double)(h + 1) * fv - 0.5 * box0;
                    }
                }
            }
        }
    }

    if (ntarg > 0 && ifpghtarg >= 1) {
        for (int32_t t = 0; t < ntarg; ++t) {
            double t_sum = 0.0;
            for (int32_t d = 0; d < ndim; ++d) {
                t_sum += targs[d + ndim * t];
            }
            for (int32_t r = 0; r < nd; ++r) {
                pote[r + nd * t] = (double)(r + 1) * t_sum + kernel_shift;
                if (ifpghtarg >= 2) {
                    for (int32_t d = 0; d < ndim; ++d) {
                        grade[r + nd * (d + ndim * t)] =
                            (double)(r + 1) * targs[d + ndim * t] + (double)(d + 1);
                    }
                }
                if (ifpghtarg >= 3) {
                    for (int32_t h = 0; h < nhess; ++h) {
                        hesse[r + nd * (h + nhess * t)] =
                            (double)((r + 1) * (h + 1)) + 0.1 * t_sum;
                    }
                }
            }
        }
    }

    /* Record verifiable sentinel metadata in tottimeinfo[0..7]. */
    tottimeinfo[0] = 0.125;
    tottimeinfo[1] = eps;
    tottimeinfo[2] = (double)ipoly;
    tottimeinfo[3] = (double)norder;
    tottimeinfo[4] = (double)nlevels;
    tottimeinfo[5] = (double)ltree;
    tottimeinfo[6] = (double)(iptr[7] - 1);
    tottimeinfo[7] = (double)itree[0];
}

/* Direct Fortran-mangled alias (trailing underscore) sharing the exact ABI. */
void bdmk_(
    const int32_t *nd_p,
    const int32_t *ndim_p,
    const double *eps_p,
    const int32_t *ikernel_p,
    const double *beta_p,
    const int32_t *ipoly_p,
    const int32_t *norder_p,
    const int32_t *npbox_p,
    const int32_t *nboxes_p,
    const int32_t *nlevels_p,
    const int32_t *ltree_p,
    const int32_t *itree,
    const int32_t *iptr,
    const double *centers,
    const double *boxsize,
    const double *fvals,
    const int32_t *ifpgh_p,
    double *pot,
    double *grad,
    double *hess,
    const int32_t *ntarg_p,
    const double *targs,
    const int32_t *ifpghtarg_p,
    double *pote,
    double *grade,
    double *hesse,
    double *tottimeinfo
) {
    boxdmk_bdmk(
        nd_p, ndim_p, eps_p, ikernel_p, beta_p, ipoly_p, norder_p, npbox_p,
        nboxes_p, nlevels_p, ltree_p, itree, iptr, centers, boxsize, fvals,
        ifpgh_p, pot, grad, hess, ntarg_p, targs, ifpghtarg_p, pote, grade,
        hesse, tottimeinfo
    );
}
"""

_STUB_NOSYM_C = r"""
int dummy_unrelated_symbol(int x) {
    return x + 1;
}
"""


def _compile_stub_so(tmp_dir: Path, name: str, c_source: str) -> Path:
    """Compile a small C99 shared library into ``tmp_dir`` for FFI tests."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("C compiler not available for compiled-stub FFI test")
    c_path = tmp_dir / f"{name}.c"
    so_path = tmp_dir / f"lib{name}.so"
    c_path.write_text(c_source, encoding="utf-8")
    proc = subprocess.run(
        [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            str(c_path),
            "-o",
            str(so_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Failed to compile {name}:\n{proc.stderr}"
    return so_path


@pytest.fixture(scope="module")
def stub_boxdmk_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compiled stub ``libboxdmk_stub.so`` exporting ``boxdmk_bdmk`` & ``bdmk_``."""
    return _compile_stub_so(
        tmp_path_factory.mktemp("boxdmk_stub"), "boxdmk_stub", _STUB_BOXDMK_C
    )


@pytest.fixture(scope="module")
def stub_nosym_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compiled shared library missing ``boxdmk_bdmk`` for symbol-error tests."""
    return _compile_stub_so(
        tmp_path_factory.mktemp("boxdmk_nosym"), "boxdmk_nosym", _STUB_NOSYM_C
    )


def _sample_bdmk_call_kwargs(
    *,
    nd: int = 2,
    ndim: int = 2,
    norder: int = 3,
    nboxes: int = 5,
    nlevels: int = 1,
    ifpgh: int = 3,
    ntarg: int = 4,
    ifpghtarg: int = 3,
) -> dict[str, object]:
    """Build valid Fortran-ordered inputs and output buffers for stub calls."""
    npbox = norder**ndim
    nhess = ndim * (ndim + 1) // 2
    mc = 1 << ndim
    mnbors = 3**ndim
    seg_sizes = (
        2 * (nlevels + 1),
        nboxes,
        nboxes,
        nboxes,
        mc * nboxes,
        nboxes,
        mnbors * nboxes,
    )
    iptr = np.empty(8, dtype=np.int32)
    iptr[0] = 1
    iptr[1:] = 1 + np.cumsum(seg_sizes, dtype=np.int32)
    ltree = int(iptr[7] - 1)
    itree = np.ones(ltree, dtype=np.int32)
    itree[0] = 7

    rng = np.random.default_rng(1234)
    centers = np.asfortranarray(
        rng.standard_normal((ndim, nboxes)), dtype=np.float64
    )
    boxsize = np.ascontiguousarray(
        [2.0 * (0.5**lev) for lev in range(nlevels + 1)], dtype=np.float64
    )
    fvals = np.asfortranarray(
        rng.standard_normal((nd, npbox, nboxes)), dtype=np.float64
    )
    pot = np.zeros((nd, npbox, nboxes), dtype=np.float64, order="F")
    grad = np.zeros(
        (nd, ndim, npbox, nboxes) if ifpgh >= 2 else (nd, ndim, 1, 1),
        dtype=np.float64,
        order="F",
    )
    hess = np.zeros(
        (nd, nhess, npbox, nboxes) if ifpgh >= 3 else (nd, nhess, 1, 1),
        dtype=np.float64,
        order="F",
    )
    targs = np.asfortranarray(
        rng.standard_normal((ndim, max(ntarg, 1))), dtype=np.float64
    )
    pote = np.zeros(
        (nd, ntarg) if (ntarg > 0 and ifpghtarg >= 1) else (nd, 1),
        dtype=np.float64,
        order="F",
    )
    grade = np.zeros(
        (nd, ndim, ntarg) if (ntarg > 0 and ifpghtarg >= 2) else (nd, ndim, 1),
        dtype=np.float64,
        order="F",
    )
    hesse = np.zeros(
        (nd, nhess, ntarg) if (ntarg > 0 and ifpghtarg >= 3) else (nd, nhess, 1),
        dtype=np.float64,
        order="F",
    )
    tottimeinfo = np.zeros(20, dtype=np.float64)

    return {
        "nd": nd,
        "ndim": ndim,
        "eps": 1e-9,
        "ikernel": 1,
        "beta": 0.0,
        "ipoly": 0,
        "norder": norder,
        "npbox": npbox,
        "nboxes": nboxes,
        "nlevels": nlevels,
        "ltree": ltree,
        "itree": itree,
        "iptr": iptr,
        "centers": centers,
        "boxsize": boxsize,
        "fvals": fvals,
        "ifpgh": ifpgh,
        "pot": pot,
        "grad": grad,
        "hess": hess,
        "ntarg": ntarg,
        "targs": targs,
        "ifpghtarg": ifpghtarg,
        "pote": pote,
        "grade": grade,
        "hesse": hesse,
        "tottimeinfo": tottimeinfo,
    }


def test_flatiron_bdmk_zero_ctypes_and_valid_foreign_contracts() -> None:
    """``flatiron_bdmk.py`` has zero ``ctypes`` imports and exact 27-arg specs."""
    src_path = Path(inspect.getsourcefile(flatiron_bdmk) or "")
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "ctypes"
                assert not alias.name.startswith("ctypes.")
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "ctypes" and not (
                node.module or ""
            ).startswith("ctypes.")
        elif isinstance(node, ast.Name):
            assert node.id != "CDLL"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "CDLL"

    expected_c_abi = (
        "const int32_t *",
        "const int32_t *",
        "const double *",
        "const int32_t *",
        "const double *",
        "const int32_t *",
        "const int32_t *",
        "const int32_t *",
        "const int32_t *",
        "const int32_t *",
        "const int32_t *",
        "const int32_t *",
        "const int32_t *",
        "const double *",
        "const double *",
        "const double *",
        "const int32_t *",
        "double *",
        "double *",
        "double *",
        "const int32_t *",
        "const double *",
        "const int32_t *",
        "double *",
        "double *",
        "double *",
        "double *",
    )
    f_layout_params = {
        "centers",
        "fvals",
        "pot",
        "grad",
        "hess",
        "targs",
        "pote",
        "grade",
        "hesse",
    }

    spec_c = build_boxdmk_foreign_spec(abi="c")
    assert isinstance(spec_c, ForeignFunc)
    assert spec_c.symbol == "boxdmk_bdmk"
    assert spec_c.c_symbol == "boxdmk_bdmk"
    assert spec_c.abi == "c"
    assert spec_c.evidence == FOREIGN_EVIDENCE_LABEL
    assert spec_c.thread_safe is False
    assert spec_c.pure is False
    assert len(spec_c.params) == 27
    assert spec_c.c_abi_param_types() == expected_c_abi
    assert set(spec_c.writes) == {
        "pot",
        "grad",
        "hess",
        "pote",
        "grade",
        "hesse",
        "tottimeinfo",
    }
    for pname in f_layout_params:
        assert spec_c.param_by_name(pname).layout == "F"

    spec_f = build_boxdmk_foreign_spec(symbol="bdmk", abi="fortran")
    assert isinstance(spec_f, ForeignFunc)
    assert spec_f.abi == "fortran"
    assert spec_f.c_symbol == "bdmk_"
    assert spec_f.evidence == FOREIGN_EVIDENCE_LABEL
    assert spec_f.c_abi_param_types() == expected_c_abi
    for pname in f_layout_params:
        assert spec_f.param_by_name(pname).layout == "F"

    with pytest.raises(ValueError, match="Unsupported BoxDMK ABI"):
        build_boxdmk_foreign_spec(abi="rust")  # type: ignore[arg-type]


def test_load_boxdmk_library_graceful_errors_missing_file_and_missing_symbol(
    stub_nosym_so: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing library, bare soname, or missing symbol raises ``ImportError``."""
    monkeypatch.delenv("BOXDMK_LIB", raising=False)
    monkeypatch.delenv("BDMK_LIB", raising=False)

    # 1. Explicit nonexistent path
    with pytest.raises(ImportError, match="flatironinstitute/BoxDMK"):
        load_boxdmk_library("/nonexistent/dir/libboxdmk_missing.so")

    # 2. Bare non-existent soname resolved via dlopen probe (never aborts!)
    with pytest.raises(ImportError, match="BOXDMK_LIB"):
        load_boxdmk_library("libvolumential_definitely_not_installed_boxdmk_12345.so")

    # 3. Valid shared library missing the expected symbol -> helpful ImportError
    with pytest.raises(ImportError, match="does not export symbol 'boxdmk_bdmk'"):
        load_boxdmk_library(stub_nosym_so)


@pytest.mark.parametrize(
    ("symbol", "abi"),
    [
        ("boxdmk_bdmk", "c"),
        ("bdmk", "fortran"),
    ],
)
def test_compiled_stub_execution_provenance_and_bind(
    stub_boxdmk_so: Path, symbol: str, abi: str
) -> None:
    """Execute compiled stub ``.so`` via ``@loopty.foreign`` (C & Fortran ABIs)."""
    lib = load_boxdmk_library(
        stub_boxdmk_so, symbol=symbol, abi=abi  # type: ignore[arg-type]
    )
    assert isinstance(lib, BoxDMKForeignLibrary)
    assert lib.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert lib.compiled.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert lib.boxdmk_bdmk is lib.compiled
    assert "__loopty_entry_check" in lib.compiled.entry_check_c_source

    kw = _sample_bdmk_call_kwargs(
        nd=2, ndim=2, norder=3, nboxes=5, ifpgh=3, ntarg=4, ifpghtarg=3
    )
    res = lib.call(**kw)  # type: ignore[arg-type]
    assert res["pot"] is kw["pot"]

    fvals = kw["fvals"]
    centers = kw["centers"]
    boxsize = kw["boxsize"]
    targs = kw["targs"]
    assert isinstance(fvals, np.ndarray)
    assert isinstance(centers, np.ndarray)
    assert isinstance(boxsize, np.ndarray)
    assert isinstance(targs, np.ndarray)

    # Verify exact Fortran-order numerical outputs computed by the compiled C stub
    c_sum = np.sum(centers, axis=0)  # (nboxes,)
    expected_pot = 2.0 * fvals + 0.25 * c_sum[None, None, :] + 2.0
    np.testing.assert_allclose(kw["pot"], expected_pot, rtol=1e-14, atol=1e-14)

    grad = kw["grad"]
    hess = kw["hess"]
    pote = kw["pote"]
    grade = kw["grade"]
    hesse = kw["hesse"]
    tinfo = kw["tottimeinfo"]
    assert isinstance(grad, np.ndarray) and isinstance(hess, np.ndarray)
    assert isinstance(pote, np.ndarray) and isinstance(grade, np.ndarray)
    assert isinstance(hesse, np.ndarray) and isinstance(tinfo, np.ndarray)

    for d in range(2):
        np.testing.assert_allclose(
            grad[:, d, :, :],
            (d + 1) * fvals + centers[d][None, None, :],
            rtol=1e-14,
            atol=1e-14,
        )
    for h in range(3):
        np.testing.assert_allclose(
            hess[:, h, :, :],
            (h + 1) * fvals - 0.5 * boxsize[0],
            rtol=1e-14,
            atol=1e-14,
        )
    t_sum = np.sum(targs, axis=0)
    for r in range(2):
        np.testing.assert_allclose(
            pote[r, :], (r + 1) * t_sum + 2.0, rtol=1e-14, atol=1e-14
        )
        for d in range(2):
            np.testing.assert_allclose(
                grade[r, d, :],
                (r + 1) * targs[d, :] + (d + 1),
                rtol=1e-14,
                atol=1e-14,
            )
        for h in range(3):
            np.testing.assert_allclose(
                hesse[r, h, :],
                (r + 1) * (h + 1) + 0.1 * t_sum,
                rtol=1e-14,
                atol=1e-14,
            )

    assert tinfo[0] == pytest.approx(0.125)
    assert tinfo[1] == pytest.approx(1e-9)
    assert tinfo[3] == pytest.approx(3.0)
    assert tinfo[5] == pytest.approx(float(kw["ltree"]))
    assert tinfo[6] == pytest.approx(float(kw["ltree"]))
    assert tinfo[7] == pytest.approx(7.0)

    # Zero-copy .bind() + buffer replacement
    pot2 = np.zeros_like(kw["pot"], order="F")
    bound = lib.bind(**kw)  # type: ignore[arg-type]
    assert bound.evidence == (FOREIGN_EVIDENCE_LABEL,)
    bound(pot=pot2)
    np.testing.assert_allclose(pot2, expected_pot, rtol=1e-14, atol=1e-14)


def test_compiled_callplan_rejects_wrong_order_shape_dtype_readonly_and_aliasing(
    stub_boxdmk_so: Path,
) -> None:
    """Loopty compiled C99 ``CallPlan`` rejects contract violations cleanly."""
    lib = load_boxdmk_library(stub_boxdmk_so)

    # 1. C-contiguous (non-F) array passed to Fortran-order buffer -> rejected!
    kw_c_fvals = _sample_bdmk_call_kwargs()
    kw_c_fvals["fvals"] = np.ascontiguousarray(kw_c_fvals["fvals"])
    with pytest.raises(ValueError, match="expected Fortran-contiguous"):
        lib.call(**kw_c_fvals)  # type: ignore[arg-type]

    kw_c_centers = _sample_bdmk_call_kwargs()
    kw_c_centers["centers"] = np.ascontiguousarray(kw_c_centers["centers"])
    with pytest.raises(ValueError, match="expected Fortran-contiguous"):
        lib.call(**kw_c_centers)  # type: ignore[arg-type]

    kw_c_pot = _sample_bdmk_call_kwargs()
    kw_c_pot["pot"] = np.ascontiguousarray(kw_c_pot["pot"])
    with pytest.raises(ValueError, match="expected Fortran-contiguous"):
        lib.call(**kw_c_pot)  # type: ignore[arg-type]

    # 2. Wrong shape / extent mismatch (both scalar-checked and C99 CallPlan-checked)
    kw_bad_iptr = _sample_bdmk_call_kwargs()
    kw_bad_iptr["iptr"] = np.ones(7, dtype=np.int32)
    with pytest.raises(ValueError, match="shape/extent mismatch"):
        lib.call(**kw_bad_iptr)  # type: ignore[arg-type]

    kw_bad_tinfo = _sample_bdmk_call_kwargs()
    kw_bad_tinfo["tottimeinfo"] = np.zeros(10, dtype=np.float64)
    with pytest.raises(ValueError, match="shape/extent mismatch"):
        lib.call(**kw_bad_tinfo)  # type: ignore[arg-type]

    kw_bad_targs = _sample_bdmk_call_kwargs(ndim=2)
    kw_bad_targs["targs"] = np.zeros((3, 4), dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="shape/extent mismatch"):
        lib.call(**kw_bad_targs)  # type: ignore[arg-type]

    kw_bad_pot = _sample_bdmk_call_kwargs(nboxes=5)
    kw_bad_pot["pot"] = np.zeros((2, 9, 4), dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="pot shape"):
        lib.call(**kw_bad_pot)  # type: ignore[arg-type]

    # Active derivative / target buffers cannot be undersized when requested
    kw_bad_grad = _sample_bdmk_call_kwargs(nd=2, ndim=2, ifpgh=2)
    kw_bad_grad["grad"] = np.zeros((2, 2, 1, 1), dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="grad shape"):
        lib.call(**kw_bad_grad)  # type: ignore[arg-type]

    kw_bad_targs_nt = _sample_bdmk_call_kwargs(nd=2, ndim=2, ntarg=4, ifpghtarg=1)
    kw_bad_targs_nt["targs"] = np.zeros((2, 2), dtype=np.float64, order="F")
    with pytest.raises(ValueError, match="targs trailing extent"):
        lib.call(**kw_bad_targs_nt)  # type: ignore[arg-type]

    # 3. Wrong dtype rejected cleanly
    kw_bad_dt = _sample_bdmk_call_kwargs()
    kw_bad_dt["itree"] = kw_bad_dt["itree"].astype(np.int64)  # type: ignore[union-attr]
    with pytest.raises(TypeError, match="dtype"):
        lib.call(**kw_bad_dt)  # type: ignore[arg-type]

    # 4. Read-only output buffer rejected cleanly
    kw_ro = _sample_bdmk_call_kwargs()
    ro_pot = np.zeros_like(kw_ro["pot"], order="F")
    ro_pot.setflags(write=False)
    kw_ro["pot"] = ro_pot
    with pytest.raises(ValueError, match="read-only ndarray"):
        lib.call(**kw_ro)  # type: ignore[arg-type]

    # 5. Aliased output & input buffer rejected by compiled C99 overlap check!
    kw_alias = _sample_bdmk_call_kwargs()
    kw_alias["pot"] = kw_alias["fvals"]
    with pytest.raises(ValueError, match="overlapping aliased buffers"):
        lib.call(**kw_alias)  # type: ignore[arg-type]


@pytest.mark.parametrize("dim", [2, 3])
def test_flatiron_solver_end_to_end_with_compiled_stub_so(
    fp64_queue, stub_boxdmk_so: Path, monkeypatch: pytest.MonkeyPatch, dim: int
) -> None:
    """Run ``FlatironBoxDMKSolver`` end-to-end against compiled stub ``.so``."""
    from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info

    q = 3
    level = 2 if dim == 2 else 1
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=-1.0, b=1.0, queue=fp64_queue)
    q_pts, _, tree, _ = build_geometry_info(
        fp64_queue.context, fp64_queue, dim, q, mesh, a=-1.0, b=1.0
    )
    n_pts = int(q_pts[0].shape[0])

    monkeypatch.setenv("BOXDMK_LIB", str(stub_boxdmk_so))
    monkeypatch.delenv("BDMK_LIB", raising=False)

    solver = make_flatiron_bdmk_solver(
        fp64_queue,
        tree,
        "laplace",
        q_order=q,
        eps=1e-9,
    )
    assert isinstance(solver, FlatironBoxDMKSolver)
    assert solver.evidence == (FOREIGN_EVIDENCE_LABEL,)

    rng = np.random.default_rng(77 + dim)
    f1 = rng.standard_normal(n_pts)
    f2 = rng.standard_normal(n_pts)
    f_multi = np.stack([f1, f2], axis=0)
    targs = rng.uniform(-0.5, 0.5, size=(dim, 3))

    # Single-RHS ifpgh=1 (verifies inactive full-rank Fortran buffers pass CallPlan)
    pot1 = solver.evaluate(f1, return_device=False)
    assert isinstance(pot1, np.ndarray)
    assert pot1.shape == (n_pts,)
    assert np.all(np.isfinite(pot1))

    # Multi-RHS ifpgh=3 + off-grid targets ifpghtarg=3
    res = solver.evaluate(
        f_multi,
        ifpgh=3,
        targets=targs,
        ifpghtarg=3,
        return_device=False,
    )
    assert isinstance(res, BDMKResult)
    scale = BDMK_SUMPY_SCALES[("laplace", dim)]
    nhess = dim * (dim + 1) // 2
    assert res.pot.shape == (2, n_pts)
    assert res.grad is not None and res.grad.shape == (2, dim, n_pts)
    assert res.hess is not None and res.hess.shape == (2, nhess, n_pts)
    assert res.pote is not None and res.pote.shape == (2, 3)
    assert res.grade is not None and res.grade.shape == (2, dim, 3)
    assert res.hesse is not None and res.hesse.shape == (2, nhess, 3)
    assert res.timeinfo is not None and res.timeinfo[0] == pytest.approx(0.125)

    # Verify target potential matches stub formula scaled by BDMK_SUMPY_SCALES
    t_shifted = targs - solver.layout.root_center[:, None]
    t_sum = np.sum(t_shifted, axis=0)
    for r in range(2):
        np.testing.assert_allclose(
            res.pote[r],
            scale * ((r + 1) * t_sum + 2.0),
            rtol=1e-13,
            atol=1e-14,
        )
