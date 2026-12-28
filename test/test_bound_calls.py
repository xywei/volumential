# SPDX-License-Identifier: MIT
"""Stage calls that are bound once and made again on the same arrays."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from volumential._runtime import native_c_backend as ncb


pytestmark = pytest.mark.skipif(
    not ncb.native_c_available(), reason="needs a C99 compiler"
)


def _driver(src: np.ndarray, out: np.ndarray, *, log: list[str], calls: Any = None):
    """Zero *out*, then fill it with the transpose of *src*."""
    on = ncb.call_directly if calls is None else calls.on
    zero = ncb.zero_array_native_c if calls is None else calls.zero
    log.append("driver")
    zero(out)
    knl = ncb._transpose_2d_native_c_kernel(src.dtype.str)
    on(knl)(**dict(zip(knl._inner._term_param_names, (src, out), strict=True)))


def test_later_runs_reuse_the_calls_and_see_new_values() -> None:
    calls = ncb.BoundCalls()
    log: list[str] = []
    src, out = np.arange(12.0).reshape(3, 4), np.full((4, 3), np.nan)
    calls.run(_driver, src, out, log=log)
    np.testing.assert_array_equal(out, src.T)
    src[:] = 7.0 - src
    calls.run(_driver, src, out, log=log)
    np.testing.assert_array_equal(out, src.T)
    assert log == ["driver"]

    other = np.full((4, 3), np.nan)
    calls.run(_driver, src, other, log=log)
    np.testing.assert_array_equal(other, src.T)
    assert log == ["driver", "driver"]


def test_work_that_cannot_be_kept_enters_the_driver_each_time() -> None:
    calls = ncb.BoundCalls()
    log: list[str] = []

    def driver(src: np.ndarray, out: np.ndarray, *, calls: Any) -> None:
        calls.do_not_keep()
        _driver(src, out, log=log, calls=calls)

    src, out = np.arange(6.0).reshape(2, 3), np.empty((3, 2))
    for _ in range(2):
        out.fill(np.nan)
        calls.run(driver, src, out)
        np.testing.assert_array_equal(out, src.T)
    assert log == ["driver", "driver"]


def test_a_failed_first_run_is_not_kept() -> None:
    calls = ncb.BoundCalls()
    log: list[str] = []
    src = np.arange(6.0).reshape(2, 3)
    bad = np.empty((3, 3))
    for _ in range(2):
        with pytest.raises(ValueError):
            calls.run(_driver, src, bad, log=log)
    assert log == ["driver", "driver"]


@pytest.mark.parametrize("tol", [1.0e-3, 1.0e-6])
def test_uniform_solver_repeats_with_other_densities(tol: float) -> None:
    from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM

    def make() -> FastNativeVolumeFMM:
        return FastNativeVolumeFMM(level=3, quad_order=4, kernel="laplace", tol=tol)

    solver = make()
    rng = np.random.default_rng(5)
    f, g = rng.normal(size=(2, solver.n_dof))
    u_f = solver.solve(f)
    u_g = solver.solve(g)
    kept = u_f.copy()
    np.testing.assert_array_equal(solver.solve(f), kept)
    np.testing.assert_array_equal(u_f, kept)
    np.testing.assert_array_equal(make().solve(g), u_g)
