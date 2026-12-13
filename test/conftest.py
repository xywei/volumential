# SPDX-License-Identifier: MIT
"""Shared pytest configuration for the Volumential test suite.

This module owns everything that the whole suite relies on:

* the ``ctx_factory`` fixture (re-exported from :mod:`pyopencl.tools`), which
  parametrizes OpenCL-using tests over the available platforms;
* the ``--longrun`` and ``--full-accuracy`` command line options and the
  corresponding ``longrun`` fixture / ``full_accuracy`` marker, which keep a
  default ``pytest`` run reasonably short;
* the ``slow`` marker, which labels (but does not skip) the handful of tests
  that dominate the wall clock, so that ``-m 'not slow'`` gives a quick run;
* the xfail policy for OpenCL platforms that are known to crash;
* the session-scoped ``table_2d_order1`` near-field table, which is expensive
  enough that every test that needs it shares one build; and
* the cleanup of stray table caches at the end of a session.
"""

import contextlib
from pathlib import Path

import pytest
from filelock import FileLock

# setup the ctx_factory fixture
from pyopencl.tools import (  # noqa: F401
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)

from volumential.table_manager import NearFieldInteractionTableManager as NFTManager


try:
    from _opencl_test_utils import (
        create_fp64_context_or_skip,
        create_table_build_queue_or_skip,
    )
except ImportError:
    from test._opencl_test_utils import (
        create_fp64_context_or_skip,
        create_table_build_queue_or_skip,
    )


#: Markers this suite defines, registered in :func:`pytest_configure` so that
#: they work no matter which configuration file pytest picks up.
SUITE_MARKERS = (
    "full_accuracy: high-cost accuracy and fp64 regression tests, skipped "
    "unless --full-accuracy",
    "slow: tests whose aggregate runtime exceeds roughly 30 s on a CPU OpenCL "
    "backend; they still run by default, deselect them with -m 'not slow'",
)

XFAIL_OPENCL_PLATFORMS = {
    # This Intel OpenCL CPU backend has been observed to core-dump on
    # volumential nearfield/FMM test paths; keep this visible as an xfail
    # until upstream/backend stability is confirmed.
    "Intel(R) OpenCL": (
        "known Intel OpenCL backend crash (core dump) on volumential "
        "nearfield path"
    ),
}

_CTX_FACTORY_XFAIL_REASON_CACHE = {}


def _get_xfail_reason_for_ctx_factory(ctx_factory) -> str | None:
    """Return the xfail reason for `ctx_factory`, or None if it is usable."""
    if ctx_factory in _CTX_FACTORY_XFAIL_REASON_CACHE:
        return _CTX_FACTORY_XFAIL_REASON_CACHE[ctx_factory]

    ctx = ctx_factory()
    platform_names = {dev.platform.name for dev in ctx.devices}
    for name in platform_names:
        if name in XFAIL_OPENCL_PLATFORMS:
            reason = XFAIL_OPENCL_PLATFORMS[name]
            _CTX_FACTORY_XFAIL_REASON_CACHE[ctx_factory] = reason
            return reason

    _CTX_FACTORY_XFAIL_REASON_CACHE[ctx_factory] = None
    return None


def pytest_addoption(parser) -> None:
    """Add extra command line options.

    --longrun  Skip expensive tests unless told otherwise.
    --full-accuracy  Enable very expensive high-accuracy regression tests.

    """
    parser.addoption(
        "--longrun",
        action="store_true",
        dest="longrun",
        default=False,
        help="enable longrundecorated tests",
    )
    parser.addoption(
        "--full-accuracy",
        action="store_true",
        dest="full_accuracy",
        default=False,
        help="enable full_accuracy marked tests",
    )


def pytest_configure(config) -> None:
    """Register this suite's markers.

    ``[tool.pytest.ini_options]`` in ``pyproject.toml`` declares
    ``full_accuracy`` as well; registering here keeps ``--strict-markers`` runs
    working when pytest is pointed at another configuration file, or at none.
    """
    for marker in SUITE_MARKERS:
        config.addinivalue_line("markers", marker)


def pytest_collection_modifyitems(config, items) -> None:
    """Apply the ``full_accuracy`` opt-in and the OpenCL platform xfails."""
    run_full_accuracy = bool(config.getoption("full_accuracy"))

    for item in items:
        if "full_accuracy" in item.keywords and not run_full_accuracy:
            item.add_marker(
                pytest.mark.skip(reason="needs --full-accuracy option to run")
            )

        callspec = getattr(item, "callspec", None)
        if callspec is None or "ctx_factory" not in callspec.params:
            continue

        ctx_factory = callspec.params["ctx_factory"]
        xfail_reason = _get_xfail_reason_for_ctx_factory(ctx_factory)
        if xfail_reason:
            item.add_marker(pytest.mark.xfail(reason=xfail_reason, run=False))


def _remove_quietly(path: Path) -> None:
    """Delete `path` if it exists, ignoring every filesystem error."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def longrun(request):
    """Skip the requesting test unless ``--longrun`` was passed."""
    if not request.config.option.longrun:
        pytest.skip("needs --longrun option to run")


@pytest.fixture(scope="session")
def requires_pypvfmm(request):
    """Skip the requesting test unless :mod:`pypvfmm` is importable."""
    try:
        import pypvfmm  # noqa: F401
    except ImportError:
        pytest.skip("needs pypvfmm to run")


@pytest.fixture(scope="session")
def fp64_queue():
    """Shared fp64-capable OpenCL command queue for the test session."""
    import pyopencl as cl

    return cl.CommandQueue(create_fp64_context_or_skip())


@pytest.fixture(scope="session")
def shared_table_cache(tmp_path_factory):
    """Session-scoped, xdist-safe near-field table cache.

    Returns a callable ``get(dim, kernel_type, q_order, source_box_level=0,
    root_extent=1.0, dtype=np.float64, queue=None, **kwargs) -> table`` backed
    by one SQLite cache per ``(root_extent, dtype)`` in the shared temp root
    and an in-process dictionary so identical tables are built at most once
    across the entire test session.
    """
    import os

    import numpy as np

    basetemp = tmp_path_factory.getbasetemp()
    root_tmp_dir = basetemp.parent if os.environ.get("PYTEST_XDIST_WORKER") else basetemp
    mem_cache = {}
    default_queue = None

    def _get(
        dim,
        kernel_type,
        q_order,
        source_box_level=0,
        *,
        root_extent=1.0,
        dtype=np.float64,
        queue=None,
        **kwargs,
    ):
        nonlocal default_queue
        dtype_name = np.dtype(dtype).name
        key = (
            int(dim),
            str(kernel_type),
            int(q_order),
            int(source_box_level),
            float(root_extent),
            dtype_name,
            tuple(sorted((k, repr(v)) for k, v in kwargs.items())),
        )
        if key in mem_cache:
            return mem_cache[key]

        if queue is None:
            if default_queue is None:
                default_queue = create_table_build_queue_or_skip()
            queue = default_queue

        safe_ext = f"{float(root_extent):.12g}".replace("-", "m").replace(".", "p")
        db_path = root_tmp_dir / f"session-nft-{safe_ext}-{dtype_name}.sqlite"
        with FileLock(str(db_path) + ".lock"):
            with NFTManager(
                str(db_path),
                root_extent=float(root_extent),
                dtype=dtype,
                progress_bar=False,
            ) as mgr:
                table, _ = mgr.get_table(
                    dim,
                    kernel_type,
                    q_order=q_order,
                    source_box_level=source_box_level,
                    queue=queue,
                    **kwargs,
                )
        mem_cache[key] = table
        return table

    return _get


@pytest.fixture(scope="session")
def table_2d_order1(shared_table_cache):
    """A shared 2D order-1 Laplace near-field table."""
    return shared_table_cache(2, "Laplace", q_order=1)


def pytest_sessionfinish(session, exitstatus) -> None:
    """Remove the table caches a run may have left in the working directory.

    Under ``pytest-xdist`` every worker finishes a session of its own, and
    the workers share the working directory, so a worker that ran out of
    tests early would delete caches the others were still using.  Only the
    controller, or a run without workers, cleans up; the controller's session
    ends after the last worker's.
    """
    if hasattr(session.config, "workerinput"):
        return

    for table_file in Path.cwd().glob("*.hdf5"):
        _remove_quietly(table_file)
