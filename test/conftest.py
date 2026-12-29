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
* the xfail policy for OpenCL platforms that are known to crash; and
* the session-scoped ``table_2d_order1`` near-field table, which is expensive
  enough that every test that needs it shares one build.
"""

import contextlib
import ctypes
import gc
import inspect
import os
import sys
from collections import OrderedDict

import pytest
from filelock import FileLock

# setup the ctx_factory fixture
from pyopencl.tools import (  # noqa: F401
    pytest_generate_tests_for_pyopencl as pytest_generate_tests,
)


# Bounded in-memory table caches registered by ``shared_table_cache`` so module
# teardown can evict heavy near-field tables while SQLite keeps fast reloads.
_MAX_IN_MEMORY_TABLES = 6
_REGISTERED_MEM_CACHES: list[OrderedDict] = []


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
        "known Intel OpenCL backend crash (core dump) on volumential nearfield path"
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


@pytest.fixture(scope="session")
def longrun(request):
    """Skip the requesting test unless ``--longrun`` was passed."""
    if not request.config.option.longrun:
        pytest.skip("needs --longrun option to run")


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
    by one SQLite cache per ``(root_extent, dtype, builder)`` in the shared
    temp root and an in-process dictionary so identical tables are built at
    most once across the entire test session.

    A request that names a ``builder`` other than ``"auto"`` gets a cache
    file of its own.  The manager keeps one record per table slot, and it
    serves a request without a ``build_config`` whatever Duffy configuration
    built the record.  In a shared file a ``builder="duffy"`` comparison
    table could be one that another test built with a coarser
    ``build_config``, and one for a slot that holds the identity-built record
    the automatic requests of other tests load would not be stored, so every
    worker would build it again.
    """
    import os

    import numpy as np

    from volumential.tables.cache import (
        NearFieldInteractionTableManager as NFTManager,
    )

    basetemp = tmp_path_factory.getbasetemp()
    root_tmp_dir = (
        basetemp.parent if os.environ.get("PYTEST_XDIST_WORKER") else basetemp
    )
    mem_cache: OrderedDict = OrderedDict()
    _REGISTERED_MEM_CACHES.append(mem_cache)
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
            mem_cache.move_to_end(key)
            return mem_cache[key]

        if queue is None:
            if default_queue is None:
                default_queue = create_table_build_queue_or_skip()
            queue = default_queue

        safe_ext = f"{float(root_extent):.12g}".replace("-", "m").replace(".", "p")
        builder = kwargs.get("builder", "auto")
        suffix = "" if builder == "auto" else f"-{builder}"
        db_path = (
            root_tmp_dir / f"session-nft-{safe_ext}-{dtype_name}{suffix}.sqlite"
        )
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
        while len(mem_cache) > _MAX_IN_MEMORY_TABLES:
            mem_cache.popitem(last=False)
        return table

    return _get


_RSS_TRIM_THRESHOLD_MIB = 2200
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _current_rss_mib() -> float:
    """Return current process RSS in MiB on Linux, or 0.0 elsewhere."""
    if sys.platform != "linux":
        return 0.0
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        return (pages * _PAGE_SIZE) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux, if available."""
    if sys.platform != "linux":
        return
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _clear_in_memory_kernel_and_operator_caches() -> None:
    """Evict in-memory Loopty and solver caches while keeping disk caches."""
    # Loopty 0.16 in-memory ISL fact and build-cache maps (disk caches and
    # weak-keyed OpenCL context caches for the shared session queue remain).
    for mod_name, attrs in (
        ("loopty.verify.decided", ("_KNOWN",)),
        ("loopty.backends.build_cache", ("_MEMORY_CACHE", "_TERM_DIGEST_CACHE")),
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for attr in attrs:
            obj = getattr(mod, attr, None)
            if obj is not None and hasattr(obj, "clear"):
                with contextlib.suppress(Exception):
                    obj.clear()

    # Volumential Native-C in-memory caches (Tier-4 disk cache reloads in ~10ms).
    ncb = sys.modules.get("volumential._runtime.native_c_backend")
    if ncb is not None and hasattr(ncb, "clear_native_c_cache"):
        with contextlib.suppress(Exception):
            ncb.clear_native_c_cache(remove_disk=False)

    # Clear module-level lru_cache and compiled OpenCL caches in heavy FMM/DMK
    # submodules so unrelated test modules do not accumulate GBs of cached
    # basis/operator matrices and PoCL binaries on a single xdist worker.
    prefixes = (
        "volumential.fmm.",
        "volumential.dmk.",
        "volumential._runtime.schedule",
    )
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith(prefixes):
            continue
        for attr_name, obj in list(vars(mod).items()):
            # Use getattr_static so lazy objects like loopty @kernel instances
            # do not trigger __getattr__ / IR tracing during teardown.
            if inspect.getattr_static(obj, "cache_clear", None) is not None:
                cc = getattr(obj, "cache_clear", None)
                if callable(cc):
                    with contextlib.suppress(Exception):
                        cc()
            elif attr_name in (
                "_COMPILED_CACHE",
                "_OPENCL_COMPILED_CACHE",
                "_GPU_CYCLIC_CL_CACHE",
                "_RSR_GPU_COMPILED_CACHE",
            ) and isinstance(obj, dict):
                with contextlib.suppress(Exception):
                    obj.clear()


def _reclaim_now() -> None:
    """Evict heavy in-memory caches, collect garbage, and trim heap arenas."""
    for cache in _REGISTERED_MEM_CACHES:
        while len(cache) > 2:
            cache.popitem(last=False)
    _clear_in_memory_kernel_and_operator_caches()
    gc.collect()
    _malloc_trim()


@pytest.fixture(scope="module", autouse=True)
def _reclaim_module_memory():
    """Evict heavy in-memory caches and trim heap pages between test modules.

    Prevents unbounded RSS accumulation across large Linux CI runs while
    leaving SQLite-backed near-field table files and Loopty's on-disk
    compiled kernel caches intact for fast reuse.
    """
    yield
    _reclaim_now()


@pytest.fixture(scope="function", autouse=True)
def _reclaim_high_rss_after_test():
    """Run GC and heap trim mid-module if a worker crosses the RSS threshold.

    Evicts in-memory near-field table references (SQLite files remain on disk
    for fast reload) while leaving compiled OpenCL and operator caches intact
    so hot parametrized suites do not pay repeated compilation time.
    """
    yield
    if _current_rss_mib() > _RSS_TRIM_THRESHOLD_MIB:
        for cache in _REGISTERED_MEM_CACHES:
            cache.clear()
        gc.collect()
        _malloc_trim()


@pytest.fixture(scope="session")
def table_2d_order1(shared_table_cache):
    """A shared 2D order-1 Laplace near-field table."""
    return shared_table_cache(2, "Laplace", q_order=1)
