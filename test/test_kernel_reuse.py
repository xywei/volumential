"""Generated kernels are reused across calls instead of rebuilt per call.

Covers the List 1 evaluator a wrangler keeps between ``eval_direct`` calls,
the box-to-point interpolation kernel of
:func:`~volumential.volume_fmm.interpolate_volume_potential`, and the fused
Duffy table program, whose entry count is a launch argument.
"""

from functools import partial

import numpy as np
import pytest

import pyopencl.array as cla
from pytools import memoize_method


try:
    from _opencl_test_utils import create_table_build_queue_or_skip
except ImportError:
    from test._opencl_test_utils import create_table_build_queue_or_skip


# {{{ List 1 evaluator key (no OpenCL)


def test_list1_evaluator_key_covers_every_constructor_input():
    from sumpy.kernel import LaplaceKernel

    from volumential.list1 import NearFieldFromCSR
    from volumential.wranglers.list1_evaluators import list1_evaluator_key

    shapes = {"n_tables": 1, "n_q_points": 4, "n_table_entries": 10, "n_cases": 9}

    def key(**overrides):
        args = {
            "out_kernel": LaplaceKernel(2),
            "table_data_shapes": dict(shapes),
            "potential_kind": 1,
            "extra_kwargs": {},
        }
        args.update(overrides)
        return list1_evaluator_key(NearFieldFromCSR, **args)

    # Equal inputs built separately give one key.
    assert key() == key()
    assert hash(key()) == hash(key())

    # Each input that the evaluator reads changes the key, including the
    # table sizes and the warning tolerance, which do not enter
    # ``NearFieldFromCSR.get_cache_key`` but are passed at launch.
    different = [
        key(out_kernel=LaplaceKernel(3)),
        key(potential_kind=2),
        key(table_data_shapes={**shapes, "n_table_entries": 11}),
        key(table_data_shapes={**shapes, "n_cases": 8}),
        key(table_data_shapes={**shapes, "reconstruction_kind": "signed-arithmetic-orbit"}),
        key(extra_kwargs={"case_encoding_warn_tol": 1e-3}),
        key(extra_kwargs={"list1_target_batch_size": 2}),
        key(extra_kwargs={"infer_kernel_scaling": False}),
    ]
    assert len({key(), *different}) == 1 + len(different)

    # Values that compare equal across types stay apart.
    assert key(extra_kwargs={"case_encoding_bias": 1}) != key(
        extra_kwargs={"case_encoding_bias": 1.0}
    )


def test_get_list1_evaluator_reuses_and_bounds_the_cache():
    from types import SimpleNamespace

    from sumpy.kernel import LaplaceKernel

    from volumential.wranglers.list1_evaluators import (
        LIST1_EVALUATOR_CACHE_MAX,
        get_list1_evaluator,
    )

    wrangler = SimpleNamespace()
    shapes = {"n_tables": 2, "n_q_points": 4, "n_table_entries": 10}

    def get(**extra_kwargs):
        return get_list1_evaluator(
            wrangler,
            LaplaceKernel(2),
            dict(shapes),
            potential_kind=1,
            extra_kwargs=extra_kwargs,
        )

    first = get()
    assert get() is first
    assert get(case_encoding_warn_tol=1e-3) is not first
    assert get() is first

    for size in range(2, LIST1_EVALUATOR_CACHE_MAX + 2):
        get(list1_target_batch_size=size)
    assert len(wrangler._list1_evaluators) == LIST1_EVALUATOR_CACHE_MAX
    # The least recently used entry went first.
    assert get() is not first


def test_get_list1_evaluator_does_not_keep_unhashable_inputs():
    from types import SimpleNamespace

    from sumpy.kernel import LaplaceKernel

    from volumential.wranglers.list1_evaluators import get_list1_evaluator

    class Unhashable:
        __hash__ = None

    wrangler = SimpleNamespace()

    def get():
        return get_list1_evaluator(
            wrangler,
            LaplaceKernel(2),
            {"n_tables": 2, "n_q_points": 4, "n_table_entries": 10},
            potential_kind=1,
            extra_kwargs={"opaque": Unhashable()},
        )

    assert get() is not get()
    assert not getattr(wrangler, "_list1_evaluators", None)


# }}}


# {{{ List 1 evaluator reuse on a wrangler


def _laplace_2d_list1_setup(queue, table_dir, backend):
    import volumential.meshgen as mg
    from volumential.nearfield_potential_table import DuffyBuildConfig
    from volumential.table_manager import NearFieldInteractionTableManager

    dim, q_order = 2, 2
    ctx = queue.context
    mesh = mg.MeshGen2D(q_order, 3, -1.0, 1.0, queue=queue)
    _, _, tree, trav = mg.build_geometry_info(
        ctx, queue, dim, q_order, mesh, bbox=np.array([[-1.0, 1.0]] * dim)
    )

    with NearFieldInteractionTableManager(
        str(table_dir / "nft-kernel-reuse.sqlite"), progress_bar=False
    ) as tm:
        table, _ = tm.get_table(
            dim,
            "Laplace",
            q_order,
            queue=queue,
            build_config=DuffyBuildConfig(
                radial_rule="tanh-sinh-fast",
                regular_quad_order=8,
                radial_quad_order=21,
            ),
        )

    from sumpy.kernel import LaplaceKernel

    knl = LaplaceKernel(dim)
    if backend == "sumpy":
        from sumpy.expansion import DefaultExpansionFactory

        from volumential.expansion_wrangler_fpnd import (
            FPNDExpansionWrangler,
            FPNDTreeIndependentDataForWrangler,
        )

        expn_factory = DefaultExpansionFactory()
        tree_indep = FPNDTreeIndependentDataForWrangler(
            ctx,
            partial(expn_factory.get_multipole_expansion_class(knl), knl),
            partial(expn_factory.get_local_expansion_class(knl), knl),
            [knl],
            exclude_self=True,
        )
        wrangler = FPNDExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=trav,
            near_field_table=table,
            dtype=np.float64,
            fmm_level_to_order=lambda kernel, kernel_args, tree, lev: 4,
            quad_order=q_order,
        )
    else:
        pytest.importorskip("pyfmmlib")
        from volumential.expansion_wrangler_fpnd import (
            FPNDFMMLibExpansionWrangler,
            FPNDFMMLibTreeIndependentDataForWrangler,
        )

        tree_indep = FPNDFMMLibTreeIndependentDataForWrangler(
            ctx, None, None, [knl], exclude_self=True
        )
        wrangler = FPNDFMMLibExpansionWrangler(
            tree_indep,
            queue,
            tree,
            [table],
            np.complex128,
            lambda kernel, kernel_args, tree_, lev: 4,
            q_order,
            traversal=trav,
        )

    rng = np.random.default_rng(1208)
    mode_coefs = cla.to_device(queue, rng.standard_normal(tree.nsources))
    return wrangler, trav, mode_coefs


def _list1_potential(wrangler, trav, mode_coefs, queue):
    pot, _ = wrangler.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        mode_coefs,
    )
    # The FMMLib wrangler returns a single output without the object array.
    if isinstance(pot, np.ndarray) and pot.dtype == object:
        (pot,) = pot
    if isinstance(pot, cla.Array):
        pot = pot.get(queue)
    return np.array(pot, copy=True)


def _count_list1_kernel_fetches(monkeypatch):
    """Record each evaluator that fetches its kernel, once per evaluator.

    The wrapper is memoized like the method it replaces, so a reused
    evaluator is recorded once however often it is called.
    """
    from volumential.list1 import NearFieldFromCSR

    fetched = []
    original = NearFieldFromCSR.get_cached_optimized_kernel

    @memoize_method
    def counting(self, **kwargs):
        fetched.append(self)
        return original(self, **kwargs)

    monkeypatch.setattr(NearFieldFromCSR, "get_cached_optimized_kernel", counting)
    return fetched


@pytest.mark.parametrize("backend", ["sumpy", "fmmlib"])
def test_eval_direct_builds_the_list1_evaluator_once(backend, tmp_path, monkeypatch):
    queue = create_table_build_queue_or_skip()
    wrangler, trav, mode_coefs = _laplace_2d_list1_setup(queue, tmp_path, backend)
    wrangler.list1_extra_kwargs = {"list1_backend": "csr"}
    fetched = _count_list1_kernel_fetches(monkeypatch)

    first = _list1_potential(wrangler, trav, mode_coefs, queue)
    second = _list1_potential(wrangler, trav, mode_coefs, queue)

    assert len(fetched) == 1
    assert len(wrangler._list1_evaluators) == 1
    (evaluator,) = wrangler._list1_evaluators.values()
    assert evaluator is fetched[0]
    # One executor for the queue's context, kept across both calls.
    assert list(evaluator._executors) == [queue.context]
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(second, first)


def test_changed_list1_extra_kwargs_build_a_new_evaluator(tmp_path, monkeypatch):
    queue = create_table_build_queue_or_skip()
    wrangler, trav, mode_coefs = _laplace_2d_list1_setup(queue, tmp_path, "sumpy")
    wrangler.list1_extra_kwargs = {"list1_backend": "csr"}
    fetched = _count_list1_kernel_fetches(monkeypatch)

    default = _list1_potential(wrangler, trav, mode_coefs, queue)
    assert len(fetched) == 1

    # A launch-only input: the kernel is the same, the evaluator is not.
    wrangler.list1_extra_kwargs = {"list1_backend": "csr", "case_encoding_warn_tol": 0.25}
    with_tol = _list1_potential(wrangler, trav, mode_coefs, queue)
    assert len(fetched) == 2
    assert fetched[1] is not fetched[0]
    assert fetched[1].extra_kwargs["case_encoding_warn_tol"] == 0.25

    # Back to the defaults: the first evaluator is used again.
    wrangler.list1_extra_kwargs = {"list1_backend": "csr"}
    again = _list1_potential(wrangler, trav, mode_coefs, queue)
    assert len(fetched) == 2
    assert len(wrangler._list1_evaluators) == 2

    np.testing.assert_array_equal(with_tol, default)
    np.testing.assert_array_equal(again, default)


# }}}


# {{{ box-to-point interpolation kernel


def test_volume_interpolation_kernel_is_built_once_per_key():
    from volumential.volume_fmm import _get_volume_interpolation_kernel

    f8 = np.dtype(np.float64)
    _get_volume_interpolation_kernel.cache_clear()
    first = _get_volume_interpolation_kernel(2, 3, f8, f8, f8)
    assert _get_volume_interpolation_kernel(2, 3, f8, f8, f8) is first
    assert _get_volume_interpolation_kernel.cache_info().misses == 1

    other = _get_volume_interpolation_kernel(2, 4, f8, f8, f8)
    assert other is not first
    assert _get_volume_interpolation_kernel.cache_info().misses == 2

    # dim and q_order are fixed in the kernel, as before.
    arg_names = set(first.default_entrypoint.arg_dict)
    assert not {"dim", "q_order"} & arg_names
    assert {"n_points", "n_box_modes_expected", "p_out"} <= arg_names


def test_interpolate_volume_potential_reuses_its_kernel(tmp_path):
    from volumential.volume_fmm import (
        _get_volume_interpolation_kernel,
        interpolate_volume_potential,
    )

    queue = create_table_build_queue_or_skip()
    wrangler, trav, _ = _laplace_2d_list1_setup(queue, tmp_path, "sumpy")
    tree = wrangler.tree

    rng = np.random.default_rng(31)
    targets = rng.uniform(-0.9, 0.9, size=(2, 50))
    target_points = np.empty(2, dtype=object)
    for iaxis in range(2):
        target_points[iaxis] = cla.to_device(queue, targets[iaxis])
    potential = cla.to_device(queue, rng.standard_normal(tree.nsources))

    _get_volume_interpolation_kernel.cache_clear()
    first = interpolate_volume_potential(
        target_points, trav, wrangler, potential
    ).get(queue)
    second = interpolate_volume_potential(
        target_points, trav, wrangler, potential
    ).get(queue)

    assert _get_volume_interpolation_kernel.cache_info().misses == 1
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(second, first)


# }}}


# {{{ fused Duffy table program


def _duffy_table_2d(kernel_name, quad_order=2):
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel

    import volumential.nearfield_potential_table as npt

    if kernel_name == "laplace":
        sumpy_kernel, dtype = LaplaceKernel(2), np.float64
    else:
        sumpy_kernel, dtype = HelmholtzKernel(2), np.complex128

    return npt.NearFieldInteractionTable(
        quad_order=quad_order,
        dim=2,
        dtype=dtype,
        build_method="DuffyRadial",
        sumpy_kernel=sumpy_kernel,
        progress_bar=False,
    )


def test_fused_duffy_program_keeps_the_entry_count_a_kernel_argument():
    table = _duffy_table_2d("laplace")

    program = table._get_fused_invariant_duffy_table_program(None, 7, 13)
    arg_names = set(program.default_entrypoint.arg_dict)
    assert {"n_entries", "n_nodes"} <= arg_names
    assert not {"q_order", "dim"} & arg_names

    # One program serves every entry count and every node count.
    assert table._get_fused_invariant_duffy_table_program(None, 11, 13) is program
    assert table._get_fused_invariant_duffy_table_program(None, 7, 17) is program


@pytest.mark.parametrize("kernel_name", ["laplace", "helmholtz"])
def test_fused_duffy_program_can_key_the_executor_cache(kernel_name):
    """The executor cache needs the program to be hashable; a program that is
    not would silently fall back to one executor per call."""
    table = _duffy_table_2d(kernel_name)
    program = table._get_fused_invariant_duffy_table_program(None, 5, 13)
    assert hash(program) == hash(
        table._get_fused_invariant_duffy_table_program(None, 9, 13)
    )


def _fixed_entry_count_program(self, queue, n_entries, n_nodes):
    """The program as built before the entry count became a kernel argument."""
    import loopy as lp

    return lp.fix_parameters(
        self._get_fused_invariant_duffy_table_tunit(),
        n_entries=n_entries,
        n_nodes=n_nodes,
        q_order=self.quad_order,
    )


@pytest.mark.parametrize(
    ("kernel_name", "quad_order", "kernel_kwargs"),
    [("laplace", 3, None), ("helmholtz", 2, {"k": 1.5})],
)
def test_fused_duffy_values_do_not_depend_on_the_entry_count(
    kernel_name, quad_order, kernel_kwargs, monkeypatch
):
    import loopy as lp

    import volumential.nearfield_potential_table as npt

    queue = create_table_build_queue_or_skip()
    table = _duffy_table_2d(kernel_name, quad_order)
    info = table._get_invariant_entry_info()
    n_total = len(info["entry_ids"])
    assert n_total > 5

    def values(n_entries):
        return table._batched_duffy_values_for_local_indices(
            queue,
            info,
            np.arange(n_entries, dtype=np.int64),
            "tanh-sinh-fast",
            8,
            21,
            50,
            kernel_kwargs=kernel_kwargs,
        )

    executors = []
    original_executor = lp.TranslationUnit.executor

    def counting_executor(self, *args, **kwargs):
        executors.append(self)
        return original_executor(self, *args, **kwargs)

    monkeypatch.setattr(lp.TranslationUnit, "executor", counting_executor)

    small = values(5)
    full = values(n_total)
    # Both entry counts ran through one program and one executor.
    assert len(executors) == 1

    assert np.all(np.isfinite(full))
    np.testing.assert_array_equal(small, full[:5])

    # Bitwise equal to the program with the entry count fixed at build time.
    monkeypatch.setattr(
        npt.NearFieldInteractionTable,
        "_get_fused_invariant_duffy_table_program",
        _fixed_entry_count_program,
    )
    np.testing.assert_array_equal(values(5), small)
    np.testing.assert_array_equal(values(n_total), full)


def test_sumpy_tree_indep_for_queue_preserves_memoized_caches(ctx_factory):
    """_for_queue on the same OpenCL context must not discard Sumpy's memoized kernels."""
    from functools import partial

    import pyopencl as cl
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel

    from volumential.wranglers.sumpy_backend import (
        FPNDSumpyTreeIndependentDataForWrangler,
    )

    ctx = ctx_factory()
    q1 = cl.CommandQueue(ctx)
    q2 = cl.CommandQueue(ctx)
    knl = LaplaceKernel(2)
    factory = DefaultExpansionFactory()
    tree_indep = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        partial(factory.get_multipole_expansion_class(knl), knl),
        partial(factory.get_local_expansion_class(knl), knl),
        [knl],
    )
    p2m_before = tree_indep.p2m(4)
    ti1 = tree_indep._for_queue(q1)
    ti2 = tree_indep._for_queue(q2)
    assert ti1 is tree_indep
    assert ti2 is tree_indep
    assert ti1.p2m(4) is p2m_before


# }}}

# vim: fdm=marker
