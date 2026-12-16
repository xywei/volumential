"""This example evaluates the volume potential over
[-0.5, 0.5]^3 with the Laplace kernel.
"""

__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import logging
import os
from functools import partial

import numpy as np

import pyopencl as cl
import pyopencl.array  # noqa: F401
from pytools.obj_array import new_1d as obj_array_1d


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _int_env(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default

    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring invalid integer %s=%s", name, raw)
        return default


def main():

    print("*************************")
    print("* Setting up...")
    print("*************************")

    dim = 3
    # use local SQLite cache; nearfield tables are recomputed on cache miss
    table_filename = "nft_laplace3d.sqlite"

    logger.info("Using table cache: " + table_filename)

    q_order = _int_env("VOLUMENTIAL_LAPLACE3D_Q_ORDER", 7)
    n_levels = _int_env("VOLUMENTIAL_LAPLACE3D_N_LEVELS", 5)
    use_multilevel_table = False

    dtype = np.float64

    m_order = _int_env("VOLUMENTIAL_LAPLACE3D_M_ORDER", 10)
    force_direct_evaluation = False

    logger.info("Multipole order = " + str(m_order))
    logger.info("Quad order = " + str(q_order))
    logger.info("N_levels = " + str(n_levels))

    # a solution that is nearly zero at the boundary
    # exp(-40) = 4.25e-18
    alpha = 80

    def eval_source(points):
        norm2 = points[0] ** 2 + points[1] ** 2 + points[2] ** 2
        return -(4 * alpha**2 * norm2 - 6 * alpha) * np.exp(-alpha * norm2)

    def eval_solution(points):
        norm2 = points[0] ** 2 + points[1] ** 2 + points[2] ** 2
        return np.exp(-alpha * norm2)

    # bounding box
    a = -0.5
    b = 0.5
    root_table_source_extent = 2

    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)

    # {{{ generate quad points

    import volumential.meshgen as mg

    mesh = mg.MeshGen3D(q_order, n_levels, a, b, queue=queue)
    mesh.print_info()
    q_points, q_weights, tree, trav = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[a, b]] * dim, dtype=dtype),
    )
    assert tree.sources_are_targets

    # }}}

    # {{{ discretize the source field

    logger.info("discretizing source field")
    source_vals = cl.array.to_device(
        queue, eval_source(np.array([coords.get() for coords in q_points]))
    )

    # particle_weigt = source_val * q_weight

    # }}} End discretize the source field

    # {{{ build near field potential table

    from volumential.nearfield_potential_table import DuffyBuildConfig
    from volumential.table_manager import NearFieldInteractionTableManager

    tm = NearFieldInteractionTableManager(
        table_filename, root_extent=root_table_source_extent, queue=queue
    )
    build_config = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=15,
        radial_quad_order=60,
    )

    try:
        if use_multilevel_table:
            logger.info("Using multilevel tables")
            assert (
                abs(
                    int((b - a) / root_table_source_extent) * root_table_source_extent
                    - (b - a)
                )
                < 1e-15
            )
            nftable = []
            for lev in range(0, tree.nlevels + 1):
                print("Getting table at level", lev)
                tb, _ = tm.get_table(
                    dim,
                    "Laplace",
                    q_order,
                    source_box_level=lev,
                    queue=queue,
                    build_config=build_config,
                )
                nftable.append(tb)

            print("Using table list of length", len(nftable))

        else:
            logger.info("Using single level table")
            force_recompute = False
            # 15 levels are sufficient (the inner most brick is 1e-15**3 in volume)
            nftable, _ = tm.get_table(
                dim,
                "Laplace",
                q_order,
                force_recompute=force_recompute,
                queue=queue,
                build_config=build_config,
            )
    except NotImplementedError as exc:
        logger.warning("Skipping laplace3d example: %s", exc)
        return

    # }}} End build near field potential table

    # {{{ sumpy expansion for laplace kernel

    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel

    knl = LaplaceKernel(dim)
    out_kernels = [knl]

    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    exclude_self = True
    from volumential.wranglers import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        out_kernels,
        exclude_self=exclude_self,
    )

    if exclude_self:
        target_to_source = np.arange(tree.ntargets, dtype=np.int32)
        self_extra_kwargs = {"target_to_source": target_to_source}
    else:
        self_extra_kwargs = {}

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=nftable,
        dtype=dtype,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: m_order,
        quad_order=q_order,
        self_extra_kwargs=self_extra_kwargs,
    )

    # }}} End sumpy expansion for laplace kernel

    print("*************************")
    print("* Performing FMM ...")
    print("*************************")

    # {{{ conduct fmm computation

    import time

    from volumential.volume_fmm import drive_volume_fmm

    queue.finish()

    t0 = time.time()

    (pot,) = drive_volume_fmm(
        trav,
        wrangler,
        source_vals * q_weights,
        source_vals,
        direct_evaluation=force_direct_evaluation,
        list1_only=False,
    )

    t1 = time.time()

    print("Finished in %.2f seconds." % (t1 - t0))
    print("(%e points per second)" % (len(q_weights) / (t1 - t0)))

    # }}} End conduct fmm computation

    print("*************************")
    print("* Postprocessing ...")
    print("*************************")

    # {{{ postprocess and plot

    # print(pot)

    q_coord_host = np.array([coords.get() for coords in q_points])
    exact_q = eval_solution(q_coord_host)
    approx_q = pot.get()
    q_abs_err = np.abs(exact_q - approx_q)
    q_rel_l2 = np.linalg.norm(exact_q - approx_q) / max(
        np.linalg.norm(exact_q), 1.0e-15
    )
    print("Quadrature-node max abs error =", np.max(q_abs_err))
    print("Quadrature-node relative L2 error =", q_rel_l2)

    test_x = np.array([0.0])
    test_y = np.array([0.0])
    test_z = np.array([0.0])
    test_nodes = obj_array_1d(
        # get() first for CL compatibility issues
        [
            cl.array.to_device(queue, test_x),
            cl.array.to_device(queue, test_y),
            cl.array.to_device(queue, test_z),
        ]
    )

    from volumential.volume_fmm import interpolate_volume_potential

    ze = eval_solution(np.array([test_x, test_y, test_z]))
    zs = interpolate_volume_potential(test_nodes, trav, wrangler, pot).get()

    print_error = True
    if print_error:
        err = np.max(np.abs(ze - zs))
        print("Error =", err)

    # }}} End postprocess and plot


if __name__ == "__main__":
    main()


# vim: filetype=python.pyopencl:foldmethod=marker
