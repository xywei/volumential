import pytest
from sumpy.kernel import AxisTargetDerivative

from volumential.table_manager import NearFieldInteractionTableManager


@pytest.mark.parametrize("base", ["Laplace", "Yukawa"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_named_target_gradient(tmp_path, base, axis):
    with NearFieldInteractionTableManager(str(tmp_path / "tables.sqlite"), 1) as mgr:
        name = f"{base}-D{'xyz'[axis]}"
        assert name in mgr.supported_kernels
        assert mgr.get_sumpy_kernel(3, name) == AxisTargetDerivative(
            axis, mgr.get_sumpy_kernel(3, base))
        if axis == 2:
            with pytest.raises(ValueError, match="dimension at least 3"):
                mgr.get_sumpy_kernel(2, name)


def test_fixed_cahn_hilliard_laplacian_and_gradient(tmp_path):
    import numpy as np
    from scipy.special import k0, k1

    x = np.array([0.47, -0.29])
    r = np.linalg.norm(x)
    # b=5,c=4 gives screened roots a=2 and b=1.
    norm = -1/(6*np.pi)
    laplacian = norm*(4*k0(2*r) - k0(r))
    grad = norm*(-8*k1(2*r) + k1(r))*x/r
    with NearFieldInteractionTableManager(str(tmp_path/"tables.sqlite"), 1) as mgr:
        for suffix, expected in zip(("", "-Dx", "-Dy"), [laplacian, *grad], strict=True):
            value = mgr.get_kernel_function(
                2, "Cahn-Hilliard-Laplacian"+suffix, b=5., c=4.)(*x)
            assert value == pytest.approx(expected, abs=1e-13)


def test_screened_derivative_cache_rebuilds_pre_fix_tables(tmp_path):
    import numpy as np
    from _opencl_test_utils import create_table_build_queue_or_skip
    from volumential.nearfield_potential_table import DuffyBuildConfig

    queue = create_table_build_queue_or_skip()
    with NearFieldInteractionTableManager(
            str(tmp_path/"tables.sqlite"), 1, dtype=np.complex128) as mgr:
        args = (2, "Cahn-Hilliard-Laplacian-Dx", 1)
        options = dict(b=5., c=4., queue=queue, build_config=DuffyBuildConfig(
            regular_quad_order=8, radial_quad_order=21))
        table, rebuilt = mgr.get_table(*args, **options)
        assert rebuilt
        # Compare an off-box entry with independent tensor Gauss integration.
        from scipy.special import k1
        case = max(range(len(table.interaction_case_vecs)),
                   key=lambda i: table.interaction_case_vecs[i][0])
        target = table.find_target_point(0, case)
        nodes, weights = np.polynomial.legendre.leggauss(24)
        x, y = np.meshgrid((nodes+1)/2, (nodes+1)/2)
        dx, dy = target[0]-x, target[1]-y
        r = np.hypot(dx, dy)
        expected = np.sum(np.outer(weights, weights)*dx/r*(8*k1(2*r)-k1(r)))/(24*np.pi)
        entry = table.get_entry_data(case * table.n_pairs)
        assert entry == pytest.approx(expected, rel=3e-4)
        _, rebuilt = mgr.get_table(*args, **options)
        assert not rebuilt
        mgr.datafile.execute(
            "DELETE FROM nearfield_cache_kwargs WHERE key='screened_derivative_version'")
        mgr.datafile.commit()
        _, rebuilt = mgr.get_table(*args, **options)
        assert rebuilt


@pytest.mark.parametrize("kernel_name", ["LaplaceKernel", "HelmholtzKernel", "YukawaKernel"])
def test_mixed_singular_self_requires_regularized_input(kernel_name):
    import numpy as np
    import sumpy.kernel as sk
    from volumential.nearfield_potential_table import NearFieldInteractionTable

    base = getattr(sk, kernel_name)(2)
    op = sk.AxisTargetDerivative(0, sk.AxisSourceDerivative(1, base))
    table = NearFieldInteractionTable(
        1, dim=2, sumpy_kernel=op, precomputed_q_points=np.array([[.5, .5]]))
    with pytest.raises(ValueError, match="distributional finite-part"):
        table.build_table()
