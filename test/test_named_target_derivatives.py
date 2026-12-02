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
