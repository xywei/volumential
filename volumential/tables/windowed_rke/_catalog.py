# SPDX-License-Identifier: MIT
"""High-level ``WindowedTable`` catalog and sumpy kernel lookup/build helpers."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.windowed_rke._assembly import (
    assemble_windowed_damped_table,
    assemble_windowed_parameterized_table,
)
from volumential.tables.windowed_rke._profiles import (
    AUTOMATIC_WINDOW_THETA,
    MAX_AUTOMATIC_WINDOWED_ORDER,
    WINDOW_COVERAGE_RELATIVE_TOLERANCE,
    WINDOWED_PROVENANCE_METHOD,
)


if TYPE_CHECKING:
    from volumential.tables.table import NearFieldInteractionTable


@dataclass(frozen=True)
class WindowedTable:
    """Helmholtz or Yukawa potential (or first-derivative) table for one parameter.

    :attr dim: the spatial dimension, 2 or 3.
    :attr family: ``"Helmholtz"`` or ``"Yukawa"``.
    :attr parameter: the wavenumber or the screening parameter: a ``float``,
        or a ``complex`` wavenumber if its imaginary part is not zero.
    :attr deriv_axis: optional Cartesian axis ``0..dim-1`` for a first
        target or source derivative; ``None`` for the scalar potential.
    :attr deriv_kind: ``"target"`` or ``"source"`` when :attr:`deriv_axis` is
        set; ``None`` for the scalar potential.
    """

    dim: int
    family: str
    parameter: float | complex
    deriv_axis: int | None = None
    deriv_kind: str | None = None

    @property
    def parameter_name(self) -> str:
        """The parameter's name in :attr:`kernel`: ``"k"`` or ``"lam"``."""
        return "k" if self.family == "Helmholtz" else "lam"

    @property
    def derivative_tag(self) -> str | None:
        """Derivative suffix (``"Dx"``, ``"SrcDy"``, ...) or ``None``."""
        if self.deriv_axis is None:
            return None
        axis_char = "xyz"[self.deriv_axis]
        return f"D{axis_char}" if self.deriv_kind != "source" else f"SrcD{axis_char}"

    @property
    def cache_name(self) -> str:
        """The ``kernel_type`` of the cache record, e.g. ``"Yukawa-Dx[lam=2.0]"``.

        The parameter is written with :func:`repr`, which tells any two
        ``float64`` values apart.
        """
        tag = self.derivative_tag
        prefix = f"{self.family}-{tag}" if tag is not None else self.family
        return f"{prefix}[{self.parameter_name}={self.parameter!r}]"

    @property
    def kernel(self) -> Any:
        """The :mod:`sumpy` kernel, with the default parameter name."""
        from sumpy.kernel import (
            AxisSourceDerivative,
            AxisTargetDerivative,
            HelmholtzKernel,
            YukawaKernel,
        )

        if self.family == "Yukawa":
            base: Any = YukawaKernel(self.dim)
        else:
            base = HelmholtzKernel(
                self.dim, allow_evanescent=isinstance(self.parameter, complex)
            )
        if self.deriv_axis is None:
            return base
        wrapper = (
            AxisSourceDerivative
            if self.deriv_kind == "source"
            else AxisTargetDerivative
        )
        return wrapper(self.deriv_axis, base)

    @property
    def value_dtype(self) -> type[np.generic]:
        """The dtype of the table's entries, ``float64`` or ``complex128``."""
        return np.float64 if self.family == "Yukawa" else np.complex128

    def limit_exceeded(self, q_order: int, box_extent: float) -> str | None:
        """Why the automatic builder refuses this table, or *None* if allowed."""
        name = (
            "wavenumber k"
            if self.family == "Helmholtz"
            else "screening parameter lam"
        )
        value = complex(self.parameter)
        if not np.isfinite(value):
            return f"the {name} = {self.parameter!r} is not finite"
        if isinstance(self.parameter, complex):
            if self.family == "Yukawa":
                return f"the {name} = {self.parameter!r} is not real"
            if value.imag < 0.0:
                return (
                    f"the {name} = {self.parameter!r} has a negative imaginary part"
                )
        elif value.real <= 0.0:
            return f"the {name} = {self.parameter!r} is not positive"
        if q_order > MAX_AUTOMATIC_WINDOWED_ORDER:
            return (
                f"the order {q_order} is above {MAX_AUTOMATIC_WINDOWED_ORDER}, the "
                "highest one windowed tables are measured at"
            )
        theta = abs(value) * float(box_extent)
        if theta > AUTOMATIC_WINDOW_THETA * (
            1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE
        ):
            return (
                f"|{self.parameter_name}| times the box width is {theta:g}, above "
                f"{AUTOMATIC_WINDOW_THETA:g}, the largest one the window covers"
            )
        if theta * theta < np.finfo(np.float64).tiny:
            return (
                f"the {name} = {self.parameter!r} is too small for double precision"
            )
        return None


def scalar_kernel_parameter(value: Any) -> float | complex | None:
    """*value* as a ``float``, or ``complex`` if its imaginary part is nonzero.

    Takes numbers and one-entry arrays; gives *None* for anything else.
    """
    try:
        arr = np.asarray(value)
        if arr.size != 1 or arr.dtype.kind not in "iufc":
            return None
        number = complex(arr.item())
    except (TypeError, ValueError, OverflowError):
        return None
    if number.imag == 0.0:
        return number.real
    return complex(number.real + 0.0, number.imag)  # no -0.0 in the name


def _unwrap_first_axis_derivative(
    kernel: Any,
) -> tuple[Any, int | None, str | None]:
    """Unwrap at most one exact axis target or source derivative."""
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative

    if type(kernel) is AxisTargetDerivative:
        return kernel.inner_kernel, int(kernel.axis), "target"
    if type(kernel) is AxisSourceDerivative:
        return kernel.inner_kernel, int(kernel.axis), "source"
    return kernel, None, None


def kernel_parameter_name(kernel: Any) -> str | None:
    """Argument name giving the parameter of a Helmholtz or Yukawa *kernel*."""
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    base, _, _ = _unwrap_first_axis_derivative(kernel)
    if type(base) is HelmholtzKernel:
        return str(base.helmholtz_k_name)
    if type(base) is YukawaKernel:
        return str(base.yukawa_lambda_name)
    return None


def find_windowed_table(
    kernel: Any, parameter: Any = None
) -> WindowedTable | None:
    """The table of :mod:`sumpy` *kernel*, or *None* if not supported here.

    Takes the Helmholtz and Yukawa potentials and their first target/source
    axis derivatives in 2D and 3D, and a diagonal component of
    :func:`~volumential.kernels.free_space.maxwell_vector_potential`,
    which is the 3D Helmholtz potential. Higher-order derivatives, mixed
    derivatives, directional derivatives, subclasses, or other scalings are
    not taken.

    :arg parameter: the value of the argument :func:`kernel_parameter_name`
        names; a Maxwell component carries its own.
    """
    from volumential.kernels.free_space import maxwell_wave_number

    base, deriv_axis, deriv_kind = _unwrap_first_axis_derivative(kernel)
    name = kernel_parameter_name(kernel)
    if name is None:
        if deriv_axis is not None:
            return None
        family = "Helmholtz"
        value = scalar_kernel_parameter(maxwell_wave_number(kernel))
    else:
        family = "Helmholtz" if hasattr(base, "helmholtz_k_name") else "Yukawa"
        value = scalar_kernel_parameter(parameter)
    if value is None or kernel.dim not in (2, 3):
        return None
    dim = int(kernel.dim)
    if deriv_axis is not None and not (0 <= deriv_axis < dim):
        return None
    return WindowedTable(
        dim, family, value, deriv_axis=deriv_axis, deriv_kind=deriv_kind
    )


def assemble_windowed_table(
    cache_path: str | pathlib.Path,
    spec: WindowedTable,
    q_order: int,
    **options: Any,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble *spec*'s table: damped route for complex wavenumber, else real.

    :arg options: as for :func:`assemble_windowed_parameterized_table`.
    """
    deriv_opts: dict[str, Any] = {}
    if spec.deriv_axis is not None:
        deriv_opts["deriv_axis"] = spec.deriv_axis
        deriv_opts["deriv_kind"] = spec.deriv_kind or "target"
    if isinstance(spec.parameter, complex):
        if spec.family != "Helmholtz" or spec.parameter.imag < 0.0:
            raise ValueError(
                "windowed tables need a real screening parameter, or a wavenumber "
                f"whose imaginary part is not negative; got {spec}"
            )
        table, cert = assemble_windowed_damped_table(
            cache_path,
            spec.dim,
            q_order,
            -(spec.parameter * spec.parameter),
            **deriv_opts,
            **options,
        )
        # as the real route does; a backend may check them
        tag = spec.derivative_tag
        req_ktype = f"{spec.family}-{tag}" if tag is not None else spec.family
        setattr(table, "_table_cache_request_kernel_type", req_ktype)  # noqa: B010
        setattr(table, "_table_kernel_parameters", {"k": spec.parameter})  # noqa: B010
        return table, cert
    return assemble_windowed_parameterized_table(
        cache_path,
        spec.dim,
        spec.family,
        q_order,
        spec.parameter,
        **deriv_opts,
        **options,
    )


def build_windowed_table(
    cache_path: str | pathlib.Path,
    spec: WindowedTable,
    q_order: int,
    *,
    kernel: Any = None,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    force_channel_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Build the table the manager's automatic builder caches for *spec*.

    :arg cache_path: the channel family goes to ``<cache_path>.windowed/``.
    :arg kernel: the kernel object the table carries, by default
        :attr:`WindowedTable.kernel`.
    :returns: the table, whose ``build_method`` is ``"ExternalAssembly"``, and
        its provenance: ``method`` is ``"windowed_rke"``, with the parameter
        and the scalar entries of the assembly's certificate.
    """
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    assembled, cert = assemble_windowed_table(
        cache_path,
        spec,
        q_order,
        source_box_level=source_box_level,
        root_extent=root_extent,
        window_theta=AUTOMATIC_WINDOW_THETA,
        force_channel_recompute=force_channel_recompute,
    )
    table = NearFieldInteractionTable(
        dim=spec.dim,
        quad_order=int(q_order),
        dtype=spec.value_dtype,
        sumpy_kernel=spec.kernel if kernel is None else kernel,
        derive_kernel_func=False,
        source_box_extent=float(assembled.source_box_extent),
        progress_bar=False,
    )
    if spec.dim == 2:
        # the mode integrals every other builder stores in 2D
        table.build_normalizer_table()
        setattr(table, "has_normalizers", True)  # noqa: B010
    ids, values = assembled.get_reduced_table_data()
    if not np.array_equal(
        np.sort(table._get_invariant_entry_ids()), np.sort(ids)
    ):
        raise RuntimeError(
            f"the table of {kernel} has other representatives than a scalar "
            "potential's"
        )
    table.set_reduced_table_data(ids, values)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    provenance: dict[str, Any] = {
        "method": WINDOWED_PROVENANCE_METHOD,
        "family": spec.family,
        "parameter": spec.parameter,
        **{
            key: cert[key]
            for key in (
                "theta",
                "window_theta",
                "p_star",
                "smooth_quad_order",
                "condition_number",
            )
        },
        "heat_order": cert["channel_quadrature_orders"]["heat"],
    }
    if spec.deriv_axis is not None:
        provenance["deriv_axis"] = spec.deriv_axis
        provenance["deriv_kind"] = spec.deriv_kind or "target"
    name = kernel_parameter_name(table.integral_knl) or spec.parameter_name
    setattr(table, "_table_kernel_parameters", {name: spec.parameter})  # noqa: B010
    setattr(table, "source_box_level", int(source_box_level))  # noqa: B010
    setattr(table, "kernel_type_cached", None)  # noqa: B010
    for key, value in provenance.items():
        setattr(table, f"provenance_{key}", value)
    table.is_built = True
    return table, provenance
