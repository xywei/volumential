# SPDX-License-Identifier: MIT
"""Symbolic volume-potential operator ``V`` and optemplate preprocessor."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import Any, override

from constantdict import constantdict

import pytential.symbolic.primitives as pp
from pymbolic.geometric_algebra import componentwise
from pytential.collection import GeometryCollection
from pytential.symbolic.mappers import IdentityMapper
from sumpy.kernel import ScalarKernel as Kernel


# {{{ Symbolic helper and optemplate preprocessor


def V(  # noqa: N802
    kernel: Kernel,
    density: Any,
    source: Any = None,
    target: Any = None,
    *,
    qbx_forced_limit: Any = None,
    kernel_arguments: Any = None,
    **kwargs: Any,
) -> Any:
    """Symbolic volume potential operator wrapping ``pytential`` ``int_g_vec``.

    Constructs a standard :mod:`pytential`
    :class:`~pytential.symbolic.primitives.IntG`
    expression with ``qbx_forced_limit=None`` by default (since volume potentials
    have no one-sided jump across boundaries).  Supports scalar and vector
    densities, target differentiation via ``sym.grad``, and arbitrary kernel
    parameters passed via *kernel_arguments* or keyword arguments.

    Parameters
    ----------
    kernel:
        Free-space ``sumpy.kernel.Kernel`` (e.g. ``LaplaceKernel(2)``,
        ``HelmholtzKernel(2)``, ``YukawaKernel(3)``).
    density:
        Symbolic source density (scalar or object array of expressions).
    source:
        Optional source :class:`~pytential.symbolic.dof_desc.DOFDescriptor` or
        geometry identifier in the
        :class:`~pytential.collection.GeometryCollection`.
    target:
        Optional target :class:`~pytential.symbolic.dof_desc.DOFDescriptor` or
        geometry identifier.
    qbx_forced_limit:
        Kept for compatibility with :mod:`pytential`; defaults to ``None`` and
        is normalized to ``None`` by :class:`VolumePotentialPreprocessor`.
    kernel_arguments:
        Optional mapping of symbolic kernel arguments.
    **kwargs:
        Additional keyword arguments forwarded as symbolic kernel arguments
        (for example ``k=sym.var("k")`` for Helmholtz).

    Returns
    -------
    Any
        Symbolic :class:`~pytential.symbolic.primitives.IntG` (or object array
        thereof) representing the volume potential.
    """
    return pp.int_g_vec(
        kernel,
        density,
        qbx_forced_limit=qbx_forced_limit,
        source=source,
        target=target,
        kernel_arguments=kernel_arguments,
        **kwargs,
    )


@dataclass(frozen=True)
class VolumePotentialPreprocessor(IdentityMapper):
    """Dedicated optemplate preprocessor for :class:`VolumePotentialSource`.

    Rewrites only :class:`~pytential.symbolic.primitives.IntG` nodes whose
    ``source.geometry`` equals ``geometry``, normalizing
    ``qbx_forced_limit=None``.  Operators belonging to other sources in the
    same :class:`~pytential.collection.GeometryCollection` (such as a
    :class:`~pytential.qbx.QBXLayerPotentialSource`) are preserved verbatim,
    while nested volume-potential densities inside them are still visited.
    """

    geometry: Hashable
    places: GeometryCollection

    @override
    def map_int_g(self, expr: pp.IntG):  # pyright: ignore[reportGeneralTypeIssues]
        """Normalize *expr* for ``self.geometry``; otherwise recurse only."""
        densities = tuple(self.rec(d) for d in expr.densities)
        kernel_arguments = constantdict(
            {
                name: componentwise(self.rec_arith, arg_expr)
                for name, arg_expr in expr.kernel_arguments.items()
            }
        )

        if expr.source.geometry != self.geometry:
            return replace(
                expr,
                densities=densities,
                kernel_arguments=kernel_arguments,
            )

        return replace(
            expr,
            qbx_forced_limit=None,
            densities=densities,
            kernel_arguments=kernel_arguments,
        )


# }}}

