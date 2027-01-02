# SPDX-License-Identifier: MIT
"""Dim-generic far-field volume-source adapter for wideband Helmholtz FMM."""

from __future__ import annotations

from typing import Any

import numpy as np


class WidebandVolumeFarFieldAdapterBase:
    """Reusable far-field volume-source adapter over a wideband Helmholtz FMM.

    Wraps a :class:`~volumential.fmm.wideband_helmholtz_2d.WidebandHelmholtz2DFMM`
    or :class:`~volumential.fmm.wideband_helmholtz_3d.WidebandHelmholtz3DFMM`
    configured with ``include_near_field=False`` so volume-potential solvers
    that supply List-1 near interactions via precomputed tables can invoke the
    wideband FMM as a drop-in far-field operator in a single call.
    """

    _solver: Any
    _weights: np.ndarray | None
    _last_result: Any | None

    def __init__(
        self,
        solver: Any,
        *,
        weights: np.ndarray | None = None,
    ) -> None:
        """Bind *solver* and optional quadrature *weights* for volume densities."""
        self._solver = solver
        self._last_result = None
        if weights is None:
            self._weights = None
        else:
            w = np.asarray(weights).ravel()
            n_src = int(solver._n_src)
            if w.size != n_src:
                raise ValueError(
                    f"weights length {w.size} != n_src={n_src}"
                )
            self._weights = np.ascontiguousarray(w)

    @property
    def solver(self) -> Any:
        """Return the underlying wideband Helmholtz FMM solver instance."""
        return self._solver

    @property
    def config(self) -> Any:
        """Return the active wideband Helmholtz FMM configuration."""
        return self._solver._config

    @property
    def dim(self) -> int:
        """Return spatial dimension (2 or 3)."""
        return int(self._solver._dim)

    @property
    def n_src(self) -> int:
        """Return number of source quadrature nodes."""
        return int(self._solver._n_src)

    @property
    def n_tgt(self) -> int:
        """Return number of target evaluation points."""
        return int(self._solver._n_tgt)

    @property
    def weights(self) -> np.ndarray | None:
        """Return stored quadrature weights, or ``None`` if unweighted."""
        return self._weights

    @property
    def last_result(self) -> Any | None:
        """Return the most recent FMM result container, or ``None``."""
        return self._last_result

    def _scale_density(
        self,
        density: np.ndarray | None,
        weights: np.ndarray | None,
    ) -> np.ndarray | None:
        """Multiply *density* by quadrature *weights* when provided."""
        if density is None:
            return None
        arr = np.asarray(density).ravel()
        if arr.size != self.n_src:
            raise ValueError(
                f"density length {arr.size} != n_src={self.n_src}"
            )
        w = self._weights if weights is None else np.asarray(weights).ravel()
        if w is None:
            return arr
        if w.size != self.n_src:
            raise ValueError(f"weights length {w.size} != n_src={self.n_src}")
        return arr * w

    def evaluate(
        self,
        density: np.ndarray | None = None,
        *,
        weights: np.ndarray | None = None,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
        include_near_field: bool | None = None,
    ) -> Any:
        """Evaluate the far-field wideband Helmholtz potential (and gradient).

        :arg density: volume source density (multiplied by *weights* when set),
            or pre-weighted charges when no weights are configured.
        :arg weights: optional per-call quadrature weights overriding stored ones.
        :arg dipstr: optional dipole strength array.
        :arg dipvec: optional dipole orientation vector array.
        :arg dipoles: optional complex dipole moment array.
        :arg pg: ``1`` for potential only, ``2`` for potential and gradient.
        :arg include_near_field: optional override for List-1 near-field P2P;
            defaults to the underlying solver's ``config.include_near_field``.
        :returns: wideband Helmholtz FMM result container.
        """
        charges = self._scale_density(density, weights)
        res = self._solver.evaluate(
            charges=charges,
            dipstr=dipstr,
            dipvec=dipvec,
            dipoles=dipoles,
            pg=pg,
            include_near_field=include_near_field,
        )
        self._last_result = res
        return res

    def apply(
        self,
        density: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        pg: int = 1,
        include_near_field: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Apply the far-field operator to *density* and return potential array(s).

        Returns the 1D potential array of shape ``(n_tgt,)`` when ``pg == 1``,
        or ``(potential, grad)`` when ``pg == 2``.
        """
        res = self.evaluate(
            density,
            weights=weights,
            pg=pg,
            include_near_field=include_near_field,
        )
        if pg == 2:
            assert res.grad is not None
            return res.potential, res.grad
        return res.potential

    def __call__(
        self,
        density: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        pg: int = 1,
        include_near_field: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Alias for :meth:`apply`."""
        return self.apply(
            density,
            weights=weights,
            pg=pg,
            include_near_field=include_near_field,
        )

    def as_linear_operator(
        self, *, weights: np.ndarray | None = None
    ) -> Any:
        """Return a :class:`scipy.sparse.linalg.LinearOperator` for far-field."""
        from scipy.sparse.linalg import LinearOperator

        def _matvec(x: np.ndarray) -> np.ndarray:
            out = self.apply(x, weights=weights, pg=1)
            assert isinstance(out, np.ndarray)
            return out

        linop_cls: Any = LinearOperator
        return linop_cls(
            shape=(self.n_tgt, self.n_src),
            matvec=_matvec,
            dtype=self._solver._cdt,
        )
