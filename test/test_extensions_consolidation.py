# SPDX-License-Identifier: MIT
"""Consolidation & public-surface checks for :mod:`volumential.extensions`."""

from __future__ import annotations

import numpy as np

import volumential.extensions as ext
from volumential.extensions import (
    BoxFlag,
    CurvedBody,
    ExtendedSource,
    SourceExtension3D,
    SourceExtensionError,
    SourceExtensionWarning,
    mixed_laplace_table,
)


def test_extensions_public_exports_and_lazy_dir() -> None:
    """``volumential.extensions`` exports core and lazy symbols cleanly."""
    names = dir(ext)
    for expected in (
        "BoxFlag",
        "CurvedBody",
        "ExtendedSource",
        "SourceExtension3D",
        "SourceExtensionError",
        "SourceExtensionWarning",
        "mixed_laplace_table",
        "compute_harmonic_extension",
        "compute_biharmonic_extension",
        "GoursatKernel",
    ):
        assert expected in ext.__all__
        assert expected in names

    assert ext.BoxFlag is BoxFlag
    assert ext.CurvedBody is CurvedBody
    assert ext.ExtendedSource is ExtendedSource
    assert ext.SourceExtension3D is SourceExtension3D
    assert ext.SourceExtensionError is SourceExtensionError
    assert ext.SourceExtensionWarning is SourceExtensionWarning
    assert ext.mixed_laplace_table is mixed_laplace_table


def test_geometry_chunk_boxes_helper() -> None:
    """``_Geometry._chunk_boxes`` partitions arbitrary index arrays cleanly."""
    from volumential.extensions.source_extension_3d import _Geometry

    idx = np.arange(2500, dtype=np.int64)
    chunks = list(_Geometry._chunk_boxes(None, idx, size=1024))  # type: ignore[arg-type]
    assert [len(c) for c in chunks] == [1024, 1024, 452]
    np.testing.assert_array_equal(np.concatenate(chunks), idx)
    assert list(_Geometry._chunk_boxes(None, np.empty(0, np.int64))) == []  # type: ignore[arg-type]
