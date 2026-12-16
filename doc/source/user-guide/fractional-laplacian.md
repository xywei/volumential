# Fractional Laplacian

{mod}`volumential.tables.table` and {mod}`volumential.kernels.free_space` provide near-field tables and exterior
zero-extension normalizers for the integral fractional Laplacian
$(-\Delta)^s$ ($0 < s < 1$, Fourier symbol $|\xi|^{2s}$) in 1D, 2D, and 3D.

## Cell-constant collocation (`quad_order=1`)

{func}`volumential.tables.table.fractional_cell_constant_table` constructs a
complete piecewise-constant near-field table with zero exterior data for
$0 < s < 1$. At each leaf center, the density difference vanishes throughout
its own cell; off-diagonal source cells integrate the negative kernel by tensor
Gauss quadrature, and the positive diagonal coefficient equals the integral of
the normalized kernel outside the target leaf. This yields a finite collocation
rule even across jumps between neighboring constant cells.

```python
from volumential.tables.table import fractional_cell_constant_table

table = fractional_cell_constant_table(dim=2, s=0.5, width=0.25)
```

Supply one table per active level with `quad_order=1`, `potential_kind=2`, and
uncompressed `sumpy` volume-Taylor expansions for `table.integral_knl`.

### Extent-aware graded meshes

Evaluating a graded 2D mesh with and without `extent_aware=True`
(`target_extent_factor=0.6`) against both a matching direct rule and an
analytic face-formula cell reference (see `test/test_fractional_cell_constant.py`
and `test/test_extent_close_lists.py`) yields the table below. The close-order
`1` rows come directly from `drive_volume_fmm`, whereas the close-order `4`
rows are post-processed experimental results computed after `drive_volume_fmm`
returns (`drive_volume_fmm` itself does not expose a close-quadrature order
option):

| Cells | Radius | Close order per axis | Relative L2 vs. direct rule | Relative L2 vs. exact cells |
|---:|---:|---:|---:|---:|
| 16 | 0 | 1 | 1.036e-3 | 3.507e-3 |
| 16 | 0.6 | 1 | 1.774e-5 | 4.114e-3 |
| 16 | 0.6 | 4 | 1.775e-5 | 3.274e-3 |
| 49 | 0 | 1 | 5.245e-3 | 1.738e-2 |
| 49 | 0.6 | 1 | 4.945e-4 | 2.016e-2 |
| 49 | 0.6 | 4 | 4.956e-4 | 1.703e-2 |
| 181 | 0 | 1 | 1.103e-2 | 4.956e-2 |
| 181 | 0.6 | 1 | 3.005e-3 | 5.543e-2 |
| 181 | 0.6 | 4 | 3.017e-3 | 4.903e-2 |

Enabling `extent_aware=True` reduces the FMM expansion error on close List 3/4
pairs by more than an order of magnitude, while the remaining physical error is
governed by the piecewise-constant midpoint discretization.

## Exterior zero-extension normalizer

For a separately regularized interior table of $(-\Delta)^s$ ($0 < s < 1$),
populate its exterior normalizer array before caching or passing it to an
inverse-potential wrangler (`potential_kind=2`):

```python
from volumential.kernels.free_space import FractionalLaplacianExterior

table.build_kernel_exterior_normalizer_table(
    config=FractionalLaplacianExterior(0.5)
)
```

This routine supports interior targets in 1D, 2D, and 3D and incorporates the
source-box extent in its normalization. The weakly singular Duffy builder does
not construct hypersingular finite-part interior entries, and inverse
evaluation with `potential_kind=2` validates the exterior array before upload.

## Related

- {mod}`volumential.tables.table` and {mod}`volumential.kernels.free_space` —
  API reference for fractional table builders and exterior normalizers.
- {doc}`volume-fmm-workflow` — `extent_aware=True` and `target_extent_factor`
  setup.
- {doc}`supported-kernels` — fractional Laplacian validation coverage.
