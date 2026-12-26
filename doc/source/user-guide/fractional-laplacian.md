# Fractional Laplacian and Riesz Potential

{mod}`volumential.kernels.free_space`, {mod}`volumential.tables.table`, and
{mod}`volumential.fmm.sumpy` support both the hypersingular integral fractional
Laplacian $(-\Delta)^s$ ($0 < s < 1$, Fourier symbol $|\xi|^{2s}$) and the
weakly singular Riesz potential $(-\Delta)^{-s}$ ($0 < s < d/2$, Fourier symbol
$|\xi|^{-2s}$) in 1D, 2D, and 3D.

## Normalization constants and kernels

- {func}`volumential.kernels.free_space.fractional_laplacian_constant` computes
  $C_{d, s} = \frac{2^{2s} \Gamma(d/2 + s)}{\pi^{d/2} |\Gamma(-s)|}$ via
  log-gamma arithmetic, guarding the $s \to 0^+$ and $s \to 1^-$ limits.
- {func}`volumential.kernels.free_space.riesz_potential_constant` computes
  $\gamma_{d, 2s} = \frac{\Gamma(d/2 - s)}{2^{2s} \pi^{d/2} \Gamma(s)}$ for
  $0 < s < d/2$ (recovering $\gamma_{3, 2} = 1/(4\pi)$ for 3D Laplace while
  guarding the 2D logarithmic pole at $s = 1$).
- {class}`volumential.kernels.free_space.FractionalLaplacianKernel` represents
  $-C_{d, s} |x - y|^{-(d + 2s)}$ (homogeneity $-2s$ after box integration).
- {class}`volumential.kernels.free_space.RieszPotentialKernel` represents
  $\gamma_{d, 2s} |x - y|^{-(d - 2s)}$ (homogeneity $+2s$ after box
  integration, integrable by Duffy radial quadrature for arbitrary
  `quad_order`).

Both kernels support exact single-table homogeneous scaling on adaptive
multi-level trees via {func}`volumential.kernels.symmetry.inferred_scaling_spec`.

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

table = fractional_cell_constant_table(dim=2, s=0.5, source_box_extent=1.0)
```

Supply either a single root-level table (scaled automatically as $h^{-2s}$) or
one table per active level with `quad_order=1`, `potential_kind=2`, and
uncompressed `sumpy` volume-Taylor expansions for `table.integral_knl`.

### Extent-aware graded meshes and source quadrature refinement

On adaptive graded meshes, setting `target_extent_factor` in
{func}`volumential.mesh.meshgen.build_geometry_info` and `extent_aware=True`
in {func}`volumential.fmm.driver.drive_volume_fmm` routes close List 3 and
List 4 interactions directly through `eval_direct_p2p`. To resolve source-box
integrals accurately across refinement boundaries—especially for low-order
collocation (`quad_order=1`) or strongly graded non-local kernels—pass
`close_quadrature_order` (for List 3-close and List 4-close P2P),
`list4_upsampling` (for List 4 P2L), and `p2m_quadrature_order` (for P2M
multipole moments) to {class}`volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`
or {func}`volumential.fmm.driver.make_volume_fmm_wrangler`:

```python
wrangler = make_volume_fmm_wrangler(
    queue,
    trav,
    table.integral_knl,
    table,
    quad_order=1,
    fmm_order=4,
    potential_kind=2,
    list4_upsampling=4.0,
    close_quadrature_order=4,
    p2m_quadrature_order=4,
)
(out,) = drive_volume_fmm(trav, wrangler, weights * rho, rho, extent_aware=True)
```

Evaluating the graded 2D half-Laplacian meshes (`test/test_fractional_cell_constant.py`
and `test/test_fractional_laplacian.py`) with `target_extent_factor=0.6` against
the analytic face-formula cell reference gives:

| Cells | FMM order | Source rule (P2M / List 4 / close) | Relative L2 vs. exact cells |
|---:|---:|---|---:|
| 16 | 2 | midpoint (`1 / 1 / 1`) | 4.114e-3 |
| 16 | 2 | upsampled (`4 / 4 / 4`) | 1.715e-4 |
| 16 | 4 | upsampled (`4 / 4 / 4`) | 9.559e-6 |
| 49 | 2 | midpoint (`1 / 1 / 1`) | 2.035e-2 |
| 49 | 2 | upsampled (`4 / 4 / 4`) | 1.476e-3 |
| 49 | 4 | upsampled (`4 / 4 / 4`) | 8.842e-5 |

Default behavior (`close_quadrature_order=None`, `p2m_quadrature_order=None`)
remains unchanged for existing point-target workflows.

## Weakly singular Riesz potential (`(-Δ)^(-s)`)

For $0 < s < d/2$, {class}`volumential.kernels.free_space.RieszPotentialKernel`
builds high-order near-field tables directly via Duffy radial quadrature and
runs through the standard `potential_kind=1` volume FMM (including adaptive
extent-aware trees with `close_quadrature_order`):

```python
from volumential.kernels import RieszPotentialKernel
from volumential.tables.table import NearFieldInteractionTable

kernel = RieszPotentialKernel(dim=3, s=0.5)
table = NearFieldInteractionTable(4, dim=3, sumpy_kernel=kernel, source_box_extent=1.0)
table.build_table(queue=queue)
```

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

When `table.integral_knl` is a {class}`~volumential.kernels.free_space.FractionalLaplacianKernel`,
calling `table.build_kernel_exterior_normalizer_table()` infers `s` automatically.
This routine supports interior targets in 1D, 2D, and 3D and incorporates the
source-box extent in its normalization. The weakly singular Duffy builder
explicitly rejects hypersingular fractional Laplacian kernels, and inverse
evaluation with `potential_kind=2` validates the exterior array before upload.

## Related

- {mod}`volumential.tables.table` and {mod}`volumential.kernels.free_space` —
  API reference for fractional/Riesz kernels, table builders, and exterior
  normalizers.
- {doc}`volume-fmm-workflow` — `extent_aware=True` and `target_extent_factor`
  setup.
- {doc}`supported-kernels` — fractional Laplacian and Riesz potential
  validation coverage.
