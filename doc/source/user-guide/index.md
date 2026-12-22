# User guide

How the volume FMM is put together, what each part costs, and how to pick the
right table builder and wrangler.

```{toctree}
:maxdepth: 1

volume-fmm-workflow
near-field-anatomy
choosing-a-wrangler
windowed-rke-tables
identity-tables
nearfield_symmetry
table-build-routing
derivative_support
fractional-laplacian
free-space-components
dmk-solver
mixed-precision-solvers
pytential-interop
supported-kernels
```

Start with {doc}`volume-fmm-workflow` for the full pipeline from box mesh to
potential and the modules behind each stage, or {doc}`near-field-anatomy` for a
visual walkthrough of Lists 1–4 and adaptive List 4 upsampling.

- {doc}`choosing-a-wrangler` compares the `sumpy`, `pyfmmlib`, and Flatiron
  far-field backends alongside PDE-conforming acceleration and portable Loopty
  0.8 canonical-orbit List 1 evaluation.
- {doc}`windowed-rke-tables` shows how to assemble certified Helmholtz, Yukawa,
  and damped near-field tables via separable windowed RKE channels.
- {doc}`identity-tables` builds 3D Laplace and 2D Laplace (potential and
  gradient) near-field tables by a dimension-reducing identity, without
  OpenCL, and shows how to register one so that a solve uses it.
- {doc}`nearfield_symmetry` explains hyperoctahedral orbit reduction, compact
  SQLite v5.0 storage, and how {mod}`volumential.tables.list1` evaluates
  canonical tables on CPU and GPU devices.
- {doc}`table-build-routing` covers target-grouped Duffy quadrature routing,
  strict provenance checks, and `DuffyBuildConfig` rules.
- {doc}`derivative_support` documents target, source, and regularized mixed
  derivative tables and wrangler support.
- {doc}`fractional-laplacian` covers the cell-constant fractional Laplacian
  tables and exterior zero-extension normalizer.
- {doc}`dmk-solver` introduces Dual-Space Multilevel Kernel-Splitting (DMK),
  table-free Box-DMK, and optional Flatiron `dmk` / `BoxDMK` bridges across
  Laplace, Yukawa, Stokes, Helmholtz, and 3D Maxwell.
- {doc}`mixed-precision-solvers` shows how to solve second-kind volume integral
  equations to full `FP64` accuracy using mixed-precision Flexible GMRES
  (FGMRES) and iterative refinement with `fp32` / `fp16_mixed` inner DMK or
  PDE-conforming FMM preconditioners.
- {doc}`pytential-interop` explains how to use
  {class}`~volumential.source.VolumePotentialSource`,
  {func}`~volumential.source.V`,
  {meth}`~volumential.source.VolumePotentialSource.interpolate`, and generic
  `sumpy` kernels inside {mod}`pytential` expressions and coupled
  volume–boundary integral equations.
- {doc}`supported-kernels` consolidates the supported kernel matrix and CI
  validation tiers in one place.
