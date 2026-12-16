# Design notes

Four core mechanisms in Volumential combine mathematical structure with
statically checked `loopty 0.8` OpenCL kernels in ways that are easier to grasp
when the equations and live `@kernel` definitions sit side by side. These pages
explain what each mechanism *is*, what guarantees it carries, where in the tree
it lives, and embed the actual executable kernels directly from `volumential/`.

```{toctree}
:maxdepth: 1

loopty-kernels
pde-conforming-fmm
orbit-canonicalization
windowed-channels
```

- {doc}`loopty-kernels` — the 6-layer acyclic architecture, how to read
  Volumential's `loopty 0.8` `@kernel` annotations and CPU/GPU `Schedule`s, a
  worked sum-factorized tensor contraction example, and the complete 46-kernel
  catalog.
- {doc}`pde-conforming-fmm` — local particular-solution splitting, muted-bubble
  stripping ($O(q^6) \to O(q^4)$ in 3D), $2^d$-way parity blocking, positive-octant
  butterfly decoding, and fused L2P kernels.
- {doc}`orbit-canonicalization` — hyperoctahedral orbit reduction, closed-form
  arithmetic addressing, and the portable CPU/GPU List 1 CSR and 2D Laplace
  displacement kernels.
- {doc}`windowed-channels` — Gaussian-windowed singular channels and certified
  parameter-sweep assembly for Helmholtz, Yukawa, and damped waves.

Everything on these pages is implemented and tested in the repository; nothing
here is a plan. Where a page states a bound, it is the bound the code computes
and records, not a sharper one from a manuscript.
