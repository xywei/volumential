# Design notes

Core mechanisms in Volumential combine mathematical structure with
statically checked `loopty` CPU/GPU kernels in ways that are easier to grasp
when the equations and live `@kernel` definitions sit side by side. These pages
explain what each mechanism *is*, what guarantees it carries, where in the tree
it lives, and embed the actual executable kernels directly from `volumential/`.

```{toctree}
:maxdepth: 1

loopty-kernels
pde-conforming-fmm
orbit-canonicalization
windowed-channels
identity-tables
unequal-lists
bound-calls
```

- {doc}`loopty-kernels` — the 6-layer acyclic architecture, how to read
  Volumential's `loopty` `@kernel` annotations, single-`cc` `StageBundle`
  compilation, CPU/GPU `Schedule`s, a worked sum-factorized tensor contraction
  example, and the core kernel catalog.
- {doc}`pde-conforming-fmm` — local particular-solution splitting, muted-bubble
  stripping ($O(q^6) \to O(q^4)$ in 3D), $2^d$-way parity blocking, positive-octant
  butterfly decoding, and fused L2P kernels.
- {doc}`orbit-canonicalization` — hyperoctahedral orbit reduction, closed-form
  arithmetic addressing, and the portable CPU/GPU List 1 CSR and 2D Laplace
  displacement kernels.
- {doc}`windowed-channels` — Gaussian-windowed singular channels and certified
  parameter-sweep assembly for Helmholtz, Yukawa, and damped waves.
- {doc}`identity-tables` — 3D Laplace, and 2D Laplace potential and
  gradient, near-field tables from a dimension-reducing identity in the
  Legendre basis: an edge closed form, face and volume recurrences, slab and
  tensor Gauss routes for far targets, and strict refusal where no route is
  admissible.
- {doc}`unequal-lists`: List 3 and List 4 of an adaptive tree with one matrix per
  symmetry class of box positions and one matrix product per class, or, for 3D
  Laplace at higher order, through plane waves.
- {doc}`bound-calls`: why the second solve of a solver with compiled C is faster than
  the first, what is kept between solves, and what is still checked.

Everything on these pages is implemented and tested in the repository; nothing
here is a plan, except a section titled "Scope of this release", which names
the extensions an interface is shaped for and says that they are not
implemented. Where a page states a bound, it is the bound the code computes
and records, not a sharper one from a manuscript.
