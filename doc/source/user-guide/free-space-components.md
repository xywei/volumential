# Free-space kernel components

Use `volumential.kernels.free_space` to construct a scalar kernel for each
Cartesian component of a free-space operator. Component indices start at zero.
The displacement points from source to target. Sum over the source component
to assemble a vector field.

| Operator | Dimensions | Component constructors |
|---|---|---|
| Stokes flow | 2, 3 | `stokes_velocity(dim,i,j,mu=...)`, `stokes_pressure(dim,j)`, `stokes_stress(dim,i,j,k)` |
| Isotropic linear elasticity | 2 (plane strain), 3 | `kelvin_displacement(dim,i,j,lame_lambda=...,mu=...)`, `kelvin_stress(dim,i,j,k,...)` |
| Biot–Savart | 3 | `biot_savart(i,j)` multiplies current component j, with unit coupling |
| Maxwell vector potential | 3 | `maxwell_vector_potential(i,j,wave_number=...)`, `maxwell_curl(i,j,wave_number=...)` |
| Radial basis | 2, 3 | `radial_basis(dim,family,epsilon=...)`, `sum_of_gaussians(dim,weights,exponents)` |
| Power of the distance | 2, 3 | `distance_power(dim,power,logarithm=...)`, without a constant |
| Biharmonic Green function | 2, 3 | Table manager kernel name `"Biharmonic"` |

The Stokes and elasticity signs follow Sumpy's fundamental solutions.
For stress component (i,j) induced by force k, contract the second index
with the target normal to obtain traction. Maxwell components use the
complex outgoing Green function exp(ikr)/(4πr) and its first curl. A full
electric-field dyadic would also require the distributional second derivative.
The other constructors produce real kernels.

The radial basis families accept `"gaussian"`, `"multiquadric"`,
`"inverse-multiquadric"`, and `"thin-plate-spline"`. For a Gaussian mixture
the weights can have either sign and each exponent must be positive.

Pass the symbolic object to the table manager and use its representation as
the kernel name so that different material parameters and component indices
have distinct cache entries. The tables of `stokes_velocity`,
`kelvin_displacement`, `stokes_stress` and `kelvin_stress` are assembled without
quadrature, up to order 16, or 14 for the 3D stresses with a repeated index
({ref}`requests-auto-builds-by-recipe`). Those of the kernels without a
recipe are built by Duffy quadrature, which uses `queue`.

```python
from volumential.kernels.free_space import stokes_velocity

kernel = stokes_velocity(3, 0, 1, mu=1.5)
table, recomputed = manager.get_table(
    dim=3, kernel_type=repr(kernel), q_order=2, source_box_level=0,
    sumpy_knl=kernel, queue=queue,
)
```

The component tests compare both stresses against finite differences of
displacement or velocity, the Maxwell curl against a differentiated vector
potential, and Biot–Savart against direct cross products. End-to-end FMM
convergence, near-field table convergence and timings require separate
measurements for each kernel and backend.

Two manufactured boundary solutions check the 2D operators independently.
On the unit disk, the biharmonic Green identity recovers a cubic polynomial
from its boundary values and derivatives. Elastic reciprocity recovers an
affine displacement from independently prescribed displacement and traction.
Additional physical references are the axial field of a circular current
loop and velocity and pressure from a random cloud of 3D point forces.

## Direct-sum and Gaussian-mixture measurements

The historical point-kernel measurements below used Python 3.13, NumPy 2.5.1,
and one host CPU thread, with arrays in double precision (correctness of the
underlying component kernels is exercised continuously in
`test/test_free_space_components.py`, and end-to-end 2D volume examples live in
`examples/biharmonic_plate_2d.py` and `examples/stokes_volume_2d.py`). Each
warm time is the median of three repeats after the first evaluation. These
measurements cover only the point kernels; volume-FMM setup, traversal, and
table timings are separate quantities.

The Stokes study evaluates all three velocity components and pressure for
N sources and N targets. The independent reference uses vector dot products.
Construction of the twelve scalar callables took 1.48 s.

| N | First (ms) | Warm (ms) | Velocity relative L2 | Pressure relative L2 |
|---:|---:|---:|---:|---:|
| 64 | 3.67 | 3.40 | 3.29e-15 | 2.34e-16 |
| 128 | 10.81 | 9.75 | 3.24e-15 | 1.33e-16 |
| 256 | 35.13 | 34.72 | 3.28e-15 | 2.99e-16 |
| 512 | 133.96 | 135.64 | 3.28e-15 | 4.79e-16 |

For the Gaussian study, write 1/r as the integral of
$(2/\sqrt{\pi})\exp(-r^2 t^2)$ over positive t. Truncate at t=12, approximate
the integral with Gauss–Legendre nodes, and evaluate the resulting mixture at
8,192 geometrically spaced radii from 0.5 to 2. These errors
apply to this interval and quadrature rule.

| Terms | Construct callable (ms) | First (ms) | Warm (ms) | Max relative error |
|---:|---:|---:|---:|---:|
| 4 | 80.57 | 0.54 | 0.51 | 7.07e-1 |
| 8 | 75.16 | 1.04 | 1.04 | 1.00e-1 |
| 16 | 149.88 | 2.13 | 2.08 | 7.49e-4 |
| 32 | 305.24 | 4.11 | 4.07 | 5.33e-9 |
