"""Measure point-sum Stokes scaling and Gaussian quadrature of 1/r in free space."""

import json
from math import pi
from statistics import median
from time import perf_counter

import numpy as np

from volumential import free_space_kernels as op
from volumential.nearfield_potential_table import sumpy_kernel_to_lambda


def measure(evaluate):
    timings = []
    for _ in range(4):
        start = perf_counter()
        values = evaluate()
        timings.append(perf_counter() - start)
    return values, timings[0], median(timings[1:])


def stokes_samples():
    mu = 1.2
    start = perf_counter()
    velocity = [[sumpy_kernel_to_lambda(op.stokes_velocity(3, i, j, mu=mu))
                 for j in range(3)] for i in range(3)]
    pressure = [sumpy_kernel_to_lambda(op.stokes_pressure(3, j)) for j in range(3)]
    samples = {"setup_s": perf_counter() - start, "samples": []}
    for count in (64, 128, 256, 512):
        rng = np.random.default_rng(591)
        sources, targets, forces = rng.normal(size=(3, 3, count))
        # One target and one source axis; chunk targets to bound scratch memory.
        def evaluate():
            result = np.empty((4, count))
            for lo in range(0, count, 32):
                block = slice(lo, lo + 32)
                d = targets[:, block, None] - sources[:, None, :]
                for i, row in enumerate([*velocity, pressure]):
                    result[i, block] = sum(np.sum(f(*d)*force, axis=1)
                                           for f, force in zip(row, forces, strict=True))
            return result

        actual, first, warm = measure(evaluate)
        d = targets[:, :, None] - sources[:, None, :]
        r = np.linalg.norm(d, axis=0)
        projection = np.sum(d*forces[:, None, :], axis=0)
        ref_velocity = -np.sum(forces[:, None, :]/r + d*projection/r**3, axis=2)/(8*pi*mu)
        ref_pressure = -np.sum(projection/r**3, axis=1)/(4*pi)
        samples["samples"].append(dict(
            n=count, first_s=first, warm_s=warm,
            velocity_relative_l2=np.linalg.norm(actual[:3]-ref_velocity)/np.linalg.norm(ref_velocity),
            pressure_relative_l2=np.linalg.norm(actual[3]-ref_pressure)/np.linalg.norm(ref_pressure)))
    return samples


def gaussian_samples():
    r = np.geomspace(0.5, 2., 8192)
    zeros = np.zeros_like(r)
    samples = []
    # 1/r = 2/sqrt(pi) integral_0^infty exp(-r² t²) dt.
    # Truncate at 12 and apply Gauss–Legendre on [0,12].
    for nterms in (4, 8, 16, 32):
        start = perf_counter()
        nodes, weights = np.polynomial.legendre.leggauss(nterms)
        kernel = op.sum_of_gaussians(3, 12*weights/np.sqrt(pi), (6*(nodes+1))**2)
        value = sumpy_kernel_to_lambda(kernel)
        setup = perf_counter()-start
        approx, first, warm = measure(lambda: value(r, zeros, zeros))
        samples.append(dict(terms=nterms, setup_s=setup, first_s=first, warm_s=warm,
                            max_relative_error=float(np.max(abs(r*approx-1)))))
    return samples


def scaling_case(kernel, geometry, backend, count, tolerance):
    """Time one 3D free-space particle problem in a fresh Linux process."""
    import platform
    import resource
    from importlib.metadata import version

    from sumpy.kernel import LaplaceKernel

    if platform.system() != "Linux":
        raise ValueError("peak RSS units in this benchmark require Linux")
    rng = np.random.default_rng(1847)
    sources, targets = rng.uniform(-1., 1., (2, 3, count))
    if geometry == "graded":
        # Place 75% of both populations in a cube ten times smaller per axis.
        for points in (sources, targets):
            points[:, :3*count//4] *= 0.1
    forces = rng.normal(size=(3, count))
    setup_start = perf_counter()
    if backend == "direct":
        entries = ([[sumpy_kernel_to_lambda(LaplaceKernel(3))]] if kernel == "laplace"
                   else [[sumpy_kernel_to_lambda(op.stokes_velocity(3, i, j))
                          for j in range(3)] for i in range(3)])

        def evaluate():
            result = np.empty((len(entries), count))
            for lo in range(0, count, 32):
                block = slice(lo, lo+32)
                d = targets[:, block, None] - sources[:, None, :]
                for i, row in enumerate(entries):
                    result[i, block] = sum(np.sum(f(*d)*forces[j], axis=1)
                                           for j, f in enumerate(row))
            return result
    else:
        from fmm3dpy import lfmm3d, stfmm3d

        def evaluate():
            if kernel == "laplace":
                out = lfmm3d(eps=tolerance, sources=sources, charges=forces[0],
                             targets=targets, pgt=1)
            else:
                # Translate positive FMM3D point forces to Sumpy's delta-source sign.
                out = stfmm3d(eps=tolerance, sources=sources, stoklet=-forces,
                              targets=targets, ifppregtarg=1)
            if out.ier:
                raise RuntimeError(f"FMM3D returned error {out.ier}")
            return out.pottarg.reshape(-1, count)
    setup = perf_counter()-setup_start
    actual, first, warm = measure(evaluate)
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

    # Compare against closed forms on 48 evenly spaced target indices, after
    # the RSS reading so reference scratch does not enter the high-water mark.
    ids = np.linspace(0, count-1, min(count, 48), dtype=int)
    d = targets[:, ids, None] - sources[:, None, :]
    r = np.linalg.norm(d, axis=0)
    if kernel == "laplace":
        reference = np.sum(forces[0]/r, axis=1)[None, :]/(4*pi)
    else:
        projection = np.sum(d*forces[:, None, :], axis=0)
        reference = -np.sum(forces[:, None, :]/r + d*projection/r**3, axis=2)/(8*pi)
    error = float(np.linalg.norm(actual[:, ids]-reference)/np.linalg.norm(reference))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"sampled relative L2 error {error} exceeds {tolerance}")
    return dict(kernel=kernel, geometry=geometry, backend=backend, n=count,
                requested_tolerance=tolerance, setup_s=setup, first_s=first,
                warm_s=warm, targets_per_second=count/warm, peak_rss_mib=peak_mib,
                reference_targets=len(ids), relative_l2=error,
                numpy=version("numpy"), fmm3dpy=version("fmm3dpy") if backend=="fmm3d" else None)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaling-case", choices=["laplace", "stokes"])
    parser.add_argument("--geometry", choices=["uniform", "graded"], default="uniform")
    parser.add_argument("--backend", choices=["direct", "fmm3d"], default="direct")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    args = parser.parse_args()
    if args.scaling_case:
        if args.count < 2 or not 0 < args.tolerance < 1:
            parser.error("count must be >= 2 and tolerance in (0, 1)")
        print(json.dumps(scaling_case(args.scaling_case, args.geometry, args.backend,
                                      args.count, args.tolerance)))
    else:
        print(json.dumps({"stokes": stokes_samples(), "gaussian": gaussian_samples()}, indent=2))
