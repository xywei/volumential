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


if __name__ == "__main__":
    print(json.dumps({"stokes": stokes_samples(), "gaussian": gaussian_samples()}, indent=2))
