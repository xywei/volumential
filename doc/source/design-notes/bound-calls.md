(bound-calls)=
# Compiled calls that are checked once

With compiled C (`backend="loopty-c"`) a solve is a sequence of some 70 to 700 calls
of compiled kernels. Loopty checks the arguments of a kernel in every call: shapes,
strides, types, overlap, and the range of index arrays. The check takes 0.1 to 1 ms.
On a small tree most kernels run for 10 to 200 microseconds, so the checks took more
time than the work.

Between two solves of one solver only the values of the arrays change. So the native C
path makes the checks once, when Loopty binds a call to its arrays, and makes the
bound call again in later solves. No check is switched off. A bound call still
compares the address, the shape, the strides and the type of each of its arrays, which
takes a few microseconds.

**A program that solves once gains nothing.** The first solve does all checks, and
binding is a little work on top. The gain starts with the second solve, and from the
third solve on nothing is bound any more.

## What is kept

Each solver has a `SolverCalls` object (`volumential/_runtime/native_c_backend.py`). It
holds three things:

- **Arrays that stay.** Expansions, potentials and work arrays have names and keep
  their memory from one solve to the next. Without that no call could be bound. They
  were allocated in each solve before, so the memory in use between two solves grows
  by about their size.
- **Stages.** A driver of M2M, M2L or L2L does its work through an object with the
  methods `on` (a compiled kernel), `zero` and `do`. In the first solve this object
  writes down the steps. A later solve with the same arrays and plans repeats the
  steps and does not enter the driver.
- **Single calls.** Every other call of a compiled kernel in a solve is found again by
  the kernel and by the address, shape, strides and type of its arrays. This covers
  P2M, L2P, List 1, List 3, List 4 and batches of right-hand sides without changes in
  their code. Calls that four solves did not use are dropped.

This holds for {mod}`volumential.fmm.exp_m2l`, {mod}`volumential.fmm.taylor_m2l` and
{class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM`, for real and complex
fields, and for storage in 16 bits. The results are the same to the last bit as
without it. OpenCL is not touched.

## What is checked in each solve

- Calls that read or write arrays of the caller. These are at most three per batch of
  several right-hand sides, where the columns are packed and unpacked. A call on them
  could be kept, but it would hold the arrays of the caller, and would rarely be found
  again.
- One short call per solve that clears an array of the folded List 1.
- Calls outside a solve, such as a single stage that is called by hand.
- All calls of a solve that streams its lists from outside main memory. It exists to
  save memory, so it keeps nothing.

## What is safe

- **Results.** An array that is returned never changes in a later solve. A result in
  kept memory is copied before it is returned, also from a single stage.
- **Index arrays** become read-only when a call is bound, with all arrays that they are
  views of. NumPy then refuses to change them. Two things are not detected: a writable
  view that was taken before, and another array that is put into a plan by hand.
- **Failure.** A stage that raises an error drops its steps. The next solve starts
  afresh.
- **Two threads.** With compiled C, a second Python thread that calls `solve` or
  `solve_batch` of the same solver waits until the first one is done. This includes the
  solves that keep nothing: `list1_only`, `traversal_mode="explicit_csr"` and lists that
  are streamed from outside main memory. Two solvers do not wait for each other. Single
  stages called by hand, and a solver given to
  {func}`~volumential.fmm.native_driver.drive_native_fmm` directly, do not wait. They
  must not run at the same time as a solve of the same solver.
- **Interrupts.** After a `KeyboardInterrupt` in a solve the next solve is right.
- **Copies.** A shallow copy (`copy.copy`) of a solver shares the kept calls and the
  lock with the original, so the two wait for each other. These solvers cannot be
  deep-copied or pickled, which was so before.
- **Memory** goes away with the solver, for the two adaptive engines at the next garbage
  collection. `solver._solver_calls.clear()` frees it earlier.

## What it gives

Time of a later solve in milliseconds, before and after, for the 3D Laplace potential
on a server CPU with AVX-512. Before and after ran in turns on the same cores. The
uniform grids use the uniform solver, the two adaptive trees
{mod}`volumential.fmm.taylor_m2l` with a folded near field.

| Tree | Nodes | `tol` | 1 thread | faster | 4 threads | faster |
| --- | --- | --- | --- | --- | --- | --- |
| uniform, 64 boxes, order 8 | 32768 | 1e-4 | 9.5 to 2.7 | 3.5 | 8.2 to 1.4 | 5.7 |
| uniform, 64 boxes, order 10 | 64000 | 1e-6 | 13.8 to 6.7 | 2.1 | 10.3 to 3.2 | 3.2 |
| uniform, 512 boxes, order 10 | 512000 | 1e-8 | 127 to 101 | 1.25 | 52 to 37 | 1.4 |
| adaptive, 694 leaves, order 6 | 149904 | 1e-4 | 84 to 30 | 2.8 | 65 to 12 | 5.3 |
| adaptive, 1471 leaves, order 6 | 317736 | 1e-6 | 161 to 89 | 1.8 | 101 to 30 | 3.4 |
| adaptive, 2976 leaves, order 6 | 642816 | 1e-8 | 516 to 400 | 1.3 | 222 to 125 | 1.8 |
| deep adaptive, 869 leaves, order 4 | 55616 | 1e-4 | 93 to 23 | 4.2 | 78 to 11 | 7.3 |
| deep adaptive, 869 leaves, order 6 | 187704 | 1e-6 | 129 to 56 | 2.3 | 91 to 21 | 4.5 |
| deep adaptive, 1884 leaves, order 6 | 406944 | 1e-8 | 353 to 241 | 1.5 | 178 to 76 | 2.4 |

The first solve of a new solver takes longer than before: up to a fifth on small uniform
grids (13.1 against 15.7 ms at `tol` 1e-4 and 15.3 against 18.6 ms at 1e-5, on one
thread), and up to a tenth on the adaptive trees (0.37 against 0.41 s on the smallest
deep tree). The memory of the process grew by up to 0.2 GB. A batch of 4 or 8
right-hand sides gains as much as a single one, or somewhat less where the columns
share their matrix products (2.3 to 4.5 times).

An older server CPU with AVX2 gains less, since its kernels run longer: 1.1 to 3.3
times on one thread and 1.3 to 5.1 on 4 threads. The smallest gain is on the adaptive
tree with 1471 leaves (1789 to 1624 ms on one thread, 872 to 692 ms on four).

Large trees gain less, since their kernels run longer. The gain is larger on more
threads, since the checks run on one.

What is left of the overhead is mostly the comparison of addresses, 5 to 10
microseconds per call, which is Loopty's own. In the uniform solver some small matrix
products of the near field still run in NumPy on one thread.

## Threads

On 4 threads the compiled calls of M2L together are 3.3 to 3.5 times faster than on
one, measured in one process on the same cores. Four copies of a call on one thread
each run side by side at 95 to 100 percent of full speed, so neither memory nor clock
rate is the limit. Two things are:

- The translation in the plane-wave basis gives each thread the same number of target
  boxes, but not of pairs. The largest share allows a factor of 2.5 to 2.75, and 2.3 to
  2.5 is measured. It is a tenth of the time of M2L. Loopty has no schedule for threads
  other than equal blocks, so this stays.
- Calls under 30 microseconds reach 1.8 to 2.9. They are 2 to 18 percent of the time.

The Python code between two calls runs on one thread. This is why the whole stage
gains less from threads than its calls. A passive waiting policy of the OpenMP runtime
(`OMP_WAIT_POLICY=passive`) makes the calls 15 to 25 percent slower, an active one
changes nothing.
