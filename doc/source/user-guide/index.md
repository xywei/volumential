# User guide

How the volume FMM is put together, and what each part of it costs you.

```{toctree}
:maxdepth: 1

volume-fmm-workflow
near-field-anatomy
choosing-a-wrangler
nearfield_symmetry
table-build-routing
derivative_support
free-space-components
helmholtz_split
m1_kernels
validation_matrix
```

{doc}`volume-fmm-workflow` is the one to read first: it walks the pipeline from
a box mesh to a potential and says which module owns each stage.
{doc}`near-field-anatomy` is the visual bridge for a newcomer: one target box,
the table-driven neighborhood, and the far-field FMM path. The remaining
pages go deep on the parts that are not obvious from the source —
{doc}`nearfield_symmetry` on why the stored table is far smaller than the
number of interactions it serves and what the SQLite cache actually holds;
{doc}`table-build-routing` on how a table build is routed, how the loud
fallback to the slow scalar builder announces itself, and how to refuse a table
whose provenance cannot be verified;
{doc}`derivative_support` on the derivative wrappers and their sign
bookkeeping; {doc}`helmholtz_split` on the near-field split that makes one
table family serve a range of wave numbers.

{doc}`choosing-a-wrangler` is the one to read before quoting a far-field
timing: which of the two wranglers to prefer for which kernel, dimension and
device class, with the measurements behind the advice. It changes no default.

{doc}`m1_kernels` and {doc}`validation_matrix` record what is supported and
what is actually tested, so a gap shows up as a gap rather than as an absent
test name.
