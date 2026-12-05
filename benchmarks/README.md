# Benchmarks

Run these commands from the repository root in an environment with the
`benchmark` extra installed. Use fresh output directories on a filesystem
that supports NetCDF writes; large runs should use a batch allocation.

## Coverage and remaining work

| Area | Current coverage | Remaining work |
| --- | --- | --- |
| Convergence | Fixed-input nested grids, calculation-bandwidth sweeps, sampled pairwise comparisons and manufactured vertical refinement. | Vertical convergence on independently resolved atmospheric levels and input-information convergence. Reducing an interpolated vertical stencil does not add vertical information. |
| Accuracy | Manufactured regression tests, sampled pairwise references, component closure and experimental local-budget checks. | Broader independent global accuracy and conservation checks, including boundaries and realistic vertical structure. |
| Performance | Repeated harmonic thread scaling with process RSS; existing experimental FFT and Numba timings. | A consistent repeated runtime, peak-memory and thread-scaling comparison for all three backends. |
| Cross-code | External FlowSieve horizontal Gaussian comparison, with native output and the connection-adjusted diagnostic reported separately. | Equivalent-work stage timings and an explicitly timed diagnostic; the native executable performs additional work and its projection is not timed. |
| Reproducibility | Input preparation tools, configurable drivers, JSON/NetCDF results and provenance in the scaling and FlowSieve reports. | Consistent provenance, dependency and build configuration capture across all experiments and preprocessing steps. |

## Fixed-field convergence

The [fixed-field driver](../experiments/group_filter/harmonic_fixed_field_convergence.py)
projects a single three-level field once, synthesizes it on nested grids,
and compares LES and increment transfers at common nodes and six common
pairwise origins. Its command and limitations are in the
[main README](../README.md#small-synthetic-benchmark).

## Fixed-input bandwidth sweep

```bash
PYTHONPATH=src:. python -m benchmarks.harmonic_bandwidth \
  --input /path/to/filtered.nc --output-dir /path/to/new-results \
  --input-lmax 16 --lmax 31 63 --base-nlat 129 --base-nlon 256 \
  --factors 1 2 --support-km 2000 --threads 8
```

Each degree runs the fixed-field experiment in a fresh process, including
its sampled pairwise checks. The sweep verifies identical projected input
coefficients, synthesized fields, pressure, density, radii, longitude
origin and filter scale.
For every grid it reports component differences against the largest
calculation degree, in addition to the individual grid-refinement reports.
Calculation/output degree and product-analysis bandwidth change together;
the largest degree is a comparison reference, not necessarily a converged
or exact solution. Input-information and vertical convergence are separate
questions. The summary records input and source hashes, Git state and host
information. Per-run memory is the fixed-field driver's main-process peak,
not the peak of its pairwise subprocesses.

## Manufactured vertical refinement

```bash
PYTHONPATH=src:. python -m benchmarks.harmonic_vertical \
  --output-dir /path/to/new-results --steps 0.4 0.2 0.1 0.05
```

This nondimensional case uses a continuous cubic pressure profile for radial
velocity and a hydrostatically consistent varying-density reference. Every
stencil samples that same continuous field at new pressure levels. LES and
increment components are compared with an analytic continuum-derivative
reference using independent adaptive kernel quadrature. JSON records
area-weighted and maximum errors, component closure, total-error orders and
timings; NetCDF contains the fields, analytic reference and stencil geometry.
Error orders can cease to converge at the angular-quadrature or floating-point
floor. This manufactured case is not validation of atmospheric vertical
resolution or boundaries.

## Paired harmonic thread scaling

```bash
PYTHONPATH=src:. python -m benchmarks.harmonic_scaling \
  --input /path/to/filtered.nc --output-dir /path/to/new-results \
  --lmax 63 --support-km 2000 --threads 1 4 8 --repetitions 3
```

This executes the existing three-level LES and increment benchmark in
fresh processes, verifies all transfer components against the first run,
and records process time, compute time, peak RSS, Git state and input
checksum. Runs are sequential; filesystem cache, node sharing and CPU
placement may affect timing. Peak RSS refers to each Python process and is
reported in KiB on Linux.

## External FlowSieve horizontal transfer

```bash
PYTHONPATH=src:. python -m benchmarks.flowsieve_horizontal \
  --input /path/to/filtered.nc --output-dir /path/to/new-results \
  --flowsieve /path/to/coarse_grain_helmholtz.x \
  --lmax 319 --filter-scale-km 2000 --threads 8
```

Install and build FlowSieve separately; no FlowSieve source is included
here. Its build must enable spherical coordinates, Gaussian kernel
(`KERNEL_OPT=2`), horizontal Helmholtz transfer, full output and the
`coarse_uu`, `coarse_uv`, `coarse_vv`, velocity and `Pi_Helm` fields.
The benchmark supplies a grid without exact pole rows, so disable automatic
extension to the poles in that build.
The benchmark checks the output kernel flag, radius, coordinates and scale.
If the local HDF5 library traps during initialization or NetCDF silently
ignores write failures, those environment-specific issues must be resolved
in the external build. Record the build configuration and changes alongside
the results.

Both codes use one common projected 200 hPa horizontal field and Gaussian
profile `exp(-(2 * distance / filter_scale)**2)`. LoSSETT uses a
spherically normalized profile truncated at five profile widths; the
FlowSieve discrete search bounds can include a few points beyond that
radius. Thus the kernels and grids are approximately matched, not identical
discrete operators. FlowSieve's exact-pole rows are omitted. Potentials
are generated harmonically by this benchmark; native FlowSieve projection
is not timed.

The report includes raw `Pi_Helm` and a separately calculated
connection-adjusted diagnostic. The latter is not native FlowSieve output.
The external executable also calculates additional diagnostics and reads and
writes files, so its process wall time and peak RSS are **not** an
equivalent-work comparison with LoSSETT's timed compute stages. Both
programs are run as single processes with the requested OpenMP/transform
thread count; this does not measure MPI scaling. The FlowSieve peak is
the largest single child-process RSS, not an aggregate process-tree peak.
