# Benchmarks

Run these commands from the repository root in an environment with the
`benchmark` extra installed. Use fresh output directories on a filesystem
that supports NetCDF writes; large runs should use a batch allocation.

## Local and spectral validation checks

These are complementary, focused groups of existing tests, not replacements
for the full test suite or real-field convergence studies. Install the test
dependencies with `pip install -e '.[test]'` and run from the repository root.
The test extra includes SymPy for independent symbolic checks of analytic
references; it is not required for normal LoSSETT use.

Local physical-space checks exercise Cartesian filtering and transfer
components, manufactured spherical transfers, and an independent
rotation-fiber identity:

```bash
PYTHONPATH=src:. python -m pytest -q \
  tests/test_cartesian_filter.py \
  tests/test_harmonic_manufactured_transfer.py \
  tests/test_spherical_flux_identities.py
```

Spectral checks compare local filtering and fluxes with global spectral
relations, including spherical radial transport, and check a fixed
band-limited field on nested grids:

```bash
PYTHONPATH=src:. python -m pytest -q \
  tests/test_filter_spectral_correspondence.py \
  tests/test_spherical_spectral_flux.py \
  tests/test_harmonic_fixed_field_convergence.py
```

The groups overlap conceptually: spherical manufactured tests also use
harmonic calculations, and the spectral tests include local diagnostics.
They do not establish convergence for arbitrary fields, grids or boundaries.
The spectral group includes a manufactured spherical volume-work check with
both radial boundary fluxes and a separate impermeable-boundary control;
it checks inviscid advective energy work, not a complete atmospheric budget.
The benchmark drivers below complement these small regression tests with
explicit resolution, performance and real-field experiments.
See the [validation test guide](../docs/validation-tests.md) for a
purpose-based map of the broader tests and experiments.

The spherical analytic-transfer checks separately cover degree-one poloidal
and degree-two toroidal flows. They compare LES and increment transfers with
independently derived expressions, and check harmonic degree and FFT/pairwise
grid refinement. The symbolic checks verify the projection and moment
algebra and the proposed continuity-compatible vertical construction:

```bash
PYTHONPATH=src:. python -m pytest -q \
  tests/test_spherical_analytic_transfer.py \
  tests/test_spherical_anelastic_analytic.py \
  tests/test_spherical_combined_analytic.py \
  tests/test_spherical_combined_global.py \
  tests/test_spherical_analytic_budget.py \
  tests/test_symbolic_spherical_analytic.py \
  tests/test_symbolic_cartesian_analytic.py
```

The continuity-compatible poloidal/radial test covers total, vertical-normal
and mixed transfers for constant, linear and exponential density profiles.
The full combined toroidal/poloidal/radial reference includes cross terms;
harmonic and FFT checks cover full maps of both totals and all components,
while pairwise checks sample individual locations.
Combined-flow budget terms and their cross terms are also checked against an
independent continuum cubature reference.
Symbolic checks also cover older radial, tensor-divergence and Cartesian
manufactured references.
The [analytic transfer reference](../docs/spherical-analytic-transfer-tests.md)
defines the manufactured fields, exact LES and increment expressions,
filter responses, component formulas and limitations.

## Experimental shell-budget stencil diagnostic

The [shell-budget driver](../experiments/group_filter/benchmark_harmonic_transfer_budget.py)
evaluates a matched local budget with explicit endpoint, continuity and
residual terms. For this experimental diagnostic, users can compare the
original three-level stencil with a narrower stencil obtained by quadratically
interpolating the same velocity data in pressure. This can reduce
finite-difference product-rule error and make the budget more internally
consistent for that reconstruction; it does not add atmospheric information
or establish that the reconstructed budget is physically more accurate.

The current driver is specialized to the first input time and the
150/200/250 hPa levels, with a standard-atmosphere reference. It requires a
matching full-grid transfer reference with the source, time, 200 hPa level,
support radius, coordinates and input projection degree in its metadata.
For example, with such a reference for 2000 km support:

```bash
PYTHONPATH=src:. python -m experiments.group_filter.benchmark_harmonic_transfer_budget \
  --input /path/to/prepared-input.nc --reference /path/to/matching-transfer.nc \
  --output /path/to/existing-output-dir/budget-original.nc \
  --support-km 2000 --lmax 200 --vertical-step-fraction 1
PYTHONPATH=src:. python -m experiments.group_filter.benchmark_harmonic_transfer_budget \
  --input /path/to/prepared-input.nc --reference /path/to/matching-transfer.nc \
  --output /path/to/existing-output-dir/budget-interpolated.nc \
  --support-km 2000 --lmax 200 --vertical-step-fraction 0.1
```

The output filenames and corresponding JSON report filenames must be unused.
The grid must resolve cubic products at the chosen degree; at degree 200
the driver requires at least 603 latitudes and 1203 longitudes.
The fraction 0.1 gives 195/200/205 hPa and is an illustration, not a
universally recommended setting. Compare several fractions and report the
original-stencil result, actual pressures, transfer and budget terms,
continuity defect and residual. The driver records these in its output and
report. Smaller fractions may encounter roundoff or other discretization
limits. A smaller residual is not evidence of atmospheric vertical convergence:
check independently resolved levels and reference-state sensitivity separately.
This option belongs to the experimental budget driver, not the production
`lossett` CLI.

## Five-level ERA5 budget comparison

The separate [five-level benchmark](harmonic_vertical_budget.py) compares
observed 150/200/250 hPa and 175/200/225 hPa stencils with a quadratic
reconstruction of the narrow stencil from the wide levels. It requires a
prepared single-time input with these five levels in order, pressure units
`hPa`, `u`, `v` and geometric `w` on latitude/longitude grids,
`reference_density` on pressure, and `reference_radius_m` anchored at
150 hPa, recorded by `reference_pressure_hpa=150`.
All cases use the same five-level hydrostatic reference profile.
The existing tutorial preparation command produces only three levels;
it does not currently generate this five-level input.

For example, with a matching prepared input and a grid that resolves cubic
products at degree 200, run each case with an unused output filename:

```bash
PYTHONPATH=src:. python -m benchmarks.harmonic_vertical_budget \
  --input /path/to/five-level-input.nc --output /path/to/observed-wide.nc \
  --case observed-wide --support-km 1000 --lmax 200
PYTHONPATH=src:. python -m benchmarks.harmonic_vertical_budget \
  --input /path/to/five-level-input.nc --output /path/to/observed-narrow.nc \
  --case observed-narrow --support-km 1000 --lmax 200
PYTHONPATH=src:. python -m benchmarks.harmonic_vertical_budget \
  --input /path/to/five-level-input.nc --output /path/to/reconstructed-narrow.nc \
  --case reconstructed-narrow --support-km 1000 --lmax 200
```

Each run saves the budget maps and a JSON report with RMS, mean and maximum
statistics, work-consistency check, input checksum, Git state and source
hashes. The reconstruction uses weights `[0.375, 0.75, -0.125]` and
`[-0.125, 0.75, 0.375]` at 175 and 225 hPa, respectively.
For a controlled reference-state sensitivity, repeat an observed-narrow
run with `--reference-density-scale 0.9` or `1.1` and a fresh output name.
This scales the entire input reference-density profile, keeps the 150 hPa
radius anchor fixed, reconstructs the radii hydrostatically, and leaves
the input winds unchanged. It changes the pressure-to-height derivative
and geometry together, while a uniform factor leaves the log-density
gradient unchanged. The factor and resulting density and radii are recorded.
These deliberately prescribed profiles are not independent atmospheric
observations and are not an uncertainty range.
The [validation guide](../docs/validation-tests.md#conservation-local-budgets-and-spectral-identities)
reports the original 1000 and 2000 km results, reference-density sensitivity
and their limitations.
Those results used the prepared input
`/work/scratch-pw5/dship/upscale/LoSSETT/spherical_geometry/era5_real_vertical_refinement_12486647/five_level_input.nc`
with SHA-256 `b362447a6d67df4566daff4b3555698e358c875e154bfad54b2c951d7a864e13`;
this site-specific file is not distributed with the repository.
Prepared five-level inputs must be obtained or generated separately.
These comparisons are experimental and do not establish atmospheric vertical
convergence or full-volume conservation.

## Coverage and remaining work

| Area | Current coverage | Remaining work |
| --- | --- | --- |
| Convergence | Fixed-input nested grids, calculation-bandwidth sweeps, sampled pairwise comparisons and manufactured vertical refinement. | Vertical convergence on independently resolved atmospheric levels and input-information convergence. Reducing an interpolated vertical stencil does not add vertical information. |
| Accuracy | Manufactured regression tests, sampled pairwise references, component closure and experimental local-budget checks. | Broader independent global accuracy and conservation checks, including boundaries and realistic vertical structure. |
| Performance | Fresh-process harmonic, FFT and complete combined pairwise timings and peak RSS. Harmonic supports transform thread scaling. | Controlled real-field three-backend comparisons, pairwise process partitioning and demonstrated FFT thread scaling. |
| Cross-code | External FlowSieve horizontal Gaussian comparison, with native output and the connection-adjusted diagnostic reported separately. | Equivalent-work stage timings and an explicitly timed diagnostic; the native executable performs additional work and its projection is not timed. |
| Reproducibility | Input preparation tools, configurable drivers, JSON/NetCDF results and provenance in the scaling and FlowSieve reports. | Consistent provenance, dependency and build configuration capture across all experiments and preprocessing steps. |

## Cartesian benchmarks

```bash
PYTHONPATH=src:. python -m benchmarks.cartesian_manufactured \
  --output-dir /path/to/new-cartesian-refinement --grids 16 32 64 \
  --vertical-steps 0.4 0.2 0.1 0.05
PYTHONPATH=src:. python -m benchmarks.cartesian_performance \
  --output-dir /path/to/new-cartesian-performance --grids 32 64 128 --repetitions 3
PYTHONPATH=src:. python -m benchmarks.cartesian_monc \
  --velocity-file /path/to/monc-3d.nc --reference-file /path/to/monc-1d.nc \
  --output-dir /path/to/new-cartesian-monc --time 21600 --height 980 \
  --support-radius 800 --widths 3 5 7
```

The manufactured benchmark samples a fixed continuous periodic field on
nested grids with fixed physical H support. The highest discrete grid is a
comparison reference, not an exact horizontal solution. Its vertical
experiment samples a continuous cubic profile at progressively smaller
steps and compares each component with the analytic vertical derivative.
It checks selected origins against direct displacement sums and verifies
full-grid transfer and geometric-factor closure. Results are nondimensional.

The performance benchmark runs the complete matched increment, LES and LES
orientation workloads in fresh processes. It reports H-to-G kernel,
increment, LES and orientation stage timings, whole-process wall time and
peak RSS. LES includes filtered velocity, stress and gradient; orientation
reuses that stress and gradient. Stage timings exclude validation, while
process time includes startup, validation and output. The synthetic input
is identical across repetitions for each grid; this is not a thread or
distributed scaling benchmark.

The MONC benchmark runs the existing compatible reconstruction, independent
partition checks, matched increment and LES components and orientation
factors for each specified vertical stencil width in separate processes.
It records input checksums, configuration, per-process wall time and peak
RSS, component closure and differences against the last specified width.
That width is a comparison reference, not a known exact derivative or
vertical-grid convergence. Orientation factors are on the threefold padded
grid before nonlinear product projection; they do not factor the projected
component maps pointwise. MONC process timing includes input preparation
and additional identity checks, so it is not directly comparable to the
isolated synthetic stage timings. Filesystem caches and node sharing are
uncontrolled.

## Fixed-field convergence

The [fixed-field driver](../experiments/group_filter/harmonic_fixed_field_convergence.py)
projects a single three-level field once, synthesizes it on nested grids,
and compares LES and increment transfers at common nodes and six common
pairwise origins. Its command and limitations are in the
[benchmark documentation](../docs/benchmarks.md#small-synthetic-benchmark).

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

## Input-information bandwidth sweep

```bash
PYTHONPATH=src:. python -m benchmarks.harmonic_input_bandwidth \
  --input /path/to/prepared-native-era5.nc --output-dir /path/to/new-results \
  --input-lmax 31 63 127 255 --lmax 255 --nlat 257 --nlon 512 \
  --support-km 1000 2000 --threads 1
```

Use the prepared native 0.25-degree tutorial input, not a resampled input.
The benchmark projects its three levels once and truncates those same scalar
and vector coefficients at each input degree, with a sharp cutoff rather
than a taper. It synthesizes all fields on the same grid and runs the unified
harmonic CLI with fixed calculation degree, physical scales and physics.
The output includes each input and transfer, saved high-bandwidth
coefficients, input checksum, Git state and component-wise area-weighted
RMS and maximum differences against the highest cutoff, including latitude
bands and poles. The highest-cutoff signal RMS is also reported.

To summarize the mixed transfer and the **combined map** of all other
components in an existing sweep, use a fresh report filename:

```bash
PYTHONPATH=src:. python -m benchmarks.summarize_bandwidth_components \
  --input-dir /path/to/existing-results --output /path/to/new-component-summary.json
```

The report contains area-weighted RMS differences and reference-signal RMS
for total, mixed and non-mixed maps, in that order, by formulation and
latitude band. The non-mixed map is the sum of horizontal-isotropic,
horizontal-deviatoric and vertical-normal maps. The tool checks coordinate
alignment, finite values and component closure. Difference RMS values are
not additive: mixed and non-mixed differences can reinforce or cancel.

Increasing the cutoff changes the represented field. This is an
input-information sensitivity experiment, not fixed-field grid convergence;
the largest cutoff is a numerical comparison reference, not exact truth.
The original ERA5 sampling and preparation, vertical stencil, reference
atmosphere and calculation bandwidth can all limit the conclusion. Assess
calculation-bandwidth convergence separately before interpreting the sweep.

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

## Complete pairwise and FFT maps

```bash
PYTHONPATH=src:. python -m benchmarks.pairwise_scaling \
  --input /path/to/filtered.nc --output-dir /path/to/new-pairwise-results \
  --support-km 2000 --repetitions 3
PYTHONPATH=src:. python -m benchmarks.fft_scaling \
  --input /path/to/filtered.nc --reference /path/to/new-pairwise-results/rep_1.nc \
  --output-dir /path/to/new-fft-results --support-km 2000 --threads 1 4 8 --repetitions 3
PYTHONPATH=src:. python -m benchmarks.harmonic_scaling \
  --input /path/to/filtered.nc --reference /path/to/new-pairwise-results/rep_1.nc \
  --output-dir /path/to/new-harmonic-results --support-km 2000 \
  --lmax 63 --threads 1 4 8 --repetitions 3
```

These are complete 150/200/250 hPa maps with both formulations, the total
and four decomposition entries. The pairwise driver uses the combined
fused-increment, cached-LES and bounded-ring calculator used by the monthly
pilot, now copied into this repository; it evaluates pole origins once.
The FFT driver checks all components and masses against the pairwise map.
The harmonic driver reports per-component errors against it, rather than
requiring agreement: harmonic derivatives, nonlinear projections and
continuous normalization differ from the finite-difference and native-grid
quadrature of the pairwise and FFT implementations.

Each repetition runs in a fresh process with output, log, per-run metrics
and a summary. Process wall time includes startup and I/O; setup, compute
and output timings have different boundaries between implementations and
should be compared explicitly rather than added indiscriminately.
Pairwise compute includes Numba compilation or cache loading and ring
construction, and is serial over origins. FFT compute includes kernel
construction or validated cache reads; `--kernel-cache` selects an existing
cache. The FFT workflow sets `OMP_NUM_THREADS`, but that does not establish
that its kernels use those threads. Harmonic threads control its transforms.
Peak RSS covers the whole individual Python process, not a process tree.
Node sharing, CPU placement and filesystem/Numba cache state are uncontrolled;
these commands do not measure distributed or multi-process scaling.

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

The report includes native `Pi_tot` and `Pi_Helm`, their difference, and a
separately calculated connection-adjusted `Pi_Helm` diagnostic. The latter
is not native FlowSieve output. `Pi_tot` uses direct filtering of Cartesian
velocity products, whereas `Pi_Helm` reconstructs them from filtered tensor
potentials, so their differences include the filtering construction as well
as gradient discretization.
The external executable also calculates additional diagnostics and reads and
writes files, so its process wall time and peak RSS are **not** an
equivalent-work comparison with LoSSETT's timed compute stages. Both
programs are run as single processes with the requested OpenMP/transform
thread count; this does not measure MPI scaling. The FlowSieve peak is
the largest single child-process RSS, not an aggregate process-tree peak.
