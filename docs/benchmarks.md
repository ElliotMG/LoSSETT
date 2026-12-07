# Benchmarks and experiments

## Anti-aliased benchmark inputs

`tools/preprocess_benchmark_fields.py` prepares global benchmark fields using
the optional `benchmark` dependency (`pip install -e '.[benchmark]'`). It
selects one time and specified pressure levels from a regular, pole-inclusive
global grid. Before sampling each target grid, it applies the same
spherical-harmonic low-pass response to the horizontal velocity's vector
harmonics and the radial velocity's scalar harmonics. This avoids mixing the
horizontal velocity into `w`. The response is one through 70% of the target
grid's safe harmonic degree, tapers smoothly to zero at 90%, and is zero
above that cutoff. Output attributes record both degrees and the input file.
The taper is a benchmark-input filter, not the matched diagnostic filter
`H` or `G`; it is not asserted to have a nonnegative spatial kernel.

The source may have multiple inconsistent representations of each pole.
This tool replaces each with the longitude-mean **Cartesian** physical
velocity before filtering, and records the maximum polar adjustment for
each level (north, then south). Its output retains both poles. It rejects
missing data, unsupported units, non-global grids, and an existing output
directory; it does not overwrite the source.

The older preprocessing workflow interpolates directly to the target grid.
Interpolation alone is not an adequate anti-aliasing filter when fine-scale
structure exceeds the target grid's sampling limit: it can appear as false
larger-scale structure. The spectral preprocessing prevents retained output
harmonics from exceeding its stated cutoff, subject to the source sampling
and transform accuracy. It cannot undo aliasing already present in the
input, and it changes the fields by design. Different target grids use
different cutoffs, so a grid-convergence experiment on one *identically
filtered* field needs a common cutoff rather than these default outputs.

For example:

```bash
python tools/preprocess_benchmark_fields.py \
  --velocity-file velocity.nc --output-dir filtered-benchmark \
  --time-index 0 --pressure 150 200 250 \
  --grid 5p0deg n160 n320 n640 2p0deg 1p0deg 0p5deg 0p25deg
```

## Small synthetic benchmark

On a shared AMD EPYC 9654 host with BLAS/OpenMP threads limited to one, one
warm-up and two timed repetitions gave 0.107--0.112 s for the 8x16 group
grid kernel (`heat_time=0.2`) and 0.266--0.283 s for the original checkout's
16x16 Cartesian calculation. These are **different grids, fields, kernels,
and diagnostics**, not an equivalent-work speedup. The spherical checkout's
legacy Cartesian entry point currently fails because its integration-kernel
return contract changed, so the baseline uses the original checkout.
For a separate three-level 16x16 original-checkout run, calculation took
0.282--0.284 s, NetCDF input reading 0.007--0.040 s, Zarr output writing
0.319--0.352 s, and output rereading 0.016--0.020 s. This synthetic wrapper
uses the original calculation and adds I/O; it does not calculate the group
moments or perform a vertical reconstruction.

For a three-level synthetic `heat_time=0.4` Zarr workflow, 9x16 timed shell
calls ranged from 1.18 to 5.99 s and vertical reconstruction from 1.72 to
2.60 s; timings were noisy on the shared machine. Compared at shared nodes
with a 17x32 run, maximum absolute coarse/fine differences divided by the
fine-grid maximum magnitude were 0.28% (horizontal), 0.17% (vertical),
1.08% (total), and 0.12% (structure). Maximum kernel-mass errors were
0.025% and 0.0065%, respectively, illustrating why mass alone is not an
accuracy guarantee. These figures are only a small synthetic baseline, not
production throughput or an error bound.

Reproduce from the spherical checkout with an existing temporary directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src python tools/benchmark_group_reference.py group
PYTHONPATH=/path/to/original/LoSSETT/src python tools/benchmark_group_reference.py legacy
PYTHONPATH=/path/to/original/LoSSETT/src python tools/benchmark_group_reference.py legacy-workflow --workspace /path/to/temporary-directory
PYTHONPATH=src python tools/benchmark_group_workflow.py --workspace /path/to/temporary-directory
```

## Real-field pilot

On LOTUS, one CPU and single-threaded BLAS were used for a 5-degree,
200 hPa field and a nominal 4000 km scale. The original Cartesian
calculation took 1.151--1.161 s after warm-up, excluding input and output.
The prior spherical minimum-transport CLI took 7.883--8.450 s including
startup and increment output, with 4.184--4.583 s logged for computation;
the logged latitude loop also includes Zarr writes. Separate geometry
generation took 10.008 s. It used unweighted angular
bins, a 4000 km distance cutoff, and included `w`; its vertical result is
a flux intermediate, not a reconstructed vertical transfer. Both transfer
outputs were non-finite at all 144 polar grid entries: two in-support
radial bins contain no samples at either pole on this grid.
The uncached group shell took 37.659--38.437 s, including field setup but
excluding input and output. A three-shell reconstruction took 0.358 s.
These are different diagnostics, output sets, boundaries and kernels,
and the timing boundaries differ; they are not equivalent-work speedups.

The group heat kernel matches the spherical mollifier's degree-one
response for the increment filter, not its complete shape. The 150, 200
and 250 hPa shells use a coarse vertical stencil and a US Standard
Atmosphere reference radius, including the geopotential-height
approximation. Sampled group kernel-mass errors reached 0.58% at the poles;
this is not an accuracy bound. The fiber-moment evaluation dominated a
sampled uncached origin profile. On a separate node, alternating uncached
and cached shell runs took 43.30--45.35 s and 8.51--9.51 s respectively,
about 4.8--5.1 times faster for this identical workload. The maximum
absolute differences were 6.8e-18 for horizontal transfer and 2.8e-12
for structure; all other moments also agreed within the recorded
floating-point tolerances. This is a coarse-grid result, not a
production-grid performance estimate.
`tools/benchmark_real_fields.py`, `tools/benchmark_real_spherical.py`,
`tools/benchmark_group_cache.py`, and `tools/benchmark_group_origins.py`
record the detailed workflows and timing boundaries.

Five uncached single-origin samples at the same scale took 0.326--0.335 s
on 1-degree, 1.289--1.320 s on 0.5-degree, and 1.517--1.547 s on n320
grids. These are not full-grid or cached timings. The separately filtered
input grids do not form an identical-field convergence test.

`tools/benchmark_spherical_comparison.py` compares the previous spherical
increment-and-integration path with the cached group shell in the same
process, on the same input level and with warm-up and timed repetitions.
It reads the previously generated spherical geometry in each increment
run, but reports its archive opening separately; it excludes shared input
reading and final output writing from the computation timings. It can
also run the original Cartesian checkout on the same allocation. The
legacy radial increment intermediate is held in memory instead of written
and reread, so this is not a full legacy CLI timing. The legacy vertical
output is a flux intermediate, while the group shell includes additional
moments but not vertical reconstruction. The heat and mollifier kernels,
domain treatment and diagnostics differ; the ratio is workload context,
not an equivalent-work speedup. The benchmark reports non-finite output,
and optional saved references verify the independently executed paths.
It defaults to a 3000-point safety limit; raising it does not make
all-pairs runs inexpensive. `--legacy-coverage both` also times the
previous spherical whole-globe increment calculation, while retaining the
same compact-support scale integration. `--mollifier-scale` selects the
matched mollifier in place of `--heat-time`; `--compact-support` enables
its support-limited group path.

On one LOTUS allocation, the 5-degree, 200 hPa case gave two post-warmup
times of 1.30--1.36 s for the original Cartesian calculation,
2.64--2.69 s for the previous spherical calculation plus scale integration,
and 8.77--9.05 s for the cached group shell. The respective ratios are
about 6.5--7.0 and 3.3--3.4, with the workload and timing caveats above.
The legacy geometry archive used float32; its increment calculations and
the group calculations used float64. The legacy and group outputs matched
their previously saved references, including the legacy polar missing values.
The legacy radius was 6371 km; the group shell used the reference
200 hPa radius of about 6383 km. The Cartesian calculation timing includes
its verbose calculation logging.
A separate cached-group profile took 9.40 s under `cProfile`, with 3.68 s
cumulative in the two transport operations per origin and 0.52 s in
fiber-moment evaluation. This profile suggests, but does not establish,
that fusing pairwise operations is a useful next optimization.

On a 2-degree grid, with the same level, scale and one-CPU setup, two
post-warmup runs took 7.32--7.34 s for Cartesian, 15.65--15.78 s for the
previous spherical path and 282.38--292.84 s for the cached group shell.
These are approximately 38.5--40.0 times the Cartesian time and
17.9--18.7 times the previous spherical time for the different workloads
described above. The previous spherical outputs were non-finite at all
360 polar entries; the group outputs were finite and their maximum
kernel-mass error was 0.094%, not an accuracy bound. The legacy geometry
archive took 19.92 s to generate separately. The prior spherical CLI
reproduced the comparison outputs to floating-point tolerance, and eight
cached group origins, including both poles, agreed with uncached calculations.
The 2-degree input has a different preprocessing cutoff from the 5-degree
input, so this is not an identical-field convergence test.

Before adding the spectral coefficient cache, a separate 2-degree, 200 hPa
equal-support comparison on one LOTUS CPU gave
the old spherical cutoff and whole-globe increment paths
12.50--12.60 s and 21.38--21.71 s respectively; the original Cartesian
path took 10.31--11.31 s, and the support-limited, cached matched-group
shell took 276.66--292.17 s. H has 2000 km support and G has 4000 km
support, so the support matches the previous mollifier, not its shape or
degree-one response. The group loop selected 32.56 million of 268.30
million origin--target pairs. These remain different diagnostics and output
sets, not equivalent-work speedups. The whole-globe spherical run still
integrates the same 4000 km mollifier; its outputs agree exactly with the
cutoff run, including 360 non-finite polar entries in each output.
The group outputs were finite; maximum kernel-mass error was 0.171%,
which is not an accuracy bound. Timings exclude output writes and legacy
geometry creation, include legacy geometry chunk reads, and include group
moment calculation. The Cartesian calculation uses a 4000 km separation
cutoff and periodic longitude with missing latitude boundaries, not
whole-globe spherical geometry.

Before adding the spectral coefficient cache, an equivalent-work check of
the compact group path used alternating full-target and support-limited
runs on the 5-degree field with the same matched mollifier. These took
250.88/94.58 s and 178.86/106.27 s respectively.
The paired speedups were 2.65 and 1.68, showing substantial timing
variability. All output fields agreed to floating-point tolerance.
This coarse grid has a 1.042% polar kernel-mass error, exceeding the
default 1% gate, so these runs used a 2% gate and are performance checks,
not evidence of an adequately resolved calculation. Four 2-degree origins,
including both poles, also agreed with uncached full-target calculations.
In a separate pre-coefficient-cache 5-degree compact profile, matched
fiber moments accounted for 43.65 of 45.64 profiled seconds, including
27.22 s in repeated Gauss--Legendre node generation and 15.56 s in
Chebyshev evaluation. These are profiled, coarse-grid timings, not a
breakdown of the 2-degree run.
On a separate 2-degree allocation, alternating runs of the compact group
path with and without spectral coefficient reuse took 255.27/306.52 s and
254.61/327.03 s respectively, with the coefficient cache cleared at the
start of each cached run. The maximum absolute output differences were zero.
Those group timings are from a different allocation than the three-path
comparison above.

After replacing matched-mollifier fiber quadrature with the Legendre/Jacobi
moment series, an equal-work 2-degree comparison on one LOTUS CPU took
33.05--33.12 s with NumPy and 7.08--7.22 s with the warmed Numba pair
backend. Both include shell setup and moment calculation, but exclude output
writes and Numba compilation; compilation plus one pair took 2.48 s
separately. The largest absolute differences from the saved direct-fiber
baseline were 2.78e-17 for horizontal transfer, 2.12e-11 for structure,
8.47e-12 for vertical flux, 1.36e-13 for mixed moment and 1.23e-14 for
kernel mass. These equal-work backend timings should not be compared as
controlled speedups with the older diagnostics measured on other nodes.

For example, using an existing geometry archive and approved kernel parameters:

```bash
PYTHONPATH=src python tools/benchmark_spherical_comparison.py \
  --velocity-file filtered_5p0deg.nc --grid 5p0deg \
  --geometry-dir spherical-geometry --output-dir comparison \
  --physical-scale-km 4000 --radius 6382758.772639869 \
  --heat-time 0.012932180921700717 \
  --cartesian-src /path/to/original/LoSSETT/src
```

For the equal-support 2-degree comparison, use a separate output directory:

```bash
PYTHONPATH=src python tools/benchmark_spherical_comparison.py \
  --velocity-file filtered_2p0deg.nc --grid 2p0deg \
  --geometry-dir spherical-geometry --output-dir compact-comparison \
  --physical-scale-km 4000 --radius 6382758.772639869 \
  --mollifier-scale 0.1566720654220191 --compact-support \
  --legacy-coverage both --max-points 16380 \
  --cartesian-src /path/to/original/LoSSETT/src
```

Use the optional `--legacy-reference` and `--group-reference` arguments
to verify against existing output stores. The optional Cartesian driver
currently requires a single-time input at 200 hPa.

`tools/benchmark_real_cartesian.py` times the original checkout separately.
It defaults to one warm-up and two measured runs; use `--warmups 0` and
`--repeats 1` for a single unwarmed calculation. The report records the
input, grid shape, host, timing boundaries and peak memory.

`tools/plot_transfer_comparison.py` plots saved horizontal outputs from
the original Cartesian, old spherical, group Numba and group FFT paths.
Supply the input NetCDF grid and any available outputs; missing paths are
marked, and sampled group rings are shown only at their actual latitudes.
For example:

```bash
python tools/plot_transfer_comparison.py --coordinates filtered_n640.nc \
  --cartesian cartesian/transfer.zarr --legacy legacy-transfer.zarr \
  --numba numba/numba_output.npy --fft fft/fft_output.npy \
  --label "n640, 200 hPa" --output n640_comparison.png
```

Omit any options whose output is not available, and run separately for
each grid. NumPy group outputs require their adjacent `results.json` and
its input-file and row metadata. Zarr outputs must have one time, level
and scale and the same coordinates as the supplied input; their input
provenance and kernel settings must be checked separately. The figure
compares the old longitudinal and group horizontal quantities, not a
reconstructed vertical or total transfer. The Cartesian and old
spherical kernel-gradient diagnostics and the group diagnostic, their
kernels, radii and boundary treatments can differ, so a visual difference
is not automatically a numerical error. The script refuses to overwrite
an existing figure.

The experimental longitude-FFT benchmark outputs described in the
accompanying notes each use a single group-filter scale. Its kernel
archive depends on that scale. The Cartesian and old spherical paths
can reuse their radial increment integrals when integrating multiple
length scales, so single-scale timings do not establish a multi-scale
speedup. The FFT field transforms are scale-independent in the prototype,
but reusing them across scales has not been benchmarked.
`experiments/group_filter/fft_increment_split.py` extends this prototype
with the increment decomposition and three-shell radial reconstruction.
It is experimental and does not calculate the matched LES transfer; its
timings are therefore not a comparison of the complete paired workload.
`experiments/group_filter/outer_increment_moments.py` contains a separate
experimental moment-only accumulator for the outer radial-stencil levels;
it has not been integrated into the production workflow.

The experimental `benchmark_harmonic_paired.py` saves transfer fields as
float32 by default, while calculations and reference comparisons remain in
float64. Use `--output-dtype float64` to retain full output precision.
Rounding each saved component independently can introduce small differences
between the stored total and the sum of its stored components.
Coordinate precision is unchanged.

For one real n2560 DYAMOND field (00 UTC on 1 September 2020, 200 hPa,
500 km G-support radius), rounding the float64 results to float32 gave a
maximum absolute difference of `2.89e-8 m2 s-3` for the increment fields
and `1.85e-9 m2 s-3` for the LES fields, across all five components.
This post-processing check measures storage rounding for one case, not
the numerical or scientific error of the calculations generally.

For a fixed-field grid-refinement experiment, run for example:

```bash
PYTHONPATH=src:. python -m experiments.group_filter.harmonic_fixed_field_convergence \
  --input /path/to/filtered.nc --output-dir /path/to/new-results \
  --lmax 63 --base-nlat 129 --base-nlon 256 --factors 1 2 4 \
  --support-km 2000 --threads 8
```

The input must contain global, regular pole-to-pole `u`, `v`, and `w`
fields at 150, 200, and 250 hPa. The experiment projects these three
levels once, saves the coefficients, and synthesizes the same field on
each nested grid. It saves float64 LES and increment components, compares
them at common nodes using area-weighted errors and separate pole maxima,
and runs the independent sampled pairwise validators at each resolution.
The output directory must not already exist. Grid invariance is not
convergence in input information or output bandwidth; the pairwise sums
also retain nonlinear moments that the harmonic outputs truncate.
Optionally, `--input-lmax` sets a lower fixed-field degree than `--lmax`,
allowing a separate study of output-bandwidth effects on the same field.
Use repeated `--origin LAT LON` options to choose sampled pairwise locations;
each is snapped to a base-grid node shared by all nested grids.
The increment validator uses physical-space quadrature for the kernel moments,
independently of the harmonic filter's spectral multipliers.
See [benchmarks/README.md](../benchmarks/README.md) for the benchmark suite,
including repeated thread scaling and an external FlowSieve comparison.

