# LoSSETT (Local Scale-to-Scale Energy Transfer Tool)

LoSSETT (the Local Scale-to-Scale Energy Transfer Tool) is a Python package for calculating local energy transfer across specified length scales. The kinetic energy transfer from scales larger than $\ell$ to scales smaller than $\ell$ is derived in [Duchon & Robert (2000)](https://iopscience.iop.org/article/10.1088/0951-7715/13/1/312) to be:

$$\mathcal{D}_{\ell} := \frac{1}{4} \int \nabla G _\ell(\mathbf{r}) \cdot \delta \mathbf{u} |\delta \mathbf{u}|^2 \mathrm{d}^d \mathbf{r}.$$

Here $\delta \mathbf{u} := \mathbf{u}(\mathbf{x}+\mathbf{r}) - \mathbf{u}(\mathbf{x})$ is a velocity increment, and $G _\ell(\mathbf{r})$ is a filter kernel with characteristic length scale $\ell$. Similar expressions may be derived for the inter-scale transfer of any quadratic scalar (e.g. buoyancy variance, moisture variance).

With thanks to Valerio Lembo (ISAC-CNR) for sharing some of the original MATLAB code developed with colleagues at CNRS ([Kuzzay et al. 2015](https://pubs.aip.org/aip/pof/article-abstract/27/7/075105/103779), [Faranda et al. 2018](https://journals.ametsoc.org/view/journals/atsc/75/7/jas-d-17-0114.1.xml)). Development work funded as part of the UPSCALE project at the University of Reading funded by the Met Office.

Note that this code is currently a work-in-progress.


> **Notice:** the previous functionality that was in `lossett_control` and `lossett_plotting` is now available in the new repo **[LoSSETT_ANCIL](https://github.com/ElliotMG/LoSSETT_ANCIL)**. This repository is now only focused on the core computation.

---


## Repository Structure

Within `src`:

* `lossett/calc` contains the core computational routines for calculating inter-scale energy transfers.
* `lossett/filtering` contains utilities for filtering and integration.

## Prerequisites
Current distribution of python (Python 3) - built with `xarray` and `numpy`. See `pyproject.toml` for full list of requirements.

## Periodic Cartesian horizontal filtering

`lossett.calc.cartesian_filter` provides normalized discrete horizontal
filters and equal-height, three-component velocity increments on a periodic
Cartesian grid. `mollifier_kernel(shape, spacing, support_radius)` constructs
the LES kernel H, with zero displacement at index `(0, 0)`.
`matched_kernel(H)` computes the discrete periodic convolution G = H * H;
the same-filter increment uses H, while the matched-filter increment uses G.
`filter_horizontal(values, kernel)` filters the first two axes of scalar,
vector or tensor arrays and preserves trailing component axes.

`velocity_increments(velocity, origin)` returns all periodic displacement
increments from one origin. `increment_moments(velocity, velocity_gradient,
origin, kernel, density_log_gradient=...)` returns structure, vertical and
mixed moments and the horizontal and vertical contributions to the
reference-mass separation transfer. The gradient has shape `(nx, ny, 3, 3)`
and index order `[velocity component, derivative direction]`; the
log-density gradient is `d(log(rho_0))/dz` at the common height. Velocities
and gradients must already be collocated, and vertical derivatives are still
required even though the filter is horizontal. The returned transfer is
the density-weighted separation-flux diagnostic, not the unweighted
kernel-gradient diagnostic.

For an optional four-part split, pass `decomposition=True` to
`increment_moments`, or call `increment_transfer_decomposition` for all
horizontal origins. The horizontal isotropic and deviatoric increment
contributions are equal for this two-dimensional horizontal projector;
the vertical normal and mixed contributions retain the target vertical and
reference-density derivatives. `les_transfer_decomposition` separately
splits the full LES stress-gradient contraction. The four increment parts
are not individually identical to the four LES parts.

`lossett.calc.transfer_orientation.les_transfer_orientation` factors the
LES horizontal-deviatoric and mixed contributions using stress and strain
magnitudes and relative-angle cosines. It accepts a unit vertical or radial
direction and the full three-dimensional velocity gradient in a common
Cartesian frame. The horizontal stress anisotropy is the positive
trace-free eigenvalue divided by horizontal stress energy. Zero
denominators produce NaN, and angles at very small magnitudes can be
ill-conditioned. The anisotropy ratio need not lie in `[0, 1]` when the
discrete stress is not positive semidefinite.

`experiments/cartesian/monc_identity_pilot.py` is a two-origin diagnostic
for MONC C-grid files. It interpolates velocity to the w grid, uses `rho`
and `rhon` from the 1D reference file, and reports both native-grid and
interpolated-grid continuity. The comparison uses spectral horizontal
derivatives and three-point vertical derivatives, so its real-field
residuals include interpolation, aliasing and discrete product-rule errors;
it is not a native MONC conservation test.

`experiments/cartesian/monc_discretization_checks.py` compares native
continuity with scalar-grid collocation, Fourier shifts, horizontal and
vertical derivative stencils, and threefold horizontal padding. It requires
SciPy in addition to the package dependencies. All comparisons retain the
same original non-Nyquist Fourier modes, and the padded kernel is a
trigonometric interpolation of the discrete H kernel, preserving its
response on those modes. Results include both full-identity residuals and
product-rule-differentiated flux residuals; the latter are algebraic checks,
not independent accuracy estimates for the reconstructed velocity.

`experiments/cartesian/monc_vertical_reconstruction.py` uses the same MONC
snapshot and threefold horizontal padding to reconstruct a quadratic velocity
profile through the central three collocated levels. It checks convergence of
centered differences of the reconstructed vertical flux against an explicit
product-rule derivative, and compares `D_G^rho` with both `Pi_H` and `Pi_G`
using `G = H * H`. Its convergence check validates calculations on the
reconstruction, not the physical accuracy of that reconstruction. The
diagnostic accepts `--velocity-file`, `--reference-file`, and a new
`--output-dir`, with optional `--time`, `--height`, and `--support-radius`.

`experiments/cartesian/monc_transport_decomposition.py` separates the
matched `D_G^rho - Pi_H` difference into the full product-rule flux
divergence and the explicit reference-anelastic continuity contribution.
The full divergence includes a horizontal commutator-flux divergence
evaluated directly as an endpoint expression; it is not an extra
non-divergence term. The script compares 3-, 5-, and 7-level local polynomial derivatives
and face-average or Fourier-shift collocation, repeats the baseline in a
frame moving with the mean horizontal velocity, and reports held-out
velocity interpolation errors at three nearby levels. The
transport/continuity partition depends on the chosen identity and frame,
and algebraic closure and held-out interpolation errors do not establish
derivative accuracy.
Both MONC diagnostics detect the velocity and reference time coordinates
separately and promote input values to double precision for calculation.

`experiments/cartesian/monc_resolution_control.py` samples a single fine
MONC snapshot at several vertical spacings while retaining the same horizontal
analysis grid and filter. It can retain the native horizontal grid or first
project to a smaller periodic Fourier grid. The finest available derivative is
a comparison reference, not a known exact derivative; float64 calculations
cannot recover precision lost when the input was stored.

`experiments/cartesian/monc_compatible_reconstruction.py` compares the
existing scalar-level collocation with an experimental C-grid-compatible
center reconstruction. The horizontal face-to-center Fourier multiplier
makes the spectral horizontal divergence reproduce the native face
differences; the vertical velocity and its derivative use the two bounding
reference-mass fluxes. The reconstructed center divergence therefore equals
the native divergence on the retained non-Nyquist modes, including any
native continuity defect. `--horizontal-size` optionally projects the
reconstruction to a smaller periodic grid after native-grid collocation.
Horizontal-velocity vertical derivatives still
require separate stencils and accuracy checks. This is a center-level
property, not a globally divergence-free interpolation or evidence that the
reconstruction is physically more accurate. Comparing its output with the
baseline also changes the represented velocity, especially at high horizontal
wavenumbers. Analytic identity closure is not an independent accuracy test.

`experiments/cartesian/monc_compatible_identity.py` evaluates the full
matched identity using an independently differenced vertical mass-weighted
flux on one local reconstruction. It plots the terms, residual and step
convergence and separates the flux contribution
`Q3 = -div_rho(s_G(u,u,u))/4` from the remaining B and commutator fluxes.
The commutator divergence is evaluated through its exact endpoint formula;
`experiments/cartesian/monc_commutator_flux_check.py` independently constructs
and differences that nonlocal flux at a selected point. These tests establish
consistency for the reconstructed field, not accuracy of the physical
velocity derivatives or convergence with the original vertical grid.

`experiments/cartesian/monc_three_budget_partition.py` independently
differences the fluxes in the same-filter three-budget transfer partition,
including corrections for the local and filtered continuity defects.
It checks the partition rather than the time-dependent energy budgets.
Its `--four-part` option also writes the matched-filter increment and LES
components for the selected snapshot and verifies their sums.
The `--orientation` option writes and plots the LES magnitude, anisotropy
and angle factors on the threefold padded grid, before projection of nonlinear
products; their pointwise products are not the previously projected maps.

## Spherical vector filtering

`lossett.filtering.spherical_vector_filter.filter_vector_field_tangent_normal`
defaults to the gradient-commuting vector filter. Pass the scalar-kernel profile
as `kernel`, sampled on a strictly increasing `mu_grid` spanning `[-1, 1]`,
and pass `mu=cos(distance / sphere_radius)` at the vector sample points.
Provide spherical area quadrature weights and the initial and final bearing
components. The scalar and vector kernels share the scalar normalization.
The profile must resolve the kernel support, especially for small filter
scales; finite quadrature and missing samples make commutation approximate.

The previous same-kernel parallel-transport average is still available with
`mode="parallel_transport"`; in that mode `kernel` contains sample values
and neither `mu` nor `mu_grid` is used.

## Reference SO(3) increment calculation

`lossett.calc.group_increments.group_increment_grid` computes the coherent
group diagnostic and single-shell moments on a full sphere. Its inputs are
NumPy arrays: unit radial directions and Cartesian velocities with shape
`(*grid, 3)`, the intrinsic horizontal covariant gradient of horizontal
velocity embedded in Cartesian coordinates with shape `(*grid, 3, 3)`, the
horizontal gradient of radial velocity with shape `(*grid, 3)`, and solid
angle quadrature weights with shape `grid`. The weights must sum to `4*pi`.
Gradients must include spherical connection terms; ordinary Cartesian
derivatives of east/north component arrays are not interchangeable with them.
Missing data and regional grids are not supported.
`latlon_shell_fields` constructs these Cartesian fields and gradients from
eastward, northward and radial velocity on a regular global longitude grid,
using second-order finite differences. It requires latitudes and longitudes
in radians. At a pole it estimates Cartesian derivatives from the first
Fourier mode on the nearest latitude ring; the pole velocities must
represent the same physical Cartesian vector at all longitudes. This
assumes a smooth field and should be checked for convergence. Supply the
grid's own solid-angle weights.

Select exactly one kernel:

* `heat_time=t` uses the matched increment filter with degree response
  `exp(-2*t*n*(n+1))`; the corresponding LES filter has response
  `exp(-t*n*(n+1))`. `t` is dimensionless.
* `mollifier_scale=ell_over_radius` uses the matched group convolution of
  two LES filters whose scalar endpoint kernel is the existing standard
  mollifier. The scale is in radians and must be less than `pi/2`; the
  increment kernel is not the original mollifier.

For the matched mollifier, `fiber_tolerance` controls a peak-scaled spectral
convergence check independent of the requested target chunk, not a local
relative error at every endpoint. The coefficient-change and tail checks
are convergence indicators, not a rigorous bound on the uncomputed tail.
If they do not pass, the moment routine raises rather than silently accepting
the result; physical-space moment quadrature is available separately.

`lossett.calc.group_filter.group_filter_shell` applies the matching LES
filter H to vectors and general rank-two tensors. To compute the coherent
LES stress, supply the target velocity and its outer product, then subtract
the outer product of the returned filtered velocity from the returned
filtered tensor. The heat time or mollifier scale must match the value
passed to the increment routine. The tensor's horizontal trace,
antisymmetric and trace-free parts and its radial components use their
respective paired fiber moments.
`lossett.calc.group_filter.les_transfer_decomposition` splits a coherent
LES stress contraction into four radial-horizontal parts. Supply the full
three-dimensional covariant filtered-velocity gradient, including radial
and curvature terms; the shell-only intrinsic gradient is not sufficient.

`lossett.calc.compute_group_les` provides an all-pairs **reference** workflow
for filtering complete global shells and computing that gradient and the
four LES parts. It also writes the magnitude, anisotropy and relative-angle
factors from `les_transfer_orientation`. Undefined factors are NaN; angles
can be ill-conditioned when the corresponding magnitudes are very small.
The output includes the filtered velocity, stress, full Cartesian gradient,
raw kernel mass, total transfer, components and orientation factors.
This dense implementation is expensive and is not an optimized production
workflow.

For the experimental harmonic LES backend,
`experiments.group_filter.harmonic_les_orientation` writes the existing
five-component transfer alongside its magnitude and orientation factors:

```bash
PYTHONPATH=src:. python -m experiments.group_filter.harmonic_les_orientation \
  --input /path/to/filtered.nc --output /path/to/new-orientation.nc \
  --lmax 287 --support-km 1000 --threads 8
```

The input has pressure levels 150, 200 and 250 hPa and the output is at
200 hPa. The factors use the same filtered stress, full spherical velocity
gradient, derivative option and output grid as the standard harmonic LES
decomposition. The diagnostic recomputes the central derivative and checks
the factorized total and each of the four components against the standard
result. Equality is subject to floating-point rounding; the paired increment
transfer is not factorized here.

Horizontal-deviatoric transfer is
`-2 * deviatoric_stress_magnitude * deviatoric_strain_magnitude * cos_twice_principal_angle`,
and mixed transfer is
`-2 * mixed_stress_magnitude * mixed_strain_magnitude * cos_mixed_angle`.
The isotropic and vertical-normal terms use the saved horizontal energy
and divergence, and vertical stress and strain, respectively. An undefined
cosine is NaN when a corresponding magnitude is zero; that contraction is
zero. The anisotropy ratio can also be undefined when horizontal energy is
zero, even if the deviatoric stress is nonzero, so the reconstruction uses
the saved stress magnitude directly.
The cosines are stored rather than angles: the unoriented horizontal axes
require `cos(2*phi)`, and the mixed vectors require `cos(theta)`. Individual
angles can be derived when defined, but near-zero magnitudes make them
ill-conditioned; averaging cosines is not the same as averaging angles.

The CLI accepts the same velocity and global-grid conventions described
below for the increment workflow. At least three ordered levels are needed:

```bash
python -m lossett.calc.compute_group_les \
  --velocity-file velocity.nc --output les.zarr --time-index 0 \
  --level-dim height --coordinate-type height --coordinate-unit m \
  --radii 6371000 6372000 6373000 --mollifier-scale 0.1
```

For pressure, use `--coordinate-type pressure --coordinate-unit Pa` or
`hPa`, with `--density` and `--gravity`; the supplied `--radii` must match
the trapezoidally integrated reference hydrostatic profile on the selected
levels. `--levels` optionally selects levels in the input coordinate units.
The same angular filter parameter is used at every level. The output treats
pressure surfaces as reference-radius shells; it does not correct for their
slopes. Horizontal and radial derivatives are finite differences, and their
accuracy, the quadrature and the physical continuity assumption require
independent checks. The output does not overwrite existing files.

For the coherent group increment diagnostic, pass `decomposition=True` to
`group_increment_shell` or `group_increment_grid`. The optional output
splits the horizontal transfer into isotropic, deviatoric and mixed parts
and provides horizontal/radial structure and vertical-flux moments.
`reconstruct_group_vertical_decomposition` uses moments at multiple levels
to reconstruct the vertical-normal and vertical-mixed contributions,
including reference-density and deep-spherical curvature terms. The four
full components are the two horizontal parts, vertical normal, and the sum
of horizontal and vertical mixed parts. The horizontal isotropic and
deviatoric contributions are equal for this rank-one increment split;
these parts are not term-by-term equivalent to the LES parts. This is a
split of the reference-mass separation diagnostic, not simply a
kernel-gradient split. An integrated magnitude/angle factorization of its
mixed term is not provided. The optional decomposition currently requires
`pair_backend="numpy"`.

Keep the same angular scale at each radius for the vertical reconstruction.
`atmosphere="deep"` is the default; `"shallow"` drops explicit curvature
terms and is an approximation, not the exact deep-spherical matched identity.
The returned `horizontal`, `structure`, `vertical_flux`, and `mixed_moment`
are per unit mass. The returned `kernel_mass` measures the discrete integral
of the endpoint kernel; the grid routine raises if it differs from one by
more than `quadrature_tolerance` (default 0.01). This is only a necessary
resolution check, not a guarantee of accuracy.

The increment routines and `group_filter_shell` accept `normalization="none"`
(the default) or `"row"`. Row normalization divides each filtered field or
increment moment by its own origin's discrete kernel mass; `kernel_mass`
always reports the original mass, and existing mass checks still apply.
The unnormalized discrete filter approximates the commuting continuous
operator but can have constant-field and global-mean errors. Row normalization
preserves scalar constants, but generally preserves neither global means nor
commutation with derivatives. It also changes the discrete H and G operators:
their independent row normalizations do not guarantee `G = H*H`, so the
unmodified matched-filter identities need not hold. No globally conservative
normalization is currently provided; compare the options and check convergence
for the intended fields and scales.

Pass the moments from multiple levels, origin velocity,
and radial direction to `reconstruct_group_vertical` for one radial ray.
It accepts `fluid="boussinesq"` or `"anelastic"` and
`coordinate_type="height"` or `"pressure"`. Pressure is in Pa and requires
positive reference density and gravity; anelastic calculations also require
reference density. Supplied radius, pressure, and density must represent the
same reference hydrostatic profile. `hydrostatic_radius` can reconstruct
the radius profile from pressure, reference density, gravity, and an
initial radius. Pressure surfaces differing from
fixed-radius shells require an additional approximation.

### Single-shell Zarr workflow

The separate `lossett.calc.compute_group_increments` CLI preserves the
existing spherical CLI and its diagnostic. It reads a full global, regular
latitude/longitude grid from NetCDF or Zarr, including the native poles.
Input `u`, `v`, and `w` are respectively eastward, northward, and **outward
geometric radial** velocities in m/s; pressure velocity (Pa/s) is not `w`.
Nonempty velocity-unit metadata must be recognized as m/s. If units are absent,
the user must ensure the inputs meet this contract. The input must contain
`time`, a one-dimensional level coordinate, `latitude`, and `longitude`;
latitude and longitude are in degrees and longitude is global, increasing,
uniform, and has no repeated endpoint. Missing data, inconsistent physical
velocity at a pole, and regional grids are rejected. Cell-boundary weights
integrate the full solid angle; they and the finite differences require
independent convergence checks.

For example, with three pressure levels and their reference densities:

```bash
for i in 0 1 2; do
  python -m lossett.calc.compute_group_increments shell \
    --velocity-file velocity.nc --output "shell-${i}.zarr" \
    --time-index 0 --level-index "$i" \
    --coordinate-type pressure --coordinate-unit hPa \
    --initial-radius 6371000 --density 1.2 1.0 0.8 --gravity 9.81 \
    --heat-time 0.4 --atmosphere deep
done
python -m lossett.calc.compute_group_increments vertical \
  --shells shell-0.zarr shell-1.zarr shell-2.zarr \
  --output transfer.zarr --fluid anelastic --density 1.2 1.0 0.8 --gravity 9.81
```

In the shell command `--density` must list one density per input pressure
level in input order; `--initial-radius` is the radius of the first input
level. The hydrostatic integration uses the trapezoidal rule. The vertical
command takes at least three shells in strictly monotonic coordinate order,
and its density values correspond to those shells in that order. The
recorded full profile allows non-adjacent shells to be checked without
reintegrating over a sparse subset. Alternatively, supply `--radius` for
each shell; pressure reconstruction then warns that consistency with the
reference hydrostatic profile is the user's responsibility.

For height input use `--level-dim height --coordinate-type height
--coordinate-unit m --radius ...`. Height and radius differences must agree.
Choose `--fluid boussinesq` or `anelastic` during reconstruction, and
`--atmosphere shallow` on each shell for the shallow approximation. Pressure
coordinates still require density and gravity for Boussinesq hydrostatic
conversion. Use `--mollifier-scale` instead of `--heat-time` to select the
matched mollifier. Keep the same angular kernel parameter and atmosphere
on all shells. The CLI will not overwrite an existing output.
Use `--normalization row` to opt in to row normalization; otherwise it is
`none`. The choice is recorded in output metadata, and vertical reconstruction
rejects shells with different choices. Older shell outputs without that metadata
are treated as `none`.
For the matched mollifier, the shell workflow requires the G support diameter
`2*min(4*mollifier_scale, pi)` to be at least four times the larger of the
latitude spacing and equatorial longitude spacing, and warns below ten.
These are sampling heuristics, not accuracy guarantees; the narrower H filter
and derivatives need separate convergence checks. To override the floor, pass
`--allow-underresolved-support` (or `allow_underresolved_support=True` to
`shell_dataset`); the warning and kernel-mass tolerance still apply. The
override is recorded in shell metadata. This policy applies to the regular
latitude/longitude workflow, not the lower-level arbitrary-grid APIs.
For a regular global longitude grid, `--cache-longitude-moments` reuses
the converged fiber moments across longitude rotations within each origin
latitude. The grid is checked before caching; no interpolation of the
kernel is used. The default remains the uncached reference path.
Install `lossett[acceleration]` and pass `--pair-backend numba` (or
`pair_backend="numba"` to `group_increment_grid`) for compiled pairwise
accumulation. NumPy remains the default. The first call may include Numba
compilation; subsequent calls can reuse the compiled code.

For the matched mollifier only, `--compact-support` limits targets to the
exact support of the increment kernel. If `--mollifier-scale` is `s`
radians, the scalar endpoint kernel of the LES filter H is supported
within `2*s` and G = H*H within `min(4*s, pi)`. The calculation validates
the entire input and retains the original solid-angle weights; it does not
renormalize the selected targets. It requires a regular global longitude
grid and can be combined with `--cache-longitude-moments`. The mollifier
moments use converged Legendre and Jacobi spectral recurrences, set to zero
outside their exact support; they may still require significant computation at fine
resolution. Spectral coefficients are reused across calls at the same
angular scale and degree through a bounded in-process cache; convergence
is still checked for each set of moments. Heat kernels have global support
and cannot use this option.

Each shell store contains `horizontal`, `structure`, `vertical_flux`,
`mixed_moment`, `kernel_mass`, Cartesian `direction` and `velocity`, plus
coordinate, radius, kernel and provenance metadata. The second stage writes
`horizontal`, `vertical`, and `total` transfer on the supplied levels.
Values are per unit mass and positive transfer is downscale. The horizontal
calculation is independent of the reference-density profile, whereas the
anelastic vertical reconstruction includes its derivative. Pressure
surfaces that differ from fixed-radius shells remain an approximation.

### Paired compact-transfer output

`lossett.calc.transfer_output.paired_transfer_dataset` packages already
computed, paired compact-mollifier increment and LES maps in an xarray
dataset. It accepts a single time, pressure level and angular mollifier
parameter, with `values` ordered as `(formulation, latitude, longitude,
component)` and `kernel_mass` as `(formulation, latitude, longitude)`.
The formulation order is increment then LES; components must start with
`total`. The input arrays and their setup metadata are supplied by the
calculation; this function does not calculate the transfers or infer the
setup. The setup must include nonempty `diagnostic`, `normalization`,
`velocity_source`, and `calculation_provenance` attributes; record other
relevant settings explicitly rather than inventing missing provenance.

`transfer` and `kernel_mass` have named time, pressure, mollifier-scale,
formulation, latitude and longitude coordinates; `transfer` also has a
component coordinate. Component names describe the respective formulation
and do not imply termwise equivalence between the two decompositions.
The auxiliary coordinates contain the reference shell radius `R`, the
angular group-mollifier parameter `s`, `mollifier_length_m = R*s`,
`g_support_radius_m = 4*R*s`, and `h_support_radius_m = 2*R*s`.
The supported range is `0 < s < pi/4`, so the G support has not saturated
at the antipode. `R*s` is a dimensionalized kernel parameter, not a Fourier
wavelength or an equivalent Gaussian width. Each physical scale has an
explicit definition and units.

`write_transfer_dataset(dataset, path)` writes a new `.nc` file or chunked
Zarr v2 store and refuses to replace an existing target. NetCDF transfer and
kernel-mass arrays use lossless compression. These paired-map outputs are
separate from, and do not change the existing schema of, the shell and
vertical Zarr workflows above.

`python -m tools.convert_dyamond_benchmark MAP.npz METRICS.json --output
MAP.nc MAP.zarr` converts the completed, total-only DYAMOND 1 September
200 hPa, 1000 km-support full-map benchmarks. It checks the original map,
metrics and input-grid coordinates, records the three-level reference
pressure, density and radius profiles, carries available input provenance,
and reopens each output to verify the complete dataset. Its setup is
reconstructed from the benchmark workflow: the exact calculation revision
was not saved by the original files and is explicitly identified as
unrecorded. It does not convert other snapshots, support scales or the
monthly decomposed maps.
The coherent LES tensor filter is still a reference API, not part of this CLI.
Pass `--decomposition` to every shell command to save the additional
moments and reconstruct `horizontal_isotropic`, `horizontal_deviatoric`,
`vertical_normal`, and `mixed` in the vertical output; `horizontal_mixed`
and `vertical_mixed` are also retained separately. Mixing incomplete or
inconsistent decomposition shells is rejected. This option currently uses
the NumPy backend, not `--pair-backend numba`.

The implementation is a correctness-oriented reference, not optimized for
large grids. Even with compact support the pairwise cost can be substantial;
never infer accuracy from the kernel-mass check alone.

### Twelve-hour appendable transfer pilot

`lossett.calc.transfer_block` provides a pilot NetCDF-4 writer for paired
compact-filter transfer maps. `create_paired_block(path, template,
block_start=...)` creates a new file from a single-map dataset produced by
`paired_transfer_dataset`. `append_paired_block(path, dataset,
g_support_radius_m=...)` adds one time, pressure and physical G-support
combination. The three dimensions are unlimited: new coordinate values are
appended in arrival order, rather than inserted into sorted order. Use
`dataset.sortby("pressure")`, for example, when a sorted view is needed.
Coordinates are matched exactly, so callers must use consistent pressure
and support values.

The pilot uses UTC intervals `(block_start, block_start + 12 hours]`,
with starts aligned to 00 or 12 UTC. This matches the inspected DYAMOND
archives: the 00 UTC archive supplies 03, 06, 09 and 12 UTC snapshots.
Check the source convention before using this rule for a different dataset.
The physical G-support radius indexes the scale dimension; the angular
mollifier parameter is stored as an auxiliary `(pressure, g_support_radius)`
coordinate because a given physical support can have different angular
parameters at different reference-shell radii. H support and the
dimensionalized mollifier parameter are recorded separately and are not
equivalent Fourier wavelengths.

`record_complete` is 1 only after the payload and per-record JSON metadata
have been written and synced. Missing entries are incomplete, including
combinations not calculated. Consumers must select or mask with
`record_complete == 1`; partially written payloads can otherwise be visible.
An incomplete payload can be retried if the file and coordinates remain
intact, but a completed record cannot be overwritten. Per-record metadata includes the full input attributes and
ancillary data such as reference profiles. Global calculation configuration,
grid, component names, shell radii and kernel parameters must be consistent;
different source paths are retained for individual records.

Writes are serialized by a persistent `.lock` sidecar and nonblocking POSIX
advisory locking. Every writer must cooperate with that lock, and the
filesystem must support it. Do not remove the sidecar while the file is in
use or read the file concurrently with a writer. This is a pilot: the
completion marker enables retries after a handled write failure but does not
make HDF5 transactional or guarantee recovery from a process crash,
filesystem failure or corruption.

### Anti-aliased benchmark inputs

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

### Small synthetic benchmark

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

### Real-field pilot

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
See [benchmarks/README.md](benchmarks/README.md) for the benchmark suite,
including repeated thread scaling and an external FlowSieve comparison.

## Installation

As a user: activate a suitable environment then pip install:

```bash
pip install  git+https://github.com/ElliotMG/LoSSETT.git
```

As a developer: fork then clone the repository (please create a branch before making any changes!), activate a suitable Python environment, navigate to your LoSSETT directory and

```bash
pip install -e .
```

This will install as the user installation but using the editable cloned code. Please commit code improvements and discuss merging with the master branch with Elliot McKinnon-Gray, Dan Shipley, and other users.

Alternatively:
1. Install poetry [https://github.com/python-poetry/poetry], `pip install poetry`.
2. Clone the repository & install using `poetry`:
   ```bash
   git clone git@github.com:ElliotMG/LoSSETT.git
   cd LoSSETT
   poetry install
   ```
