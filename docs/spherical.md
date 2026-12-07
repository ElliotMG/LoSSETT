# Spherical workflows and output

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

