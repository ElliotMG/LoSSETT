# Unified command-line interface

The unified interface is under development. The implemented paths are
the global spherical-harmonic, spherical longitude-FFT, spherical pairwise and
periodic Cartesian FFT backends, with geometric vertical velocity,
endpoint increments, a standard mollifier H and matched G = H * H by default.
The kernel must be selected explicitly. The spherical harmonic and Cartesian
FFT backends also support full-domain Gaussian and heat kernels. All four backends support the
same kernel for G and H. The interface accepts planned choices for other backends, boundaries,
surface-intersection handling, horizontal-derivative-only diagnostics, pressure velocity,
potential-temperature levels and midpoint increments, but rejects them with
an explicit error. Do not interpret a listed choice as an implemented feature.
The existing commands remain available.
For a complete real-data example, see the [ERA5 tutorial](era5-tutorial.md).

Install the harmonic dependency with `pip install 'lossett[harmonic]'`, or
the pairwise dependency with `pip install 'lossett[acceleration]'`. The
installed `lossett` command is equivalent to `python -m lossett.cli`. For
example, with a height-coordinate Boussinesq input:

```bash
python -m lossett.cli \
  --input velocity.nc --output-dir results \
  --geometry spherical --fluid boussinesq \
  --vertical-coordinate-type z --vertical-coordinate height \
  --levels 1000 2000 --vertical-velocity-type w \
  --times 0 --transfer-type both --kernel mollifier --support-radii 100000 200000
```

The output directory must already exist. The command creates `transfer.nc`
or `transfer.zarr` there and never overwrites an existing output. Inputs must
already be collocated and in m/s. Spherical harmonics require a uniform, pole-inclusive, south-to-north
latitude grid with periodic longitude and no duplicate endpoint. Spherical pairwise
also requires this pole-inclusive south-to-north grid. Spherical FFT accepts uniformly spaced
global latitudes in either direction, including grids with no pole row; longitude must be uniformly
spaced, increasing and periodic without a duplicate endpoint. Cartesian input requires uniformly
spaced, increasing periodic x and y coordinates in metres, without duplicate endpoints. Filtering
uses the whole input domain, even if a subdomain of output origins is selected.
Pressure-coordinate input requires reference density; spherical input also
requires an explicitly anchored hydrostatic pressure-radius profile.
The spectral sampling and bandwidth must
be checked for convergence; choosing the maximum grid bandlimit is not an
accuracy guarantee. All requested maps are currently held in memory.

**Vertical-resolution warning:** All implemented backends use three-point
vertical derivatives, which can be sensitive to the input's vertical
resolution. The CLI warns when running a calculation, including horizontal-velocity
mode. Compare independently resolved levels or derivative schemes when
possible; interpolation cannot recover unresolved vertical structure.
The current filters are horizontal; the vertical derivative terms do not
constitute a finite-width vertical filter.
See the [vertical sensitivity discussion](era5-advanced-tutorial.md#check-resolution-sensitivity).

With `--horizontal-only horizontal-velocity`, all implemented backends set
vertical velocity to zero **before** filtering and calculating transfer, and
do not read an input vertical-velocity variable. This computes the transfer
of the horizontal velocity field; it is not the full three-dimensional
transfer with vertical derivatives selectively omitted. Time and three
vertical levels are still required, as is `--vertical-velocity-type w`.
The output records this treatment and the variables actually read.

For spherical calculations, `--backend fft` uses longitude-FFT convolutions
with the coherent mollifier G for increments and H for LES, and finite-difference
horizontal derivatives. It accepts both supported vertical-coordinate types,
fluids and atmosphere modes. Its quadrature is **not row-normalized**: at each
output origin, `kernel_mass` is the discrete weighted integral of the normalized
continuous kernel, which should approach one as the grid is refined. Calculations
fail if its maximum departure from one exceeds `--quadrature-tolerance` (default
0.01). The mass is reported for G for increments and H for LES; when both are
requested it has a formulation dimension. A small mass error alone does not
establish convergence; check both the filtering and derivatives. Changing the
tolerance does not normalize or improve the quadrature. `--lmax` and `--threads`
other than 1 are unsupported for this backend.

For spherical calculations, `--backend pairwise` uses the optimized compact
support pairwise workflow with fused increment decomposition, exact moment
deduplication, bounded ring and filtered-row caches, and vector-only filtering
on the outer LES stencil levels. It supports the same transfer, kernel
relationship, fluid, atmosphere and vertical-coordinate choices as spherical
FFT. It uses finite-difference horizontal derivatives and the same
unnormalized kernel mass and tolerance checks described above. A subdomain
currently selects output only; the full global map is still computed.
The backend is serial and does not accept `--lmax` or `--threads` other than 1.

The Cartesian FFT path accepts height- or pressure-coordinate Boussinesq and
anelastic inputs. Pressure surfaces are treated as flat reference-height
surfaces; vertical derivatives use the hydrostatic reference relation
`dp/dz = -rho_0*g`, without a pressure-radius anchor. It uses a discretely normalized sampled mollifier H and its periodic
discrete convolution G = H * H by default. With `--kernel-relationship same`,
the same sampled kernel is used for G and H; their nominal support radii are
equal. Matched and same-kernel transfers are different diagnostics and their
increment and LES values should not be assumed equal. For mollifiers, G's nominal support must be smaller than half
each periodic domain length. Gaussian and heat instead use a periodized,
sampled Gaussian with full-domain support; in Cartesian geometry their 1/e
radius and diffusion length describe the same profile. Matched G is the exact
discrete convolution of this sampled H, not generally the continuously sampled
heat kernel at doubled time. Derivatives are horizontal FFT derivatives with
zero Nyquist derivative and three-point vertical derivatives of velocity and
log density; nonlinear products are not dealiased. Validate grid, kernel and
vertical convergence for the application. Cartesian outputs use `x` and `y`
dimensions and record the original coordinate names in metadata. `--lmax` and
`--threads` other than 1 are not supported on this path.

For spherical harmonics and Cartesian FFT, `--kernel gaussian` and
`--kernel heat` use the full sphere or periodic domain, respectively. Supply
`--representative-lengths`, not `--support-radii`: after
dividing by `--representative-factor`, the result is H's Gaussian 1/e radius
or heat diffusion length, respectively. These kernels require H as the scale
reference; `--scale-reference g` is rejected. Matched G is the convolution
H * H, not an independently truncated kernel. The output records H's effective
radius and the full-domain support radius for both kernels. Spherical FFT and
pairwise support for Gaussian and heat is not yet available through the CLI.

## TOML configuration

The same options can be provided in a TOML file, using the command-line names
with underscores instead of hyphens. Multi-value options are arrays, boolean
options are TOML booleans, and datetimes must be quoted strings. Keys are at
the top level; unknown keys, invalid types, and unsupported choices are errors.
`config_version` is optional and currently must be `1`.

```toml
config_version = 1
input = "velocity.nc"
output_dir = "results"
geometry = "spherical"
fluid = "boussinesq"
vertical_coordinate_type = "z"
vertical_coordinate = "height"
levels = [1000, 2000]
vertical_velocity_type = "w"
times = [0]
transfer_type = "both"
kernel = "mollifier"
support_radii = [100000, 200000]
compute_decomposition = true
```

```bash
lossett --config run.toml --threads 4
lossett --config run.toml --validate-config
```

Precedence is **explicit CLI options > TOML values > defaults**. In particular,
parser defaults do not override the file. `--no-compute-decomposition` overrides
`compute_decomposition = true`; `--compute-decomposition` overrides `false`.
Explicitly choosing support radii or representative lengths, or a reference
density or density variable, replaces the alternative specified in the file.
Paths in the file are relative to the current working directory, not the
configuration file. Keys, value types and enumerated choices are checked even
when overridden; other checks apply to the effective options.

`--validate-config` checks option types, choices, required options and supported
combinations without opening the input or producing output. It does not check
the input grid, reference profile, exact selections or output path; a successful
static check is not a guarantee that a calculation will succeed.
The output `resolved_config` attribute is JSON recording the effective options,
including input-derived defaults, selected time indices and stencils. It also
records the configuration file path when one was used. Do not put secrets in
configuration values that will be written into output metadata.
Resolved stencil coordinates use `resolved_stencil_coordinate_unit` (`m` or
`Pa`), which can differ from the input `vertical_unit` (for example, `hPa`).

## Options

Required options have no default. Listed defaults apply to the unified CLI,
not the older harmonic-specific CLI.

| Option | Default | Description |
| --- | --- | --- |
| `--config` | None | TOML configuration file. Explicit CLI options override its values. |
| `--validate-config` | Off | Check static options without opening input or calculating transfer. |
| `--input` | Required | Input NetCDF file or `.zarr` store. |
| `--output-dir` | Required | Existing output directory. |
| `--output-format` | `netcdf` | `netcdf` or `zarr`. |
| `--geometry` | Required | `spherical` or `cartesian`. |
| `--fluid` | Required | `boussinesq` or `anelastic`. Anelastic requires a reference density profile. |
| `--atmosphere` | `shallow` | `shallow` or `deep`; spherical shallow uses the base radius for the horizontal metric and omits the deep-atmosphere curvature terms. Cartesian supports only shallow. |
| `--base-radius` | 6371000 | Base spherical radius in metres. Height is measured from this sphere. |
| `--vertical-coordinate-type` | Required | `z`, `p`, or planned `theta`. |
| `--vertical-coordinate` | Required | Input vertical coordinate and dimension name. |
| `--vertical-unit` | Input metadata | `m`, `Pa` or `hPa`, as appropriate; required when input units are missing and must agree when present. |
| `--levels` | Required | One or more exact input coordinate values at which output is requested, in input units. |
| `--stencil` | Automatic | Three exact input level values in input order, with the output level in the middle; currently supported for a single output level. By default the immediate neighbours are used, so endpoints are rejected. |
| `--gravity` | 9.81 | Positive gravitational acceleration in m s-2. |
| `--vertical-velocity-type` | Required | `w` or planned `omega`; only geometric velocity `w` is implemented, including in horizontal-velocity-only mode. |
| `--x-coordinate` | `latitude` (spherical), `x` (Cartesian) | First horizontal coordinate name. |
| `--y-coordinate` | `longitude` (spherical), `y` (Cartesian) | Second horizontal coordinate name. |
| `--u-variable` | `u` | Eastward or x velocity variable name. |
| `--v-variable` | `v` | Northward or y velocity variable name. |
| `--vertical-velocity-variable` | `w` | Geometric vertical velocity variable name; not read in horizontal-velocity-only mode. |
| `--time-coordinate` | `time` | Time coordinate and dimension name; it must decode as datetime64. |
| `--times` | Required | One or more unique time indices or exact datetimes, according to `--time-coord-sel-format`. |
| `--time-coord-sel-format` | `index` | `index` or `datetime`. Datetimes must match exactly; timezone-aware inputs are interpreted in UTC. |
| `--subdomain` | Whole input domain | Four bounds `x_min x_max y_min y_max` in input coordinate units; selects output origins only. |
| `--boundary` | `global-sphere` (spherical), `periodic` (Cartesian) | The planned `limited-area` option is not implemented. |
| `--surface-intersection` | `not-implemented` | No surface-intersection check is performed; `error`, `mask` and `truncate` are reserved but not implemented. |
| `--horizontal-only` | Off | `horizontal-velocity` sets vertical velocity to zero before calculation; `horizontal-derivatives` is planned and not implemented. |
| `--backend` | `auto` | Spherical supports `harmonic`, `fft` and `pairwise`; `auto` selects `harmonic`. Cartesian supports `fft`. |
| `--transfer-type` | Required | `increment`, `les`, or `both`. |
| `--compute-decomposition`, `--no-compute-decomposition` | Off | Include or omit the four components along with the total. |
| `--output-dtype` | `float32` | Transfer storage type, `float32` or `float64`; computation remains float64. |
| `--kernel` | Required | `mollifier` on all backends; `heat` and `gaussian` on spherical harmonics and Cartesian FFT. |
| `--kernel-relationship` | `matched` | `matched` means G = H * H; `same` means G = H. |
| `--increment-position` | `endpoint` | `endpoint` or planned `midpoint`. |
| `--support-radii` | Required unless representative lengths supplied | One or more distinct nominal mollifier support radii in metres. |
| `--representative-lengths` | Required unless support radii supplied | One or more representative physical lengths in metres, mutually exclusive with support radii. |
| `--scale-reference` | `h` for LES only or noncompact kernels; `g` otherwise | Which kernel the input scales describe, `g` or `h`. Gaussian and heat require `h`. |
| `--representative-factor` | `1` | Representative length divided by the selected mollifier support radius, or by the Gaussian/heat H effective radius. |
| `--reference-density` | None | One constant density or one per input vertical level, in kg m-3. |
| `--density-variable` | None | Name of a one-dimensional reference-density variable in kg m-3, mutually exclusive with `--reference-density`. |
| `--reference-pressure` | None | Input pressure-coordinate value at which `--reference-radius` is specified; required for spherical pressure input. |
| `--reference-radius` | None | Radius in metres at `--reference-pressure`; required for spherical pressure input. |
| `--lmax` | Grid maximum | Spherical harmonic bandlimit; choose and validate explicitly when appropriate. Not supported for FFT or pairwise backends. |
| `--threads` | `1` | Positive number of harmonic-transform threads; FFT and pairwise backends currently require 1. |
| `--quadrature-tolerance` | `0.01` for spherical FFT and pairwise | Maximum allowed absolute departure of each unnormalized G or H kernel mass from one. Not supported for other backends. |
| `--prefilter-history` | Input `prefilter_history` attribute or `unknown` | Description of upstream prefiltering. |
| `--collocation-history` | Input `collocation_history` attribute or `unknown` | Description of upstream collocation. |
| `--help` | N/A | Show CLI help. |

For matched mollifiers, the nominal G support radius is twice the nominal H
support radius, before spherical spectral truncation. Spherical spectral truncation can introduce
tails outside either nominal radius. For same-kernel filtering the nominal
support radii are equal. Cartesian supports describe the sampled,
periodic discrete kernels. A support radius and a representative
length are different quantities; the default factor of one is an explicit
convention, not an assertion that the G radial-integrand peak is at half its
support. Output includes both supports, the representative length, the factor
and the selected reference kernel. For Gaussian and heat, `h_effective_radius`
is the Gaussian 1/e radius or heat diffusion length. Both support variables
describe the full domain: the antipodal distance, π times the metric radius at
each level on the sphere, or half the domain diagonal on the Cartesian torus.

The output preserves the input `history` attribute and separately records the
prefilter and collocation descriptions. Missing descriptions are marked
`unknown`; the code does not infer a preprocessing history from the fields.
Software revision is obtained from the source worktree when available, with
its dirty/clean state. Installed packages without that information record
`unknown` rather than claiming a revision.
The installed distribution version is recorded only when it can be associated
with the loaded CLI file; otherwise the version is also `unknown`.
