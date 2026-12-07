# Unified command-line interface

The unified interface is under development. The currently implemented path is
the global spherical-harmonic backend with geometric vertical velocity,
endpoint increments, a standard mollifier H and matched G = H * H. The
interface accepts planned choices for other backends, kernels, boundaries,
surface-intersection handling, horizontal-only diagnostics, pressure velocity,
potential-temperature levels and midpoint increments, but rejects them with
an explicit error. Do not interpret a listed choice as an implemented feature.
The existing commands remain available.

Install the harmonic dependency with `pip install 'lossett[harmonic]'`. The
installed `lossett` command is equivalent to `python -m lossett.cli`. For
example, with a height-coordinate Boussinesq input:

```bash
python -m lossett.cli \
  --input velocity.nc --output-dir results \
  --geometry spherical --fluid boussinesq \
  --vertical-coordinate-type z --vertical-coordinate height \
  --levels 1000 2000 --vertical-velocity-type w \
  --times 0 --transfer-type both --support-radii 100000 200000
```

The output directory must already exist. The command creates `transfer.nc`
or `transfer.zarr` there and never overwrites an existing output. Inputs must
already be collocated, in m/s, and on a uniform, pole-inclusive, south-to-north
latitude grid with periodic longitude and no duplicate endpoint. Filtering
uses the whole input domain, even if a subdomain of output origins is selected.
Pressure-coordinate input requires reference density and an explicitly anchored
hydrostatic pressure-radius profile. The spectral sampling and bandwidth must
be checked for convergence; choosing the maximum grid bandlimit is not an
accuracy guarantee. All requested maps are currently held in memory.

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
| `--geometry` | Required | `spherical` or `cartesian`; only spherical is implemented. |
| `--fluid` | Required | `boussinesq` or `anelastic`. Anelastic requires a reference density profile. |
| `--atmosphere` | `shallow` | `shallow` or `deep`; shallow uses the base radius for the horizontal metric and omits the deep-atmosphere curvature terms. |
| `--base-radius` | 6371000 | Base spherical radius in metres. Height is measured from this sphere. |
| `--vertical-coordinate-type` | Required | `z`, `p`, or planned `theta`. |
| `--vertical-coordinate` | Required | Input vertical coordinate and dimension name. |
| `--vertical-unit` | Input metadata | `m`, `Pa` or `hPa`, as appropriate; required when input units are missing and must agree when present. |
| `--levels` | Required | One or more exact input coordinate values at which output is requested, in input units. |
| `--stencil` | Automatic | Three exact input level values in input order, with the output level in the middle; currently supported for a single output level. By default the immediate neighbours are used, so endpoints are rejected. |
| `--gravity` | 9.81 | Positive gravitational acceleration in m s-2. |
| `--vertical-velocity-type` | Required | `w` or planned `omega`; only geometric velocity `w` is implemented. |
| `--x-coordinate` | `latitude` | First horizontal coordinate name for spherical geometry. |
| `--y-coordinate` | `longitude` | Second horizontal coordinate name for spherical geometry. |
| `--u-variable` | `u` | Eastward velocity variable name. |
| `--v-variable` | `v` | Northward velocity variable name. |
| `--vertical-velocity-variable` | `w` | Geometric vertical velocity variable name. |
| `--time-coordinate` | `time` | Time coordinate and dimension name; it must decode as datetime64. |
| `--times` | Required | One or more unique time indices or exact datetimes, according to `--time-coord-sel-format`. |
| `--time-coord-sel-format` | `index` | `index` or `datetime`. Datetimes must match exactly; timezone-aware inputs are interpreted in UTC. |
| `--subdomain` | Whole input domain | Four bounds `latitude_min latitude_max longitude_min longitude_max` in input degrees; selects output origins only. |
| `--boundary` | `global-sphere` | `global-sphere`, `periodic`, or planned `limited-area`; only `global-sphere` is implemented. |
| `--surface-intersection` | `not-implemented` | No surface-intersection check is performed; `error`, `mask` and `truncate` are reserved but not implemented. |
| `--horizontal-only` | Off | Planned `horizontal-derivatives` and `horizontal-velocity` diagnostics; neither is implemented. |
| `--backend` | `auto` | `auto`, `harmonic`, `fft` or `pairwise`; spherical `auto` currently selects `harmonic`. The other backends are not yet connected. |
| `--transfer-type` | Required | `increment`, `les`, or `both`. |
| `--compute-decomposition`, `--no-compute-decomposition` | Off | Include or omit the four components along with the total. |
| `--output-dtype` | `float32` | Transfer storage type, `float32` or `float64`; computation remains float64. |
| `--kernel` | `mollifier` | `mollifier`, or planned `heat` or `gaussian`. |
| `--kernel-relationship` | `matched` | `matched` or planned `same`. Matched means G = H * H. |
| `--increment-position` | `endpoint` | `endpoint` or planned `midpoint`. |
| `--support-radii` | Required unless representative lengths supplied | One or more distinct nominal support radii in metres. |
| `--representative-lengths` | Required unless support radii supplied | One or more representative physical lengths in metres, mutually exclusive with support radii. |
| `--scale-reference` | `h` for LES only; `g` otherwise | Which kernel the input scales describe, `g` or `h`. |
| `--representative-factor` | `1` | Representative length divided by the nominal support radius of the selected reference kernel. This is a declared convention, not a measured peak. |
| `--reference-density` | None | One constant density or one per input vertical level, in kg m-3. |
| `--density-variable` | None | Name of a one-dimensional reference-density variable in kg m-3, mutually exclusive with `--reference-density`. |
| `--reference-pressure` | None | Input pressure-coordinate value at which `--reference-radius` is specified; required for pressure input. |
| `--reference-radius` | None | Radius in metres at `--reference-pressure`; required for pressure input. |
| `--lmax` | Grid maximum | Input harmonic bandlimit; choose and validate explicitly when appropriate. |
| `--threads` | `1` | Positive number of harmonic-transform threads. |
| `--prefilter-history` | Input `prefilter_history` attribute or `unknown` | Description of upstream prefiltering. |
| `--collocation-history` | Input `collocation_history` attribute or `unknown` | Description of upstream collocation. |
| `--help` | N/A | Show CLI help. |

For matched mollifiers, the nominal G support radius is twice the nominal H
support radius, before spectral truncation. Spectral truncation can introduce
tails outside either nominal radius. A support radius and a representative
length are different quantities; the default factor of one is an explicit
convention, not an assertion that the G radial-integrand peak is at half its
support. Output includes both supports, the representative length, the factor
and the selected reference kernel.

The output preserves the input `history` attribute and separately records the
prefilter and collocation descriptions. Missing descriptions are marked
`unknown`; the code does not infer a preprocessing history from the fields.
Software revision is obtained from the source worktree when available, with
its dirty/clean state. Installed packages without that information record
`unknown` rather than claiming a revision.
The installed distribution version is recorded only when it can be associated
with the loaded CLI file; otherwise the version is also `unknown`.
