# Spherical-harmonic calculations

For the developing unified interface and its supported choices, see
[the CLI guide](cli.md).

Install the optional harmonic dependency with `pip install 'lossett[harmonic]'`.
The package provides the following numerical functions:

- `lossett.calc.harmonic_increment_filter.calculate_increment`
- `lossett.calc.harmonic_les_filter.calculate_les`

Both use three vertical levels and return the transfer and four components
at the middle level. By default they use pressure coordinates, anelastic
fluid and deep geometry; they also accept height coordinates and shallow or
Boussinesq options. Latitude and longitude are in radians; velocity is
eastward, northward and physical radial velocity in m/s. Pressure-coordinate
calculations require radii, pressure, density and gravity to describe a
consistent hydrostatic reference profile.
The functions' docstrings specify units, array shapes, component order,
filter-support definitions and derivative conventions.

The harmonic calculations use a finite spectral bandwidth and do not have
the same discrete quadrature as the pairwise reference. Sampling and
resolution should be checked for the intended field and scale. The
`experiments.group_filter` import paths remain available in a source
checkout as compatibility imports.

## Three-pressure-level workflow

`lossett.calc.compute_harmonic_transfer.harmonic_transfer_dataset` computes
increment, LES, or both formulations for one snapshot and middle pressure
level at one or more angular scales. Run it from the command line, for example:

```bash
python -m lossett.calc.compute_harmonic_transfer \
  --velocity-file velocity.nc --output transfer.nc --time-index 0 \
  --level-dim pressure --levels 150 200 250 --pressure-unit hPa \
  --density 0.24 0.32 0.40 --gravity 9.81 --initial-radius 6390000 \
  --scales 0.01 0.02 --lmax 100
```

### Command-line options

The current interface has no Boussinesq or shallow-atmosphere switch: it
uses the three-level density profile and deep spherical geometry. The only
defaults are shown below; all other options are required.

| Option | Default | Description |
| --- | --- | --- |
| `--velocity-file` | Required | Input NetCDF file or `.zarr` store. It must contain `u`, `v` and `w` in m/s. |
| `--output` | Required | New `.nc` file or `.zarr` store. Existing paths are not overwritten. |
| `--time-index` | Required | Integer index of the input snapshot along `time`. |
| `--level-dim` | `pressure` | Name of the input pressure dimension and coordinate. |
| `--levels` | Required | Three distinct, strictly monotonic pressure-coordinate values, in the chosen pressure unit. The middle value is the output level; the order must match `--density`. |
| `--pressure-unit` | Required | Unit of `--levels`: `Pa` or `hPa`. If the input coordinate has units, they must agree. |
| `--density` | Required | Three positive reference densities in kg/m3, corresponding to `--levels` in the same order. |
| `--gravity` | Required | Positive reference gravitational acceleration in m/s2. |
| `--initial-radius` | Required | Positive radius in metres at the first selected pressure level; remaining radii are reconstructed hydrostatically. |
| `--scales` | Required | One or more distinct angular H mollifier parameters in radians, each strictly between zero and pi/4. These are not wavelengths or support radii. |
| `--lmax` | Required | Integer input spectral bandlimit, at least 2 and no greater than `min(nlat - 2, (nlon - 1) // 2)`. |
| `--threads` | `1` | Positive integer number of harmonic-transform threads. |
| `--formulations` | `increment les` | One or both of `increment` and `les`, without duplicates. Both are calculated by default. |
| `--help` | N/A | Print command-line help and exit. |

### Python workflow options

`harmonic_transfer_dataset(ds, *, ...)` accepts an already-open xarray dataset
as `ds` and returns an xarray dataset without writing it. Its keyword arguments
correspond to the CLI options above, with hyphens replaced by underscores.
In the Python API, `time_index`, `level_dim`, `levels`, `pressure_unit`,
`density`, `gravity`, `initial_radius`, `scales`, `lmax`, and
`velocity_source` are required; `threads=1` and
`formulations=("increment", "les")` are the only defaults.
`velocity_source` is a nonempty string recorded as input provenance; the CLI
sets it to the resolved input path. Unlike the CLI, the Python function does
not take an output path.

The three explicitly selected pressures and densities must be ordered together;
`--initial-radius` is the radius of the first pressure level in metres.
The workflow reconstructs the other radii hydrostatically and uses a
three-point pressure derivative. Input variables `u`, `v`, and `w` are
eastward, northward and physical radial velocities in m/s on a uniform
south-to-north, pole-inclusive latitude grid and periodic longitude grid.
The coordinate unit is explicit; pressure unit metadata must agree if present.
The input must already have the desired spectral prefiltering applied.

The scales are angular H mollifier parameters, **not** wavelengths or support
radii. At central radius `a`, the nominal compact H has support `2*a*scale`
and G = H * H has support `4*a*scale`; the latter must be smaller than half
the circumference. Spectral truncation can produce tails beyond these nominal
supports. The recorded `filtered_moment_lmax` describes filtered intermediate
moments, not a guarantee that the final transfer has that bandlimit: it also
contains products evaluated on the output grid.
The output records both radii, the three-level reference profile, spectral
bandlimits, units and provenance. It does not report a discrete kernel mass:
the harmonic response is normalized at degree zero. Existing output is never
overwritten. Both NetCDF (`.nc`) and Zarr (`.zarr`) are supported.

The warning for support diameters below ten grid spacings is a sampling
heuristic, not an accuracy guarantee; in particular, `lmax`, the input
resolution and the kernel scale require convergence checks. The output
stores all requested maps in memory before writing, so large multi-scale
calculations may require substantial RAM.
