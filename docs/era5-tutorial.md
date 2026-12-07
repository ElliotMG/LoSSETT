# Unified CLI tutorial: one ERA5 snapshot

This example downloads one public [ARCO-ERA5](https://github.com/google-research/arco-era5)
snapshot and calculates local transfer at 200 hPa. It uses 00 UTC on
1 September 2020, the full global 0.25° latitude–longitude grid, and the
150, 200 and 250 hPa levels for the vertical stencil. The default CLI path
is spherical harmonics with a shallow atmosphere, matched mollifiers and
float32 output.

For an interactive version, see the [Jupyter notebook](era5-tutorial.ipynb).

The preparation helper below lives in the repository, so run these commands
from a LoSSETT checkout. Install the harmonic extra and the HTTP dependency
used by fsspec in your chosen Python environment:

```bash
pip install -e '.[harmonic]' aiohttp
python -m tools.prepare_era5_tutorial --output era5_input.nc
```

The helper reads the anonymous public Zarr store over HTTPS. This downloads
multiple pressure-level variables; the first run may take time. It refuses to
overwrite its output. To reproduce the example without downloading again,
provide a previously saved ARCO-ERA5 subset with `--raw-input FILE`; it must
contain the five named variables at the requested time and levels.

## What preparation assumes

ERA5's vertical velocity is pressure velocity \(\omega\), not the geometric
velocity \(w\) required by the CLI. The example uses
\(w=-\omega R_dT_v/(pg)\). This is an approximation: it neglects the material
tendency and horizontal advection of pressure-surface height. Small negative
specific humidities down to \(-10^{-5}\) kg/kg are clipped to zero; larger
negative values are rejected. The output records the minimum and count.
The helper replaces each polar row with its longitude-mean physical Cartesian
vector, recording the maximum adjustment.

The anelastic reference-density profile and 150 hPa reference radius use a US
Standard Atmosphere, **not** ERA5 geopotential or density. The spherical pressure
surfaces are reference-radius spheres, not actual sloping pressure surfaces.
These choices are for a reproducible example, not a fully terrain-aware
atmospheric budget. The input file records the assumptions.

## Run with CLI defaults

```bash
mkdir era5_default
lossett --input era5_input.nc --output-dir era5_default \
  --geometry spherical --fluid anelastic \
  --vertical-coordinate-type p --vertical-coordinate pressure \
  --levels 200 --vertical-velocity-type w --times 0 \
  --density-variable reference_density \
  --reference-pressure 150 --reference-radius 6384608.410513142 \
  --gravity 9.80665 --transfer-type both --support-radii 1000000
```

The supplied radius is the helper's printed 150 hPa anchor in metres. In this
example the default `scale-reference` is G: the G support radius is 1000 km
and the matched H support radius is 500 km. Support radius is not necessarily
an equivalent Fourier wavelength. The calculation uses the full global input,
including outside any selected output subdomain. It can require substantial
memory and several minutes depending on the machine.

Read the saved result:

```python
import xarray as xr

with xr.open_dataset("era5_default/transfer.nc") as ds:
    print(ds)
    print(ds.transfer.sel(formulation="les", component="total").attrs)
    print(ds.attrs["resolved_config"])
```

`transfer` has time, level, scale, formulation, component, latitude and
longitude dimensions, with units of m² s⁻³. Positive transfer is downscale.
Increment and LES are distinct local diagnostics; their components need not
agree term by term. The default stores the total only.

## Try some options

This second calculation adds the decomposition, uses float64 output and
selects a regional output window. `--subdomain` selects output origins, not
the filtering domain. The full global input is still required.

```bash
mkdir era5_options
lossett --input era5_input.nc --output-dir era5_options \
  --geometry spherical --fluid anelastic \
  --vertical-coordinate-type p --vertical-coordinate pressure \
  --levels 200 --vertical-velocity-type w --times 0 \
  --density-variable reference_density \
  --reference-pressure 150 --reference-radius 6384608.410513142 \
  --gravity 9.80665 --transfer-type both --support-radii 1000000 \
  --compute-decomposition --output-dtype float64 \
  --subdomain 30 70 230 330
```

These longitude bounds use the input's 0–360° convention: 230–330°E is
130–30°W. The CLI currently requires increasing bounds and does not wrap a
subdomain across the 0° meridian.

Other supported options include `--atmosphere deep`, `--kernel-relationship
same`, `--threads`, and TOML configuration. See the [CLI reference](cli.md)
for their meanings and backend-specific limitations. Always check grid,
spectral-bandwidth, filter-scale and vertical-stencil convergence for the
application; one successful calculation does not establish accuracy.
