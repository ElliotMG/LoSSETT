# Unified CLI tutorial: one ERA5 snapshot

This example downloads one public [ARCO-ERA5](https://github.com/google-research/arco-era5)
snapshot and calculates local transfer at 200 hPa. It uses 00 UTC on
1 September 2020 and the 150, 200 and 250 hPa levels for the vertical
stencil. By default, the 0.25° data are low-pass filtered and
resampled to a global 1° grid. You can instead choose 0.5° or the native
0.25° grid; finer grids require more time and memory. The default CLI path
is spherical harmonics with a shallow atmosphere, matched mollifiers and
float32 output.

For an interactive version, see the [Jupyter notebook](era5-tutorial.ipynb).

The preparation helper below lives in the repository, so run these commands
from a LoSSETT checkout. Install the harmonic extra and the HTTP dependency
used by fsspec in your chosen Python environment:

```bash
pip install -e '.[harmonic]' aiohttp
python -m tools.prepare_era5_tutorial --grid-spacing 1.0 --output era5_input_1deg.nc
```

Change `--grid-spacing` to `0.5` or `0.25` and choose a matching output
filename to use a finer grid. The helper also accepts `2.0`; its legacy
`--coarsen` option selects that grid. Update `input` in the TOML below to
match the chosen filename.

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
atmospheric budget. Before resampling to a coarser grid, a spherical-harmonic cosine taper
removes high-degree velocity structure; the input file records its pass and
stop degrees. The native 0.25° option uses neither taper nor resampling.
Different grids therefore also have different input bandwidths: differences
between their transfers are not solely numerical grid effects. These fields
are intended to demonstrate the CLI, not establish scientifically converged
transfers. The input records these assumptions and the grid spacing.

## Resolution and sensitivity warning

**The default 1° grid is for a quick demonstration.** Coarsening removes
velocity information that can matter to the transfer, even at large filter
scales. The native 0.25° grid retains more of the available input, but it is
not automatically converged.

For this same 200 hPa snapshot, a separate experiment sharply truncated the
native input to spherical-harmonic degrees 127 and 255, keeping the
calculation grid and degree fixed. The global area-weighted RMS differences
between the total-transfer maps, divided by the RMS of the degree-255 map,
were:

| G support radius | Increment | LES |
| --- | ---: | ---: |
| 1000 km | 32.1% | 4.1% |
| 2000 km | 32.0% | 1.2% |

In a second experiment using the native grid, input degrees 359 and 719,
calculation degree 719 and the same level and stencil, the global
area-weighted RMS differences were:

| UTC | G support (km) | Increment total | Increment mixed | Increment rest | LES total | LES mixed | LES rest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 1000 | 9.87% | 9.92% | 1.19% | 0.214% | 0.208% | 0.0735% |
| 00 | 2000 | 8.19% | 8.20% | 0.565% | 0.0690% | 0.0641% | 0.0285% |
| 06 | 1000 | 9.75% | 9.80% | 1.22% | 0.225% | 0.195% | 0.112% |
| 06 | 2000 | 7.66% | 7.68% | 0.601% | 0.0711% | 0.0606% | 0.0356% |
| 12 | 1000 | 11.20% | 11.42% | 1.24% | 0.258% | 0.258% | 0.0625% |
| 12 | 2000 | 8.56% | 8.57% | 0.558% | 0.0829% | 0.0790% | 0.0228% |

Each entry is divided by the degree-719 **total** RMS for the same
formulation, time and scale. “Rest” is the combined map of the
horizontal-isotropic, horizontal-deviatoric and vertical-normal components.
The mixed difference dominated the increment difference in these cases.
The mixed and rest RMS differences do not add to the total RMS difference:
their maps can reinforce or cancel.

These are map-difference RMS ratios, not pointwise errors or error estimates.
The three snapshots are from one day, one level and one pressure stencil.
Degree 255 or 719 is a comparison reference, not proven converged, and these
cases do not establish a general ordering of the diagnostics. Both
experiments used sharp spectral cutoffs, not the tutorial's cosine-tapered
grids, so the percentages are **not** direct estimates of the error from
choosing 1° instead of 0.25°. See the reproducible
[input-bandwidth benchmark](../benchmarks/README.md#input-information-bandwidth-sweep).

Vertical sampling matters too. For the same snapshot at 1000 km support,
changing the pressure stencil from 150/200/250 to 175/200/225 hPa gave
total-map difference RMS ratios of 43.7% for increment and 15.5% for LES,
relative to the narrower-stencil RMS over latitudes within 75° of the equator.
This is a sensitivity comparison, not a vertical-convergence or error test.
The CLI warns that its three-point vertical derivatives may be sensitive to
vertical resolution; even a horizontal-velocity-only calculation retains
some vertical derivatives. Interpolating levels does not recover unresolved
vertical structure, and the current filter has no finite vertical width.

For scientific use, check input bandwidth, calculation bandwidth and vertical
sampling separately at the scales and locations of interest. The default
harmonic calculation degree is the grid maximum: 179 on 1° and 719 on 0.25°.
Using the maximum does not establish accuracy, and changing `--lmax` changes
both the input projection and retained filtered-moment bandwidth.

## Configure and run

Save the following as `era5.toml` in the checkout root. It requests both
increment and LES transfers at two G support radii. All paths in a TOML file
are relative to the **working directory**, not the file itself.

```toml
config_version = 1
input = "era5_input_1deg.nc"
output_dir = "era5_default"
geometry = "spherical"
fluid = "anelastic"
vertical_coordinate_type = "p"
vertical_coordinate = "pressure"
levels = [200]
vertical_velocity_type = "w"
times = [0]
density_variable = "reference_density"
reference_pressure = 150
reference_radius = 6384608.410513142
gravity = 9.80665
transfer_type = "both"
kernel = "mollifier"
support_radii = [2000000, 4000000]
```

Check the configuration, create a new output directory and run:

```bash
lossett --config era5.toml --validate-config
mkdir era5_default
lossett --config era5.toml
```

Static validation does not open the input or check its grid or output path.
Explicit command-line options override the TOML file. The supplied radius is
the helper's printed 150 hPa anchor in metres. The default `scale-reference`
is G, so these are G support radii of 2000 and 4000 km; matched H radii are
1000 and 2000 km. Support radius is not necessarily an equivalent Fourier
wavelength. The calculation uses the full global input. A warning
about the maximum harmonic bandlimit is not a convergence test.

## Inspect and plot both formulations

The following plots both formulations and both scales on a shared colour
scale:

```python
import matplotlib.pyplot as plt
import xarray as xr

with xr.open_dataset("era5_default/transfer.nc") as ds:
    print(ds)
    print(ds.attrs["resolved_config"])
    maps = ds.transfer.sel(component="total").isel(time=0, level=0).load()

formulations = ["increment", "les"]
scales = maps.scale.values
limit = float(abs(maps).max())
fig, axes = plt.subplots(len(formulations), len(scales), figsize=(12, 7),
                         squeeze=False, layout="constrained")
for row, formulation in enumerate(formulations):
    for col, scale in enumerate(scales):
        image = maps.sel(formulation=formulation, scale=scale).plot(
            ax=axes[row, col], x="longitude", y="latitude", cmap="RdBu_r",
            vmin=-limit, vmax=limit, add_colorbar=False,
        )
        axes[row, col].set_title(f"{formulation.upper()}, G support {scale / 1000:g} km")
fig.colorbar(image, ax=axes.ravel().tolist(), label="Transfer (m² s⁻³)", shrink=0.8)
plt.show()
```

`transfer` has time, level, scale, formulation, component, latitude and
longitude dimensions, with units of m² s⁻³. Positive transfer is downscale.
Increment and LES are distinct local diagnostics; their components need not
agree term by term. The default stores the total only.

## Try a regional decomposition

This second calculation adds the decomposition, uses float64 output and
selects a regional output window. `--subdomain` selects output origins, not
the filtering domain. The full global input is still required.

```bash
mkdir era5_options
lossett --config era5.toml --output-dir era5_options \
  --compute-decomposition --output-dtype float64 \
  --subdomain 30 70 230 330
```

These longitude bounds use the input's 0–360° convention: 230–330°E is
130–30°W. The CLI currently requires increasing bounds and does not wrap a
subdomain across the 0° meridian.

The [advanced tutorial](era5-advanced-tutorial.md) compares Boussinesq and
anelastic fluids, shallow and deep atmospheres, the four components, and
the horizontal-velocity-only diagnostic.
See the [CLI reference](cli.md) for all options and backend-specific
limitations. Always check grid, spectral-bandwidth, filter-scale and
vertical-stencil convergence; one successful calculation does not establish
accuracy.
