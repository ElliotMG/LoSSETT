# Advanced ERA5 tutorial: physics choices and decomposition

This example builds on the [introductory tutorial](era5-tutorial.md) and its
prepared input and `era5.toml` files. It compares fluid and atmosphere
approximations, explores the four-part decomposition and demonstrates
horizontal-velocity-only transfer. Run from the checkout root; all calculations
use the chosen global input grid even though only a regional window is saved.

The ERA5 preparation assumptions still apply: the converted geometric velocity
is approximate, pressure surfaces are reference-radius spheres, and the
standard-atmosphere profile is not an ERA5 density or geopotential field.
These comparisons illustrate sensitivity to choices, not which approximation
is accurate for the atmosphere.

## Run a controlled set of cases

The function below keeps the data, level, output region, kernel relationship
and 2000 km G support radius the same. It overrides the introductory TOML
settings at the command line, requests float64 output and retains all four
components. Each `mkdir` requires a fresh directory, so no result is
overwritten. Run whichever cases you need; all four are needed for the
comparisons below.

```bash
run_case () {
  directory="$1"
  shift
  mkdir "$directory"
  lossett --config era5.toml --output-dir "$directory" \
    --support-radii 2000000 --compute-decomposition --output-dtype float64 \
    --subdomain 30 70 230 330 "$@"
}

run_case era5_shallow_anelastic --atmosphere shallow --fluid anelastic
run_case era5_deep_anelastic --atmosphere deep --fluid anelastic
run_case era5_shallow_boussinesq --atmosphere shallow --fluid boussinesq \
  --reference-density 0.32159509
run_case era5_deep_boussinesq --atmosphere deep --fluid boussinesq \
  --reference-density 0.32159509
```

The regional bounds select 30–70°N, 230–330°E (130–30°W) **output origins**,
not the filtering domain. `--support-radii` replaces the two TOML radii for
these runs. The Boussinesq cases use a constant density of 0.32159509 kg m⁻³,
approximately the prepared standard-atmosphere density at 200 hPa. The
explicit `--reference-density` replaces the TOML `density_variable` rather
than combining with it.

The shallow/deep comparison changes the spherical metric and curvature
treatment. The Boussinesq/anelastic comparison also changes the reference
density used in the hydrostatic pressure-to-height mapping: with pressure
coordinates it is **not** an isolated change to the transfer formula alone.
Both retain the same 150 hPa radius anchor. Boussinesq here is an illustrative
constant-density approximation, not a reconstruction of actual ERA5
pressure-surface heights.

## Compare total transfers

This example compares the 2000 km increment and LES totals between atmosphere
choices for each fluid, and between fluids for each atmosphere.
`xr.align(..., join="exact")` refuses to compare mismatched coordinates.
Differences are sensitivities, not error estimates.

```python
import xarray as xr

def total(path):
    with xr.open_dataset(path) as ds:
        return ds.transfer.sel(component="total", scale=2000000).load()

for fluid in ("anelastic", "boussinesq"):
    shallow, deep = xr.align(
        total(f"era5_shallow_{fluid}/transfer.nc"),
        total(f"era5_deep_{fluid}/transfer.nc"),
        join="exact",
    )
    for formulation in ("increment", "les"):
        difference = (deep - shallow).sel(formulation=formulation)
        print(fluid, formulation, "deep minus shallow max:",
              float(abs(difference).max()), "m² s⁻³")

for atmosphere in ("shallow", "deep"):
    boussinesq, anelastic = xr.align(
        total(f"era5_{atmosphere}_boussinesq/transfer.nc"),
        total(f"era5_{atmosphere}_anelastic/transfer.nc"),
        join="exact",
    )
    for formulation in ("increment", "les"):
        difference = (anelastic - boussinesq).sel(formulation=formulation)
        print(atmosphere, formulation, "anelastic minus Boussinesq max:",
              float(abs(difference).max()), "m² s⁻³")
```

## Inspect the four-part decomposition

For each formulation, `total` is the sum of `horizontal_isotropic`,
`horizontal_deviatoric`, `vertical_normal` and `mixed`. The decomposition
organizes contributions within each diagnostic: increment and LES components
are not generally equivalent term by term. A small closure residual checks
the decomposition arithmetic, not physical accuracy.

```python
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

names = ["horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"]
with xr.open_dataset("era5_shallow_anelastic/transfer.nc") as ds:
    transfer = ds.transfer.sel(scale=2000000).isel(time=0, level=0).load()
    components = transfer.sel(component=names)
    residual = transfer.sel(component="total") - components.sum("component")
    print("Maximum closure residual:", float(abs(residual).max()), "m² s⁻³")
    np.testing.assert_allclose(residual, 0, rtol=0, atol=1e-12)

# Plot the four LES contributions on one common colour scale.
les = components.sel(formulation="les")
limit = float(abs(les).max())
fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
for ax, name in zip(axes.flat, names):
    image = les.sel(component=name).plot(
        ax=ax, x="longitude", y="latitude", cmap="RdBu_r",
        vmin=-limit, vmax=limit, add_colorbar=False,
    )
    ax.set_title(name.replace("_", " "))
fig.colorbar(image, ax=axes.ravel().tolist(), label="Transfer (m² s⁻³)", shrink=0.8)
plt.show()
```

Repeat with `formulation="increment"` to inspect the increment decomposition.

## Compare horizontal-velocity-only transfer

Run another shallow anelastic case with the same input, scale and output
region as `era5_shallow_anelastic`:

```bash
run_case era5_horizontal_velocity --atmosphere shallow --fluid anelastic \
  --horizontal-only horizontal-velocity
```

This sets vertical velocity to zero **before** filtering and computing the
transfer; it does not read the input vertical-velocity variable. It computes
transfer for the horizontal velocity field, not the full three-dimensional
transfer with vertical derivatives selectively omitted. Three vertical levels
and `vertical_velocity_type = "w"` are still required. The distinct
`horizontal-derivatives` option is not implemented.

Compare the two diagnostics without interpreting their difference as an error:

```python
with xr.open_dataset("era5_horizontal_velocity/transfer.nc") as ds:
    print("Horizontal-only mode:", ds.attrs["horizontal_only"])
    horizontal = ds.transfer.sel(component="total", scale=2000000).load()

full, horizontal = xr.align(
    total("era5_shallow_anelastic/transfer.nc"), horizontal, join="exact"
)
for formulation in ("increment", "les"):
    difference = (full - horizontal).sel(formulation=formulation)
    print(formulation, "full minus horizontal-velocity-only max:",
          float(abs(difference).max()), "m² s⁻³")
```

Use the [CLI reference](cli.md) for other backends, kernel relationships,
selection options and limitations. Check grid, bandwidth, filter-scale and
vertical-stencil convergence before interpreting the differences.
