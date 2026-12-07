# Cartesian workflows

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

