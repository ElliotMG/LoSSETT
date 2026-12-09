# Validation tests and experiments

This guide groups existing checks by their scientific or software purpose.
Groups overlap: a manufactured test may exercise a particular backend, and
an experiment can have its own small regression tests. No group replaces
the full test suite. For benchmark commands, see the
[benchmark guide](../benchmarks/README.md).

## Analytic and manufactured transfer

- Cartesian filtering, affine flows and the anelastic local identity:
  [test_cartesian_filter.py](../tests/test_cartesian_filter.py) and
  [test_symbolic_cartesian_analytic.py](../tests/test_symbolic_cartesian_analytic.py).
- Spherical toroidal, poloidal and continuity-compatible radial flows:
  [test_spherical_analytic_transfer.py](../tests/test_spherical_analytic_transfer.py),
  [test_spherical_anelastic_analytic.py](../tests/test_spherical_anelastic_analytic.py),
  [test_spherical_combined_analytic.py](../tests/test_spherical_combined_analytic.py),
  [test_spherical_combined_global.py](../tests/test_spherical_combined_global.py),
  [test_harmonic_manufactured_transfer.py](../tests/test_harmonic_manufactured_transfer.py)
  and [test_symbolic_spherical_analytic.py](../tests/test_symbolic_spherical_analytic.py).
  Their fields and limitations are in the
  [spherical analytic reference](spherical-analytic-transfer-tests.md).
  Combined-flow full-map checks compare harmonic and FFT increment and LES
  totals and components with independent finite SO(3) cubature; pairwise
  checks remain at selected origins. The increment integrands are also
  checked symbolically and recover the poloidal closed reference.
- Other spherical manufactured flows, differential operators and radial-bin
  integration: [test_group_les_workflow.py](../tests/test_group_les_workflow.py),
  [test_spherical_differential_operators.py](../tests/test_spherical_differential_operators.py)
  and [test_radial_binning.py](../tests/test_radial_binning.py).

## Conservation, local budgets and spectral identities

- Local and spectral relationships:
  [test_spherical_flux_identities.py](../tests/test_spherical_flux_identities.py),
  [test_filter_spectral_correspondence.py](../tests/test_filter_spectral_correspondence.py),
  [test_spherical_spectral_flux.py](../tests/test_spherical_spectral_flux.py)
  and [test_spherical_filter_spectra.py](../tests/test_spherical_filter_spectra.py).
  The periodic Cartesian spectrum test's velocity, gradient and global mean
  energy are independently checked in
  [test_symbolic_cartesian_analytic.py](../tests/test_symbolic_cartesian_analytic.py).
  A separate exact Fourier-triad calculation derives nonzero LES transfer,
  nonlinear work and the divergence correction for a divergent periodic
  field with an isotropic multiplier. It checks all three against numerical
  filtering at three Gaussian widths; it does not validate an anelastic or
  bounded-domain budget.
  The spherical local-spectrum test's manufactured degree-zero, one and two
  energies and their mutual orthogonality are independently checked with
  exact symbolic sphere integrals in
  [test_symbolic_spherical_analytic.py](../tests/test_symbolic_spherical_analytic.py).
  The spectral-flux tests integrate manufactured incompressible advective work
  over a three-dimensional spherical shell between an inner and an outer
  spherical surface. An open-shell case checks the nonzero energy flux through
  each surface against a symbolic polynomial reference and verifies that the
  integrated work equals the outer flux minus the inner flux, both measured
  in the outward radial direction. A tangential divergence-free case checks
  zero integrated work when neither surface admits radial flow; its nonzero
  local work has an independently verified symbolic polynomial reference,
  odd under reflection in one coordinate. These tests do
  not establish conservation of a complete atmospheric energy budget or
  treatment of terrain or physical surfaces in the CLI.
- Spherical matched local budgets and shell spectral work:
  [test_harmonic_transfer_budget.py](../tests/test_harmonic_transfer_budget.py)
  tests the experimental
  [budget driver](../experiments/group_filter/benchmark_harmonic_transfer_budget.py).
  Its explicit continuity and residual terms must be inspected; it is not a
  full-volume conservation test.
  At 200 hPa in a DYAMOND snapshot, degree-200 residual RMS decreased from
  0.00194 to 0.000000902 m² s⁻³ at 2000 km support and from 0.00203 to
  0.000000938 m² s⁻³ at 4000 km when the three-level stencil was narrowed
  from 150/200/250 to 199/200/201 hPa. The narrower levels are quadratic
  interpolations of the same three observations, not independently resolved
  atmospheric data. This strongly implicates vertical discretization in the
  local residual, but does not establish true atmospheric vertical convergence.
  [test_spherical_analytic_budget.py](../tests/test_spherical_analytic_budget.py)
  independently checks the continuum horizontal and radial flux divergence,
  endpoint and transfer terms for the anelastic poloidal/radial flow, including
  a symbolic identity check. It samples the continuous field at successively
  closer levels for constant, linear and exponential density and demonstrates
  second-order vertical convergence. For the combined toroidal/poloidal/radial
  flow it checks transfer totals at one non-axisymmetric point, global budget
  residual refinement and each budget term against independent continuum SO(3)
  cubature. Individual divergence and endpoint cross terms are also checked at
  one origin. The cubature is not a fully expanded symbolic budget formula.
- Independently observed ERA5 levels were compared with a quadratic
  reconstruction in a separate
  [five-level shell-budget benchmark](../benchmarks/harmonic_vertical_budget.py).
  At 200 hPa on 1 September 2020, using 0.25-degree ERA5, degree 200 and
  1000/2000 km support, area-weighted residual RMS values were:

  | Stencil (hPa) | 1000 km | 2000 km |
  | --- | ---: | ---: |
  | Observed 150/200/250 | 0.001408 | 0.001611 |
  | Observed 175/200/225 | 0.000973 | 0.001083 |
  | Reconstructed 175/200/225 | 0.000381 | 0.000436 |

  Values are in m² s⁻³. Relative to the observed-narrow transfer RMS,
  the reconstructed-narrow map differences were 31.49%/31.97% for
  increment and 15.39%/12.24% for LES at 1000/2000 km, respectively.
  The smaller reconstructed residual therefore does not imply a more
  accurate atmospheric transfer. Two observed spacings at one time and level
  are a sensitivity comparison, not a convergence order or error bound.
  The test uses deep reference shells and standard-atmosphere density;
  pressure-surface geometry and the approximation of geometric vertical
  velocity from pressure velocity remain limitations. The spectral and
  physical nonlinear shell work agree, but this is not full-volume
  conservation. Input preparation and reproducibility details are in the
  [benchmark guide](../benchmarks/README.md#five-level-era5-budget-comparison).
  A controlled reference-state sensitivity at 1000 km scaled the entire
  standard-atmosphere density profile by 0.9 or 1.1, held the 150 hPa
  radius anchor and winds fixed, and reconstructed radii hydrostatically.
  Relative to the original observed-narrow case, global area-weighted
  transfer-map difference RMS divided by the original transfer RMS was
  about 6.51% for increment and 3.73% for LES for either factor.
  The continuity-correction map difference was about 18.1% of its original
  RMS. This perturbation changes pressure-to-height conversion and reference
  geometry together, but not the logarithmic density gradient; it is a
  prescribed sensitivity, not a measured density profile or error bound.
  A component comparison of these same cases found that the mixed-map
  difference RMS, divided by the unperturbed total-map RMS, was 6.512%
  for increment and 3.725% for LES for both density factors. The
  corresponding differences for the combined non-mixed map were
  0.0084%/0.0071% for increment and 0.0069%/0.0056% for LES at factors
  0.9/1.1, respectively. Thus the mixed difference dominates in this
  experiment; these RMS values do not add because map differences can
  reinforce or cancel. The component calculation reproduced the saved
  total maps and component closure, but it does not prove the same
  attribution for other fields, profiles or scales.
- Cartesian C-grid reconstruction and local budgets:
  [test_monc_discretization_checks.py](../tests/test_monc_discretization_checks.py)
  and [test_monc_identity_pilot.py](../tests/test_monc_identity_pilot.py).
  The separate [Cartesian experiments](../experiments/cartesian/) retain
  native-continuity, reconstruction, collocation and transport comparisons.

## Kernels, backend agreement and convergence

- Group filtering and increments:
  [test_group_filter.py](../tests/test_group_filter.py),
  [test_group_increments.py](../tests/test_group_increments.py),
  [test_outer_increment_moments.py](../tests/test_outer_increment_moments.py),
  [test_global_increment_path.py](../tests/test_global_increment_path.py) and
  [test_transfer_block.py](../tests/test_transfer_block.py).
- Harmonic, FFT and pairwise implementations:
  [test_harmonic_vector_filter.py](../tests/test_harmonic_vector_filter.py),
  [test_harmonic_increment_filter.py](../tests/test_harmonic_increment_filter.py),
  [test_harmonic_shallow_pairwise.py](../tests/test_harmonic_shallow_pairwise.py),
  [test_fft_les_filter.py](../tests/test_fft_les_filter.py),
  [test_fft_increment_split.py](../tests/test_fft_increment_split.py) and
  [test_fft_kernel_cache.py](../tests/test_fft_kernel_cache.py).
- Fixed-input grid convergence:
  [test_harmonic_fixed_field_convergence.py](../tests/test_harmonic_fixed_field_convergence.py);
  driver regressions and distinct bandwidth/vertical experiments:
  [test_benchmarks.py](../tests/test_benchmarks.py).
  The increment API's existing `output_lmax` can truncate filtered moments
  below the unchanged input projection `lmax`; focused tests check its
  default and its effect on a degree-six input. For that input with
  `output_lmax=2`, the final transfer has a nonzero degree-18 contribution
  that agrees with an independent Legendre-polynomial and discrete vertical
  difference reference. This contribution includes finite-difference
  product-rule error and is not a continuum-convergence result. The override
  is not a unified CLI option and has no corresponding LES override.
- Filter and tensor commutation:
  [test_filter_commutation.py](../tests/test_filter_commutation.py),
  [test_spherical_vector_filter.py](../tests/test_spherical_vector_filter.py)
  and [test_flowsieve_tensor_commutation.py](../tests/test_flowsieve_tensor_commutation.py).

## Geometry, quadrature and increments

[test_spherical_geometry.py](../tests/test_spherical_geometry.py),
[test_geometry_vs_reference.py](../tests/test_geometry_vs_reference.py),
[test_geometry_archive.py](../tests/test_geometry_archive.py),
[test_angular_integration.py](../tests/test_angular_integration.py),
[test_angular_quadrature.py](../tests/test_angular_quadrature.py),
[test_angular_weights.py](../tests/test_angular_weights.py) and
[test_field_increments.py](../tests/test_field_increments.py) check
complementary geometric and integration operations.

## Real data, workflows and interfaces

Input preparation and real-field benchmarks are covered by
[test_benchmark_regridding.py](../tests/test_benchmark_regridding.py),
[test_convert_dyamond_benchmark.py](../tests/test_convert_dyamond_benchmark.py),
[test_real_benchmark.py](../tests/test_real_benchmark.py),
[test_flowsieve_horizontal_benchmark.py](../tests/test_flowsieve_horizontal_benchmark.py),
[test_regional_n1280_month.py](../tests/test_regional_n1280_month.py),
[test_regional_pairwise_map.py](../tests/test_regional_pairwise_map.py) and
[test_plot_transfer_comparison.py](../tests/test_plot_transfer_comparison.py).

CLI, output and tutorial workflows are covered by
[test_unified_cli.py](../tests/test_unified_cli.py),
[test_unified_cli_cartesian.py](../tests/test_unified_cli_cartesian.py),
[test_unified_cli_scales.py](../tests/test_unified_cli_scales.py),
[test_group_workflow.py](../tests/test_group_workflow.py),
[test_group_les_workflow.py](../tests/test_group_les_workflow.py),
[test_harmonic_workflow.py](../tests/test_harmonic_workflow.py),
[test_transfer_output.py](../tests/test_transfer_output.py) and
[test_era5_tutorial.py](../tests/test_era5_tutorial.py).

The [group-filter experiments](../experiments/group_filter/) contain
additional prototypes, checks and experimental tests. They are intentionally
retained separately from production backend tests because their reference,
scope or discretization can differ.

## Naming and consolidation

For new tests use `test_<geometry-or-backend>_<purpose>.py` when useful,
and descriptive `test_<field>_<behavior>` functions. Name benchmark drivers
for their geometry/backend and controlled variable, for example
`harmonic_input_bandwidth.py`. Put shared test fixtures and exact-reference
support outside collected `test_*.py` modules. Keep analytic formulas,
independent physical-space references, different discretizations and
experiments separate even when their assertions overlap. Before renaming an
existing experiment, check scripts, documentation, imports and externally
recorded commands; avoid invalidating reproducibility merely for consistency.
