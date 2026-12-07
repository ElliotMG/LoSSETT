"""Validate the three-level reference geometry for harmonic calculations."""

import numpy as np


def validate_vertical_reference(radii, coordinate, density, gravity, *,
                                coordinate_type, fluid, atmosphere, shallow_radius):
    """Return coordinates, density, horizontal radii and dcoordinate/dheight."""
    if coordinate_type not in ("height", "pressure") or fluid not in ("boussinesq", "anelastic") or atmosphere not in ("deep", "shallow"):
        raise ValueError("invalid coordinate, fluid or atmosphere option")
    radii, coordinate = (np.asarray(value, dtype=float) for value in (radii, coordinate))
    if (radii.shape != (3,) or coordinate.shape != (3,)
            or not np.isfinite(radii).all() or np.any(radii <= 0)
            or not np.isfinite(coordinate).all()
            or not (np.all(np.diff(coordinate) > 0) or np.all(np.diff(coordinate) < 0))):
        raise ValueError("radii and vertical coordinate must contain three finite monotonic levels")
    rho = None if density is None else np.asarray(density, dtype=float)
    if rho is None and (coordinate_type == "pressure" or fluid == "anelastic"):
        raise ValueError("density is required for pressure or anelastic calculations")
    if rho is not None and (rho.shape != (3,) or not np.isfinite(rho).all() or np.any(rho <= 0)):
        raise ValueError("density must contain three positive finite values")
    if coordinate_type == "pressure":
        if (np.any(coordinate <= 0) or gravity is None or not np.isfinite(gravity) or gravity <= 0
                or np.any(np.diff(radii) * np.diff(coordinate) >= 0)):
            raise ValueError("pressure reference requires positive gravity and opposing pressure and radius profiles")
        if fluid == "boussinesq" and not np.all(rho == rho[1]):
            raise ValueError("Boussinesq pressure coordinates require constant reference density")
        factor = -rho[1] * gravity
    else:
        if not np.allclose(np.diff(radii), np.diff(coordinate), rtol=1e-9, atol=1e-8):
            raise ValueError("height and radii must increase together by the same amount")
        factor = 1.
    if atmosphere == "shallow":
        if shallow_radius is None or not np.isfinite(shallow_radius) or shallow_radius <= 0:
            raise ValueError("shallow geometry requires a positive finite shallow_radius")
        metric_radii = np.full(3, shallow_radius)
    else:
        metric_radii = radii
    return coordinate, rho, metric_radii, factor
