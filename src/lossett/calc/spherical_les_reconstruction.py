"""Reconstruct spherical LES transfer from filtered fields."""

import numpy as np

from lossett.calc.group_filter import les_transfer_decomposition
from lossett.calc.group_increments import full_velocity_gradient, latlon_shell_fields
from lossett.calc.spherical_vertical_reference import validate_vertical_reference


def reconstruct_les(latitude, longitude, radii, pressure, density, gravity, vectors, tensors, *,
                    shell_fields=latlon_shell_fields, coordinate_type="pressure", fluid="anelastic",
                    atmosphere="deep", shallow_radius=None):
    """Reconstruct total and four LES parts using a three-level vertical stencil."""
    latitude, longitude = np.asarray(latitude), np.asarray(longitude)
    pressure, density, metric_radii, factor = validate_vertical_reference(
        radii, pressure, density, gravity, coordinate_type=coordinate_type, fluid=fluid,
        atmosphere=atmosphere, shallow_radius=shallow_radius,
    )
    vectors, tensors = np.asarray(vectors), np.asarray(tensors)
    shape = (len(latitude), len(longitude))
    if (vectors.shape != (3, *shape, 3) or tensors.shape != (*shape, 3, 3)
            or not all(np.isfinite(a).all() for a in (vectors, tensors))):
        raise ValueError("invalid three-level LES fields")
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
    normal = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    middle = vectors[1]
    u = np.sum(middle * east, axis=-1)
    v = np.sum(middle * north, axis=-1)
    w = np.sum(middle * normal, axis=-1)
    normal, middle, horizontal, gradw = shell_fields(latitude, longitude, u, v, w, radius=metric_radii[1])
    radial = np.gradient(vectors, pressure, axis=0, edge_order=2)[1] * factor
    gradient = full_velocity_gradient(normal, middle, horizontal, gradw, radial, metric_radii[1],
                                      atmosphere=atmosphere)
    stress = (tensors + np.swapaxes(tensors, -1, -2)) / 2 - middle[..., :, None] * middle[..., None, :]
    total = -np.sum(stress * gradient, axis=(-2, -1))
    parts = les_transfer_decomposition(stress, gradient, normal)
    return np.stack((total, parts["horizontal_isotropic"], parts["horizontal_deviatoric"],
                     parts["vertical_normal"], parts["mixed"]), axis=-1)
