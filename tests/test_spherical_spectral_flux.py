"""Shell spectral-flux identities, including the radial transport."""

import numpy as np
import pytest

ducc0 = pytest.importorskip("ducc0")

from lossett.calc.group_filter import group_filter_shell


def _field(points):
    x, y = points[..., 0], points[..., 1]
    a, b, c = 0.8, 0.4, 0.6
    u = np.stack((x*x + a*x + c, -(2*x + a)*y + b, np.zeros_like(x)), axis=-1)
    gradient = np.zeros(points.shape[:-1] + (3, 3))
    gradient[..., 0, 0] = 2*x + a
    gradient[..., 1, 0] = -2*y
    gradient[..., 1, 1] = -2*x - a
    return u, gradient


def _grid():
    z, w = np.polynomial.legendre.leggauss(8)
    z, w = z[::-1], w[::-1]
    longitude = 2*np.pi*np.arange(16)/16
    zz, phi = np.meshgrid(z, longitude, indexing="ij")
    s = np.sqrt(1 - zz*zz)
    normal = np.stack((s*np.cos(phi), s*np.sin(phi), zz), axis=-1)
    theta = np.stack((zz*np.cos(phi), zz*np.sin(phi), -s), axis=-1)
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    weights = np.broadcast_to(w[:, None]*2*np.pi/len(longitude), zz.shape)
    return normal, theta, east, weights


def _degree_transfer(u, nonlinear, normal, theta, east, lmax=5):
    def coefficients(v):
        tangent = np.stack((np.sum(v*theta, axis=-1), np.sum(v*east, axis=-1)))
        radial = np.sum(v*normal, axis=-1)[None]
        return (ducc0.sht.analysis_2d(map=tangent, spin=1, lmax=lmax, geometry="GL", nthreads=1),
                ducc0.sht.analysis_2d(map=radial, spin=0, lmax=lmax, geometry="GL", nthreads=1))
    ut, ur = coefficients(u)
    nt, nr = coefficients(nonlinear)
    result = np.zeros(lmax + 1)
    for m in range(lmax + 1):
        for degree in range(m, lmax + 1):
            index = m*(2*lmax + 1 - m)//2 + degree
            product = np.sum(ut[:, index].conj()*nt[:, index]) + ur[0, index].conj()*nr[0, index]
            result[degree] -= (1 if m == 0 else 2)*product.real/(4*np.pi)
    return result


def test_spherical_shell_spectral_flux_includes_radial_transport():
    normal, theta, east, weights = _grid()
    targets, weight = normal.reshape(-1, 3), weights.ravel()
    radius, step, heat_time = 1., 1e-3, 0.5
    velocities = [_field(r*normal)[0] for r in
                  (radius - 2*step, radius - step, radius, radius + step, radius + 2*step)]
    u, gradient = _field(radius*normal)
    nonlinear = np.einsum("...ij,...j->...i", gradient, u)
    transfer = _degree_transfer(u, nonlinear, normal, theta, east)
    np.testing.assert_allclose(transfer.sum(), -np.sum(weights*np.sum(u*nonlinear, axis=-1))/(4*np.pi),
                               atol=2e-13)
    B = np.array([np.sum(weights*np.sum(v*v, axis=-1)*np.sum(v*normal, axis=-1)/2)/(4*np.pi)
                  for v in velocities])
    dB = (B[0] - 8*B[1] + 8*B[3] - B[4])/(12*step) + 2*B[2]/radius
    assert abs(dB) > 1e-3
    np.testing.assert_allclose(-transfer.sum(), dB, atol=1e-10)

    A = np.zeros(5)
    pi = 0.
    increment_tendency = 0.
    for index in np.ndindex(normal.shape[:2]):
        direction = normal[index]
        w = weights[index]/(4*np.pi)
        filtered = []
        for j, velocity in enumerate(velocities):
            vectors = velocity.reshape(-1, 3)
            tensor = vectors[..., :, None]*vectors[..., None, :]
            result = group_filter_shell(direction, targets, vectors, tensor, weight,
                                        heat_time=heat_time, quadrature_tolerance=1e-8)
            U = result["vector"]
            stress = result["tensor"] - np.outer(U, U)
            A[j] += w*(0.5*(U@U)*(U@direction) + U@stress@direction)
            filtered.append(result)
        filtered_gradient = group_filter_shell(
            direction, targets, u.reshape(-1, 3), gradient.reshape(-1, 3, 3), weight,
            heat_time=heat_time, quadrature_tolerance=1e-8)["tensor"]
        stress = filtered[2]["tensor"] - np.outer(filtered[2]["vector"], filtered[2]["vector"])
        pi -= w*np.sum(stress*filtered_gradient)
        cross = u[..., :, None]*nonlinear[..., None, :]
        Gu = group_filter_shell(direction, targets, u.reshape(-1, 3), cross.reshape(-1, 3, 3), weight,
                                heat_time=2*heat_time, quadrature_tolerance=1e-8)
        Gn = group_filter_shell(direction, targets, nonlinear.reshape(-1, 3),
                                np.zeros((len(targets), 3, 3)), weight,
                                heat_time=2*heat_time, quadrature_tolerance=1e-8)
        increment_tendency += w*0.5*(u[index]@Gn["vector"] + Gu["vector"]@nonlinear[index]
                                     - np.trace(Gu["tensor"]) - u[index]@nonlinear[index])
    dA = (A[0] - 8*A[1] + 8*A[3] - A[4])/(12*step) + 2*A[2]/radius
    degree = np.arange(len(transfer))
    response = np.exp(-heat_time*degree*(degree + 1))
    weighted_transfer = -np.sum(response**2*transfer)
    assert abs(weighted_transfer) > 1e-3
    np.testing.assert_allclose(increment_tendency, weighted_transfer - dB, atol=2e-9)
    np.testing.assert_allclose(pi, weighted_transfer - dA, atol=2e-9)
    np.testing.assert_allclose(increment_tendency - pi, dA - dB, atol=2e-9)


@pytest.mark.parametrize("inner,outer", [(0.6, 1.4), (0.9, 1.7)])
def test_spherical_volume_spectral_work_matches_both_boundary_fluxes(inner, outer):
    """Check work between two spherical surfaces against both radial energy fluxes."""
    normal, theta, east, weights = _grid()
    nodes, radial_weights = np.polynomial.legendre.leggauss(4)
    radii = (outer + inner)/2 + (outer - inner)*nodes/2
    radial_weights *= (outer - inner)/2
    volume_work = 0.
    for radius, radial_weight in zip(radii, radial_weights):
        velocity, gradient = _field(radius*normal)
        nonlinear = np.einsum("...ij,...j->...i", gradient, velocity)
        spectral = _degree_transfer(velocity, nonlinear, normal, theta, east)
        volume_work -= 4*np.pi*radial_weight*radius**2*np.sum(spectral)

    def boundary_flux(radius):
        velocity, _ = _field(radius*normal)
        energy_flux = np.sum(velocity*velocity, axis=-1)*np.sum(velocity*normal, axis=-1)/2
        return radius**2*np.sum(weights*energy_flux)

    def exact_boundary_flux(radius):
        a, b, c = 0.8, 0.4, 0.6
        return 4*np.pi*radius**2*a*radius*(-35*b*b + 35*c*c + 56*c*radius**2
                                            + 9*radius**4)/105

    inner_flux, outer_flux = boundary_flux(inner), boundary_flux(outer)
    assert abs(inner_flux) > 0.1
    assert abs(outer_flux) > 0.1
    np.testing.assert_allclose([inner_flux, outer_flux],
                               [exact_boundary_flux(inner), exact_boundary_flux(outer)],
                               rtol=0, atol=3e-13)
    np.testing.assert_allclose(volume_work, outer_flux - inner_flux, rtol=0, atol=3e-12)
    assert abs(volume_work - outer_flux) > 0.1


def test_toroidal_impermeable_shell_has_zero_integrated_spectral_work():
    """Check zero net work when neither spherical surface admits radial flow."""
    normal, theta, east, weights = _grid()
    matrix = np.array([[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]])
    volume_work = 0.
    nodes, radial_weights = np.polynomial.legendre.leggauss(4)
    radii = 1. + 0.4*nodes
    for radius, radial_weight in zip(radii, 0.4*radial_weights):
        points = radius*normal
        vector = np.cross(points, points @ matrix)
        gradient = np.stack([
            np.cross(np.broadcast_to(direction, points.shape), points @ matrix)
            + np.cross(points, matrix @ direction)
            for direction in np.eye(3)
        ], axis=-1)
        nonlinear = np.einsum("...ij,...j->...i", gradient, vector)
        work = np.sum(vector*nonlinear, axis=-1)
        x, y, z = np.moveaxis(points, -1, 0)
        exact_work = y*(x*x - z*z)*(x*x + y*y + z*z)
        np.testing.assert_allclose(work, exact_work, rtol=0, atol=1e-13)
        assert np.max(np.abs(work)) > 1e-3
        np.testing.assert_allclose(np.trace(gradient, axis1=-2, axis2=-1), 0, atol=1e-13)
        np.testing.assert_allclose(np.sum(vector*normal, axis=-1), 0, atol=1e-13)
        transfer = _degree_transfer(vector, nonlinear, normal, theta, east)
        np.testing.assert_allclose(-4*np.pi*transfer.sum(), np.sum(weights*work), atol=1e-12)
        volume_work -= 4*np.pi*radial_weight*radius**2*transfer.sum()
    assert abs(volume_work) < 1e-12
