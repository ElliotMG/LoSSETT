"""Shared complete Cartesian increment, LES and orientation workloads."""

import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from experiments.cartesian.monc_discretization_checks import _increment_transfer
from lossett.calc.cartesian_filter import (
    filter_horizontal, increment_moments, increment_transfer_decomposition,
    les_transfer_decomposition, matched_kernel,
)
from lossett.calc.transfer_orientation import les_transfer_orientation
from benchmarks.harmonic_scaling import file_hash


COMPONENTS = ("total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed")
ROOT = Path(__file__).resolve().parents[1]


def provenance(paths):
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    if revision.returncode or status.returncode:
        raise RuntimeError(f"cannot record Git provenance: {revision.stderr}{status.stderr}")
    return {
        "git_revision": revision.stdout.strip(), "git_status": status.stdout,
        "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in paths},
        "host": platform.node(), "platform": platform.platform(), "python": sys.version,
        "numpy": np.__version__,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def verify_sources(source_hashes):
    for path, digest in source_hashes.items():
        if file_hash(ROOT / path) != digest:
            raise RuntimeError(f"source changed during Cartesian benchmark: {path}")


def manufactured_field(n, step=None):
    """Sample one smooth periodic field and its exact or centered vertical derivative."""
    x, y = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(n) * 2 * np.pi / n, indexing="ij")

    def field(z):
        return np.stack((
            (1 + 0.2 * z + 0.1 * z**3) * np.sin(x) * np.cos(y) + 0.3 * np.cos(2 * y),
            (1 - 0.1 * z + 0.15 * z**3) * np.cos(x) * np.sin(y) + 0.2 * np.sin(2 * x),
            (1 + 0.3 * z + 0.2 * z**3) * (0.7 * np.sin(x) + 0.5 * np.cos(y)),
        ), axis=-1)

    velocity = field(0.)
    gradient = np.empty((n, n, 3, 3))
    gradient[..., 0, 0] = np.cos(x) * np.cos(y)
    gradient[..., 0, 1] = -np.sin(x) * np.sin(y) - 0.6 * np.sin(2 * y)
    gradient[..., 1, 0] = -np.sin(x) * np.sin(y) + 0.4 * np.cos(2 * x)
    gradient[..., 1, 1] = np.cos(x) * np.cos(y)
    gradient[..., 2, 0] = 0.7 * np.cos(x)
    gradient[..., 2, 1] = -0.5 * np.sin(y)
    if step is None:
        gradient[..., 2] = np.stack((0.2 * np.sin(x) * np.cos(y),
                                     -0.1 * np.cos(x) * np.sin(y),
                                     0.3 * (0.7 * np.sin(x) + 0.5 * np.cos(y))), axis=-1)
    else:
        if not np.isfinite(step) or step <= 0:
            raise ValueError("vertical step must be positive and finite")
        gradient[..., 2] = (field(step) - field(-step)) / (2 * step)
    return velocity, gradient


def calculate(velocity, gradient, density_log_gradient, kernel):
    """Evaluate complete matched increments, LES and LES orientation factors."""
    times = {}
    start = time.perf_counter()
    matched = matched_kernel(kernel)
    times["matched_kernel_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    increments = increment_transfer_decomposition(
        velocity, gradient, matched, density_log_gradient=density_log_gradient)
    times["increment_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    mean = filter_horizontal(velocity, kernel)
    stress = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], kernel)
    stress -= mean[..., :, None] * mean[..., None, :]
    filtered_gradient = filter_horizontal(gradient, kernel)
    les = les_transfer_decomposition(stress, filtered_gradient)
    times["les_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    normal = np.broadcast_to(np.array([0., 0., 1.]), velocity.shape)
    factors = les_transfer_orientation(stress, filtered_gradient, normal)
    times["orientation_seconds"] = time.perf_counter() - start
    fields = []
    for parts in (increments, les):
        ordered = [parts[name] for name in COMPONENTS[1:]]
        fields.append(np.stack((sum(ordered), *ordered), axis=-1))
    result = np.stack(fields)
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite Cartesian transfer")
    direct_increment = np.sum(_increment_transfer(velocity, gradient, density_log_gradient, matched), axis=-1)
    direct_les = -np.einsum("...ij,...ij->...", stress, filtered_gradient)
    np.testing.assert_allclose(result[0, ..., 0], direct_increment, rtol=2e-8, atol=1e-12)
    np.testing.assert_allclose(result[1, ..., 0], direct_les, rtol=2e-8, atol=1e-12)
    for magnitude, cosine, expected in (
        (factors["deviatoric_stress_magnitude"] * factors["deviatoric_strain_magnitude"],
         factors["cos_twice_principal_angle"], les["horizontal_deviatoric"]),
        (factors["mixed_stress_magnitude"] * factors["mixed_strain_magnitude"],
         factors["cos_mixed_angle"], les["mixed"]),
    ):
        reconstructed = np.where(magnitude == 0, 0., -2 * magnitude * cosine)
        np.testing.assert_allclose(reconstructed, expected, rtol=2e-8, atol=1e-12)
    return result, factors, times


def validate_samples(velocity, gradient, density_log_gradient, kernel, result):
    """Check selected origins against direct displacement sums."""
    matched = matched_kernel(kernel)
    nx, ny = kernel.shape
    max_difference = np.zeros((2, len(COMPONENTS)))
    for origin in ((0, 0), (nx // 4, ny // 2), (nx // 2, ny // 4)):
        increments = increment_moments(
            velocity, gradient, origin, matched, density_log_gradient=density_log_gradient,
            decomposition=True,
        )
        reference_increment = np.array([increments["transfer"]] +
                                       [increments["decomposition"][name] for name in COMPONENTS[1:]])
        shifted_u = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
        shifted_gradient = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))
        mean = np.einsum("xy,xyi->i", kernel, shifted_u)
        tensor = np.einsum("xy,xyi,xyj->ij", kernel, shifted_u, shifted_u)
        stress = tensor - np.outer(mean, mean)
        mean_gradient = np.einsum("xy,xyij->ij", kernel, shifted_gradient)
        parts = les_transfer_decomposition(stress, mean_gradient)
        reference_les = np.array([-np.sum(stress * mean_gradient)] + [parts[name] for name in COMPONENTS[1:]])
        reference = np.stack((reference_increment, reference_les))
        actual = result[:, origin[0], origin[1]]
        np.testing.assert_allclose(actual, reference, rtol=2e-8, atol=1e-12)
        max_difference = np.maximum(max_difference, np.abs(actual - reference))
    return max_difference
