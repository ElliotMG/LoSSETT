"""Cartesian fixed-field horizontal and manufactured vertical refinement."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from benchmarks.cartesian_common import (
    COMPONENTS, ROOT, calculate, manufactured_field, provenance, validate_samples, verify_sources,
)
from lossett.calc.cartesian_filter import mollifier_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grids", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--vertical-steps", type=float, nargs="+", default=[0.4, 0.2, 0.1, 0.05])
    parser.add_argument("--support", type=float, default=1.2)
    args = parser.parse_args()
    grids, steps = args.grids, args.vertical_steps
    if (len(grids) < 2 or any(n < 8 for n in grids)
            or any(b <= a or b % a for a, b in zip(grids, grids[1:]))
            or len(steps) < 2 or any(not np.isfinite(s) or s <= 0 for s in steps)
            or any(b >= a for a, b in zip(steps, steps[1:]))
            or not np.isfinite(args.support) or not 0 < args.support < np.pi):
        parser.error("grids must be increasing nested sizes; steps decreasing and positive; support in (0, pi)")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT / "benchmarks/cartesian_common.py",
               ROOT / "src/lossett/calc/cartesian_filter.py", ROOT / "src/lossett/calc/transfer_orientation.py",
               ROOT / "experiments/cartesian/monc_discretization_checks.py"]
    environment = provenance(sources)
    density_log_gradient = -0.2
    grid_fields, grid_records = [], []
    for n in grids:
        start = time.perf_counter()
        kernel = mollifier_kernel((n, n), (2 * np.pi / n,) * 2, args.support)
        velocity, gradient = manufactured_field(n)
        result, _, stages = calculate(velocity, gradient, density_log_gradient, kernel)
        sample_difference = validate_samples(velocity, gradient, density_log_gradient, kernel, result)
        grid_fields.append(result)
        grid_records.append({"n": n, "stages": stages, "elapsed_with_validation_seconds": time.perf_counter() - start,
                             "sampled_direct_max_abs_difference": sample_difference.tolist()})
    finest = grid_fields[-1]
    for n, result, record in zip(grids, grid_fields, grid_records):
        stride = grids[-1] // n
        difference = result - finest[:, ::stride, ::stride]
        record["max_abs_difference_from_finest_grid"] = np.max(np.abs(difference), axis=(1, 2)).tolist()

    n = grids[-1]
    velocity, exact_gradient = manufactured_field(n)
    kernel = mollifier_kernel((n, n), (2 * np.pi / n,) * 2, args.support)
    exact, _, _ = calculate(velocity, exact_gradient, density_log_gradient, kernel)
    vertical_fields, vertical_records = [], []
    previous_error = previous_step = None
    for step in steps:
        sampled_velocity, gradient = manufactured_field(n, step)
        np.testing.assert_array_equal(sampled_velocity, velocity)
        result, _, stages = calculate(velocity, gradient, density_log_gradient, kernel)
        difference = np.max(np.abs(result - exact), axis=(1, 2))
        total_error = difference[:, 0]
        order = None if previous_error is None else [
            float(np.log(previous / current) / np.log(previous_step / step))
            if previous > 0 and current > 0 else None
            for previous, current in zip(previous_error, total_error)]
        vertical_records.append({"step": step, "max_abs_error": difference.tolist(),
                                 "total_error_order": order, "stages": stages})
        vertical_fields.append(result)
        previous_error, previous_step = total_error, step
    with (output / "fields.npz").open("xb") as stream:
        np.savez_compressed(stream, **{f"grid_{n}": values for n, values in zip(grids, grid_fields)},
                            vertical=np.stack(vertical_fields), exact_vertical=exact)
    verify_sources(environment["source_sha256"])
    summary = {
        **environment,
        "domain": "[0, 2pi) x [0, 2pi), periodic; nondimensional",
        "support": args.support, "density_log_gradient": density_log_gradient,
        "components": list(COMPONENTS), "formulations": ["increment", "les"],
        "horizontal": grid_records, "vertical": vertical_records,
        "note": "All grids sample the same continuous field and H support. The finest discrete grid is a "
                "comparison reference, not an exact horizontal solution. Vertical stencils sample a cubic "
                "continuous field; the reference uses its analytic derivative. The density gradient is prescribed. "
                "Horizontal and vertical experiments are nondimensional and do not establish MONC accuracy.",
    }
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified and wrote {output}", flush=True)


if __name__ == "__main__":
    main()
