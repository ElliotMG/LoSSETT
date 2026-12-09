"""Unified LoSSETT command-line interface."""

import argparse
from importlib.metadata import PackageNotFoundError, distribution
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import xarray as xr

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from lossett.calc.compute_distances_and_angles import RADIUS_EARTH


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", help="TOML configuration file")
    parser.add_argument("--validate-config", action="store_true",
                        help="check static options without opening input or calculating transfer")
    parser.add_argument("--input", required=True, help="input NetCDF file or Zarr store")
    parser.add_argument("--output-dir", required=True, help="directory for the new output")
    parser.add_argument("--output-format", choices=("netcdf", "zarr"), default="netcdf")
    parser.add_argument("--geometry", choices=("cartesian", "spherical"), required=True)
    parser.add_argument("--fluid", choices=("boussinesq", "anelastic"), required=True)
    parser.add_argument("--atmosphere", choices=("shallow", "deep"), default="shallow")
    parser.add_argument("--base-radius", type=float, default=RADIUS_EARTH, help="base sphere radius in m")
    parser.add_argument("--vertical-coordinate-type", choices=("z", "p", "theta"), required=True)
    parser.add_argument("--vertical-coordinate", required=True, help="input vertical coordinate name")
    parser.add_argument("--vertical-unit", choices=("m", "Pa", "hPa"), help="override vertical coordinate units")
    parser.add_argument("--levels", type=float, nargs="+", required=True, help="output coordinate values")
    parser.add_argument("--stencil", type=float, nargs=3, help="explicit stencil for one output level")
    parser.add_argument("--gravity", type=float, default=9.81, help="gravitational acceleration in m s-2")
    parser.add_argument("--vertical-velocity-type", choices=("w", "omega"), required=True)
    parser.add_argument("--x-coordinate", help="first horizontal coordinate name")
    parser.add_argument("--y-coordinate", help="second horizontal coordinate name")
    parser.add_argument("--u-variable", default="u")
    parser.add_argument("--v-variable", default="v")
    parser.add_argument("--vertical-velocity-variable", help="default w or omega")
    parser.add_argument("--time-coordinate", default="time")
    parser.add_argument("--times", nargs="+", required=True, help="input time indices or exact datetimes")
    parser.add_argument("--time-coord-sel-format", choices=("index", "datetime"), default="index")
    parser.add_argument("--subdomain", type=float, nargs=4, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="output origin bounds in input coordinate units")
    parser.add_argument("--boundary", choices=("periodic", "global-sphere", "limited-area"))
    parser.add_argument("--surface-intersection", choices=("not-implemented", "error", "mask", "truncate"),
                        default="not-implemented")
    parser.add_argument("--horizontal-only", choices=("horizontal-derivatives", "horizontal-velocity"))
    parser.add_argument("--backend", choices=("auto", "harmonic", "fft", "pairwise"), default="auto")
    parser.add_argument("--transfer-type", choices=("increment", "les", "both"), required=True)
    parser.add_argument("--compute-decomposition", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--kernel", choices=("mollifier", "heat", "gaussian"), required=True)
    parser.add_argument("--kernel-relationship", choices=("matched", "same"), default="matched")
    parser.add_argument("--kernel-full-support", action=argparse.BooleanOptionalAction, default=False,
                        help="explicitly use full support for a Gaussian or heat kernel")
    parser.add_argument("--kernel-cutoff-multiplier", type=float,
                        help="clip H's scalar endpoint profile at this multiple of its effective radius")
    parser.add_argument("--increment-position", choices=("endpoint", "midpoint"), default="endpoint")
    scales = parser.add_mutually_exclusive_group(required=True)
    scales.add_argument("--support-radii", type=float, nargs="+", help="nominal support radii in m")
    scales.add_argument("--representative-lengths", type=float, nargs="+",
                        help="representative physical lengths in m")
    parser.add_argument("--scale-reference", choices=("g", "h"), help="kernel described by input scales")
    parser.add_argument("--representative-factor", type=float, default=1.,
                        help="representative length divided by nominal support radius")
    parser.add_argument("--reference-density", type=float, nargs="+",
                        help="one constant or one density per input level, kg m-3")
    parser.add_argument("--density-variable", help="one-dimensional reference density variable in kg m-3")
    parser.add_argument("--reference-pressure", type=float, help="pressure value at reference radius, in input units")
    parser.add_argument("--reference-radius", type=float, help="radius at reference pressure, in m")
    parser.add_argument("--lmax", type=int, help="harmonic bandlimit; default is the grid maximum")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--quadrature-tolerance", type=float,
                        help="maximum kernel-mass error for spherical FFT (default 0.01)")
    parser.add_argument("--prefilter-history", help="description of upstream prefiltering")
    parser.add_argument("--collocation-history", help="description of upstream collocation")
    return parser


def _config_arguments(parser, path):
    try:
        with open(path, "rb") as stream:
            config = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        parser.error(f"cannot read TOML configuration {path}: {error}")
    version = config.pop("config_version", 1)
    if type(version) is not int or version != 1:
        parser.error("config_version must be the integer 1")
    actions = {action.dest: action for action in parser._actions
               if action.dest not in ("help", "config", "validate_config")}
    unknown = config.keys() - actions.keys()
    if unknown:
        parser.error(f"unknown configuration keys: {', '.join(sorted(unknown))}")
    tokens = {}
    for key, value in config.items():
        action = actions[key]
        option = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            if type(value) is not bool:
                parser.error(f"configuration {key} must be a boolean")
            tokens[key] = [option if value else f"--no-{option[2:]}"]
            continue
        is_list = action.nargs is not None
        if is_list and (not isinstance(value, list) or not value
                        or isinstance(action.nargs, int) and len(value) != action.nargs):
            parser.error(f"configuration {key} must be a nonempty array of the required length")
        values = value if is_list else [value]
        for item in values:
            if action.type is float:
                valid = type(item) in (int, float)
            elif action.type is int:
                valid = type(item) is int
            elif key == "times":
                valid = type(item) in (int, str)
            else:
                valid = type(item) is str
            if not valid:
                parser.error(f"invalid value type for configuration {key}")
            if action.choices is not None and item not in action.choices:
                parser.error(f"invalid value for configuration {key}: {item!r}")
        if is_list:
            tokens[key] = [option, *(str(item) for item in values)]
        else:
            tokens[key] = [f"{option}={value}"]
    return tokens


def _parse_arguments(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--config")
    preliminary, _ = bootstrap.parse_known_args(argv)
    parser = _parser()
    if "--help" in argv or "-h" in argv:
        return parser.parse_args(["--help"])
    if preliminary.config is None:
        return parser.parse_args(argv)
    config_tokens = _config_arguments(parser, preliminary.config)
    supplied = {token.split("=", 1)[0] for token in argv if token.startswith("--")}
    overridden = set()
    for action in parser._actions:
        if supplied.intersection(action.option_strings):
            overridden.add(action.dest)
    for alternatives in ({"support_radii", "representative_lengths"}, {"reference_density", "density_variable"}):
        if overridden & alternatives:
            overridden.update(alternatives)
    if "--kernel-full-support" in supplied:
        overridden.add("kernel_cutoff_multiplier")
    if "--kernel-cutoff-multiplier" in supplied:
        overridden.add("kernel_full_support")
    config_argv = [token for key, tokens in config_tokens.items() if key not in overridden for token in tokens]
    return parser.parse_args(config_argv + argv)


def _check_supported(args):
    if args.geometry == "spherical":
        if (args.boundary or "global-sphere") != "global-sphere":
            raise NotImplementedError("spherical backends require global-sphere boundaries")
        if args.backend in ("fft", "pairwise"):
            if args.lmax is not None or args.threads != 1:
                raise ValueError(f"lmax and transform threads are not supported by the spherical {args.backend} backend")
    else:
        if args.backend not in ("auto", "fft"):
            raise NotImplementedError("the unified Cartesian CLI currently supports only the FFT backend")
        if (args.boundary or "periodic") != "periodic":
            raise NotImplementedError("the Cartesian FFT backend requires periodic boundaries")
        if args.atmosphere != "shallow":
            raise NotImplementedError("deep atmosphere is not applicable to the Cartesian FFT backend")
        if args.vertical_coordinate_type not in ("z", "p"):
            raise NotImplementedError("the Cartesian FFT backend requires height or pressure coordinates")
        if args.lmax is not None or args.threads != 1:
            raise ValueError("lmax and transform threads are not supported by the Cartesian FFT backend")
    if args.quadrature_tolerance is not None:
        if args.geometry != "spherical" or args.backend not in ("fft", "pairwise"):
            raise ValueError("quadrature tolerance applies only to spherical FFT or pairwise")
        if not np.isfinite(args.quadrature_tolerance) or args.quadrature_tolerance <= 0:
            raise ValueError("quadrature tolerance must be positive and finite")
    for selected, supported, message in (
        (args.vertical_coordinate_type, ("z", "p"), "theta coordinates"),
        (args.vertical_velocity_type, ("w",), "pressure velocity"),
        (args.surface_intersection, ("not-implemented",), "surface intersection handling"),
        (args.horizontal_only, (None, "horizontal-velocity"), "horizontal-derivative-only diagnostics"),
        (args.increment_position, ("endpoint",), "midpoint increments"),
    ):
        if selected not in supported:
            raise NotImplementedError(f"{message} is not yet implemented in the unified CLI")
    if args.kernel_full_support and args.kernel_cutoff_multiplier is not None:
        raise ValueError("choose either full support or a cutoff multiplier")
    if args.kernel_cutoff_multiplier is not None and (
        not np.isfinite(args.kernel_cutoff_multiplier) or args.kernel_cutoff_multiplier <= 0
    ):
        raise ValueError("kernel cutoff multiplier must be positive and finite")
    if args.kernel == "mollifier" and (args.kernel_full_support or args.kernel_cutoff_multiplier is not None):
        raise ValueError("kernel support options apply only to Gaussian and heat")
    if args.kernel != "mollifier":
        if args.representative_lengths is None:
            raise ValueError("Gaussian and heat kernels require representative lengths, not support radii")
        if args.scale_reference not in (None, "h"):
            raise ValueError("Gaussian and heat representative lengths must describe H")
        if args.geometry == "spherical" and args.backend in ("fft", "pairwise"):
            if not args.kernel_full_support and args.kernel_cutoff_multiplier is None:
                raise ValueError("spherical spatial Gaussian and heat kernels require an explicit support choice")
    if args.base_radius <= 0 or not np.isfinite(args.base_radius):
        raise ValueError("base radius must be positive and finite")
    if args.gravity <= 0 or not np.isfinite(args.gravity):
        raise ValueError("gravity must be positive and finite")
    if args.representative_factor <= 0 or not np.isfinite(args.representative_factor):
        raise ValueError("representative factor must be positive and finite")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    if args.lmax is not None and args.lmax < 2:
        raise ValueError("lmax must be at least 2")
    if args.reference_density is not None and args.density_variable is not None:
        raise ValueError("choose reference-density or density-variable, not both")
    if (args.fluid == "anelastic" or args.vertical_coordinate_type == "p") and (
        args.reference_density is None and args.density_variable is None
    ):
        raise ValueError("reference density is required for anelastic or pressure-coordinate calculations")
    if args.geometry == "spherical" and args.vertical_coordinate_type == "p" and (
        args.reference_pressure is None or args.reference_radius is None
    ):
        raise ValueError("pressure coordinates require --reference-pressure and --reference-radius")
    if args.geometry == "cartesian" and (
        args.reference_pressure is not None or args.reference_radius is not None
    ):
        raise ValueError("reference pressure and radius apply only to spherical pressure coordinates")
    if args.vertical_coordinate_type == "z" and (
        args.reference_pressure is not None or args.reference_radius is not None
    ):
        raise ValueError("reference pressure and radius apply only to pressure coordinates")
    if args.stencil is not None and len(args.levels) != 1:
        raise ValueError("an explicit stencil currently requires exactly one output level")
    if not np.isfinite(args.levels).all() or len(set(args.levels)) != len(args.levels):
        raise ValueError("output levels must be distinct finite values")
    scales = np.asarray(args.support_radii or args.representative_lengths, dtype=float)
    if (not np.isfinite(scales).all() or np.any(scales <= 0)
            or len(np.unique(scales)) != len(scales)):
        raise ValueError("scales must be distinct positive finite values")


def _revision():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return "unknown", "unknown"
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    )
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip(), "dirty" if status.stdout else "clean"


def _density(ds, args, level_name, size):
    if args.density_variable is not None:
        value = ds[args.density_variable]
        if value.dims != (level_name,):
            raise ValueError("density variable must be one-dimensional on the vertical coordinate")
        rho = np.asarray(value.values, dtype=float)
        units = str(value.attrs.get("units", "")).replace(" ", "").lower()
        if units and units not in {"kg/m3", "kgm-3", "kgm^-3", "kgm**-3"}:
            raise ValueError("density variable must be in kg m-3")
    elif args.reference_density is not None:
        rho = np.asarray(args.reference_density, dtype=float)
        if rho.size == 1:
            rho = np.repeat(rho, size)
    else:
        rho = None
    if rho is not None and (rho.shape != (size,) or not np.isfinite(rho).all() or np.any(rho <= 0)):
        raise ValueError("reference density must be positive and have one value or one per input level")
    if rho is None and (args.fluid == "anelastic" or args.vertical_coordinate_type == "p"):
        raise ValueError("reference density is required for anelastic or pressure-coordinate calculations")
    if rho is not None and args.fluid == "boussinesq" and not np.all(rho == rho[0]):
        raise ValueError("Boussinesq reference density must be constant")
    return rho


def _time_indices(ds, args):
    import pandas as pd

    times = ds[args.time_coordinate]
    if times.dims != (args.time_coordinate,) or not np.issubdtype(times.dtype, np.datetime64):
        raise ValueError("time coordinate must be one-dimensional decoded datetime64")
    if np.isnat(times.values).any():
        raise ValueError("time coordinate must not contain NaT")
    result = []
    for selected in args.times:
        if args.time_coord_sel_format == "index":
            index = int(selected)
            if index < 0 or index >= times.size:
                raise ValueError(f"time index out of range: {index}")
        else:
            stamp = pd.Timestamp(selected)
            if pd.isna(stamp):
                raise ValueError("time selection must be a valid datetime")
            if stamp.tz is not None:
                stamp = stamp.tz_convert("UTC").tz_localize(None)
            matches = np.flatnonzero(times.values.astype("datetime64[ns]") == stamp.to_datetime64())
            if len(matches) != 1:
                raise ValueError(f"datetime must match exactly one input time: {selected}")
            index = int(matches[0])
        result.append(index)
    if len(set(result)) != len(result):
        raise ValueError("time selections must be unique")
    return result


def _vertical_reference(ds, args):
    from lossett.calc.group_increments import hydrostatic_radius

    coordinate = ds[args.vertical_coordinate]
    if coordinate.dims != (args.vertical_coordinate,):
        raise ValueError("vertical coordinate must be one-dimensional")
    values = np.asarray(coordinate.values, dtype=float)
    if (values.size < 3 or not np.isfinite(values).all()
            or not (np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0))):
        raise ValueError("vertical coordinate must have at least three finite, strictly monotonic levels")
    declared = str(coordinate.attrs.get("units", "")).strip().lower()
    aliases = {"m": "m", "meter": "m", "metre": "m", "pa": "Pa", "hpa": "hPa",
               "mbar": "hPa", "millibar": "hPa"}
    if declared and declared not in aliases:
        raise ValueError(f"unrecognized vertical coordinate units: {declared}")
    unit = args.vertical_unit or aliases.get(declared)
    if not unit:
        raise ValueError("vertical coordinate units are missing; specify --vertical-unit")
    if declared and aliases[declared] != unit:
        raise ValueError("vertical unit conflicts with input metadata")
    allowed = ("m",) if args.vertical_coordinate_type == "z" else ("Pa", "hPa")
    if unit not in allowed:
        raise ValueError("vertical unit does not match the coordinate type")
    rho = _density(ds, args, args.vertical_coordinate, values.size)
    physical = values * (100. if unit == "hPa" else 1.)
    if args.vertical_coordinate_type == "z":
        if args.reference_pressure is not None or args.reference_radius is not None:
            raise ValueError("reference pressure and radius apply only to pressure coordinates")
        radii = args.base_radius + physical if args.geometry == "spherical" else None
    elif args.geometry == "cartesian":
        if np.any(physical <= 0):
            raise ValueError("pressure coordinate values must be positive")
        radii = None
    else:
        if args.reference_pressure is None or args.reference_radius is None:
            raise ValueError("pressure coordinates require --reference-pressure and --reference-radius")
        matches = np.flatnonzero(values == args.reference_pressure)
        if len(matches) != 1:
            raise ValueError("reference pressure must be an input coordinate value")
        anchor = int(matches[0])
        radii = np.empty_like(physical)
        radii[anchor:] = hydrostatic_radius(physical[anchor:], rho[anchor:], args.gravity, args.reference_radius) \
            if anchor < len(values) - 1 else [args.reference_radius]
        radii[:anchor + 1] = hydrostatic_radius(
            physical[anchor::-1], rho[anchor::-1], args.gravity, args.reference_radius
        )[::-1] if anchor > 0 else [args.reference_radius]
    if radii is not None and np.any(radii <= 0):
        raise ValueError("reference radii must be positive")
    return values, physical, rho, radii, unit


def _stencils(values, args):
    if len(set(args.levels)) != len(args.levels):
        raise ValueError("output levels must be unique")
    result = []
    for level in args.levels:
        matches = np.flatnonzero(values == level)
        if len(matches) != 1:
            raise ValueError(f"output level must match one input coordinate value: {level}")
        middle = int(matches[0])
        if args.stencil is None:
            if middle == 0 or middle == len(values) - 1:
                raise ValueError("output level needs a neighbouring level on each side")
            indices = [middle - 1, middle, middle + 1]
        else:
            indices = []
            for value in args.stencil:
                found = np.flatnonzero(values == value)
                if len(found) != 1:
                    raise ValueError(f"stencil value must match one input level: {value}")
                indices.append(int(found[0]))
            if indices[1] != middle or not (indices[0] < indices[1] < indices[2]):
                raise ValueError("stencil must be in input order with the output level in the middle")
        result.append(indices)
    return result


def _software_metadata():
    try:
        installed = distribution("lossett")
        installed_file = Path(installed.locate_file("lossett/cli.py")).resolve()
        package_version = installed.version if installed_file == Path(__file__).resolve() else "unknown"
    except PackageNotFoundError:
        package_version = "unknown"
    revision, state = _revision()
    return package_version, revision, state


def _velocity_inputs(ds, args, xname, yname):
    vname = args.vertical_velocity_variable or "w"
    dims = (args.time_coordinate, args.vertical_coordinate, xname, yname)
    if len(set(dims)) != 4:
        raise ValueError("time, vertical, and horizontal coordinate names must be distinct")
    arrays = []
    names = (args.u_variable, args.v_variable) if args.horizontal_only == "horizontal-velocity" else (
        args.u_variable, args.v_variable, vname
    )
    for name in names:
        variable = ds[name]
        if set(variable.dims) != set(dims) or variable.ndim != 4:
            raise ValueError(f"{name} must have exactly the selected time, vertical and horizontal dimensions")
        unit = str(variable.attrs.get("units", "")).replace(" ", "").lower()
        if unit and unit not in {"m/s", "ms-1", "ms^-1", "ms**-1", "ms**(-1)", "m.s-1"}:
            raise ValueError(f"{name} must be a velocity in m/s")
        arrays.append(variable.transpose(*dims))
    if args.horizontal_only == "horizontal-velocity":
        arrays.append(xr.zeros_like(arrays[0]))
    return dims, arrays, vname


def _calculate(ds, args):
    backend = args.backend if args.backend in ("fft", "pairwise") else "harmonic"
    if backend == "harmonic":
        import ducc0
        from lossett.calc.harmonic_increment_filter import calculate_increment
        from lossett.calc.harmonic_les_filter import calculate_les
    elif backend == "fft":
        from lossett.calc.spherical_fft_increment_filter import calculate_increment
        from lossett.calc.spherical_fft_les_filter import calculate_les
    else:
        try:
            from lossett.calc.spherical_pairwise_filter import PairwiseMap
        except ModuleNotFoundError as exc:
            if exc.name != "numba":
                raise
            raise ModuleNotFoundError("the spherical pairwise backend requires the acceleration extra") from exc

    xname = args.x_coordinate or "latitude"
    yname = args.y_coordinate or "longitude"
    dims, arrays, vname = _velocity_inputs(ds, args, xname, yname)
    lat, lon = (np.asarray(ds[name].values, dtype=float) for name in (xname, yname))
    if lat.ndim != 1 or lon.ndim != 1 or len(lat) < 3 or len(lon) < 4:
        raise ValueError("horizontal coordinates must be one-dimensional global grids")
    for name, valid in ((xname, {"degrees_north", "degree_north", "degrees_n", "degree_n"}),
                        (yname, {"degrees_east", "degree_east", "degrees_e", "degree_e"})):
        units = str(ds[name].attrs.get("units", "")).strip().lower()
        if units and units not in valid:
            raise ValueError(f"{name} must be in geographic degrees")
    time_indices = _time_indices(ds, args)
    levels, coord, rho, radii, unit = _vertical_reference(ds, args)
    stencils = _stencils(levels, args)
    lmax = (args.lmax if args.lmax is not None else min(len(lat) - 2, (len(lon) - 1) // 2)) \
        if backend == "harmonic" else None
    if backend == "harmonic" and args.lmax is None:
        warnings.warn("using the grid's maximum harmonic bandlimit; convergence is not guaranteed", UserWarning)
    raw_scales = np.asarray(args.support_radii or args.representative_lengths, dtype=float)
    if (not np.isfinite(raw_scales).all() or np.any(raw_scales <= 0)
            or len(np.unique(raw_scales)) != len(raw_scales)):
        raise ValueError("scales must be distinct positive finite values")
    supports = raw_scales if args.support_radii is not None else raw_scales / args.representative_factor
    scale_reference = args.scale_reference or (
        "h" if args.kernel != "mollifier" or args.transfer_type == "les" else "g"
    )
    formulations = ("increment", "les") if args.transfer_type == "both" else (args.transfer_type,)
    components = ("total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed")
    data = np.empty((len(time_indices), len(stencils), len(supports), len(formulations),
                     len(components) if args.compute_decomposition else 1, len(lat), len(lon)), dtype=float)
    masses = np.empty((len(time_indices), len(stencils), len(supports), len(formulations), len(lat), len(lon))) \
        if backend in ("fft", "pairwise") else None
    tolerance = args.quadrature_tolerance if args.quadrature_tolerance is not None else 0.01
    for ti, time_index in enumerate(time_indices):
        for zi, stencil in enumerate(stencils):
            fields = [np.asarray(a.isel({dims[0]: time_index, dims[1]: stencil}).values, dtype=float)
                      for a in arrays]
            centre = stencil[1]
            metric_radius = args.base_radius if args.atmosphere == "shallow" else radii[centre]
            for si, support in enumerate(supports):
                matched = args.kernel_relationship == "matched"
                g_factor = 4 if matched else 2
                scale = support / ((g_factor if scale_reference == "g" else 2) * metric_radius)
                if args.kernel == "mollifier" and not 0 < g_factor * scale < np.pi:
                    raise ValueError("mollifier G support must be smaller than half the sphere circumference")
                spacing = max(np.pi / (len(lat) - 1), 2 * np.pi / len(lon))
                if args.kernel == "mollifier":
                    support_factor = 2 if backend != "harmonic" and "les" in formulations else g_factor
                    if 2 * support_factor * scale / spacing < 10:
                        warnings.warn(
                            f"{'H' if support_factor == 2 and backend != 'harmonic' and 'les' in formulations else 'G'} "
                            "support diameter is below 10 grid spacings; convergence is not guaranteed",
                            UserWarning, stacklevel=2,
                        )
                elif 4 * scale / spacing < 10:
                    warnings.warn("H effective diameter is below 10 grid spacings; convergence is not guaranteed",
                                  UserWarning, stacklevel=2)
                options = dict(coordinate_type="height" if args.vertical_coordinate_type == "z" else "pressure",
                               fluid=args.fluid, atmosphere=args.atmosphere,
                               shallow_radius=args.base_radius if args.atmosphere == "shallow" else None)
                if backend == "harmonic":
                    options.update(lmax=lmax, threads=args.threads, kernel=args.kernel,
                                   cutoff_multiplier=args.kernel_cutoff_multiplier)
                else:
                    options.update(quadrature_tolerance=tolerance, kernel=args.kernel,
                                   cutoff_multiplier=args.kernel_cutoff_multiplier,
                                   full_support=args.kernel_full_support)
                inputs = (np.deg2rad(lat), np.deg2rad(lon), radii[stencil], coord[stencil],
                          None if rho is None else rho[stencil], args.gravity, *fields, scale)
                if backend == "pairwise":
                    pairwise = PairwiseMap(*inputs, kernel_relationship=args.kernel_relationship, **options)
                    result, mass = pairwise.calculate(formulations, decomposition=args.compute_decomposition)
                    data[ti, zi, si] = np.moveaxis(result, -1, 1)
                    masses[ti, zi, si] = mass
                    continue
                for fi, formulation in enumerate(formulations):
                    if formulation == "increment":
                        increment_result = calculate_increment(
                            *inputs, kernel_relationship=args.kernel_relationship, **options
                        )
                        if masses is None:
                            transfer = increment_result
                        else:
                            transfer, masses[ti, zi, si, fi] = increment_result
                    else:
                        les_result = calculate_les(*inputs, **options)
                        transfer = les_result[0]
                        if masses is not None:
                            masses[ti, zi, si, fi] = les_result[1]
                    data[ti, zi, si, fi] = np.moveaxis(
                        transfer[..., :5 if args.compute_decomposition else 1], -1, 0,
                    )
    cast = data.astype(args.output_dtype)
    if not np.isfinite(cast).all():
        raise ArithmeticError("output dtype cannot represent all calculated transfers")
    package_version, revision, state = _software_metadata()
    resolved_config = vars(args).copy()
    resolved_config.pop("validate_config")
    resolved_config.update(
        config=str(Path(args.config).resolve()) if args.config else None,
        input=str(Path(args.input).resolve()), output_dir=str(Path(args.output_dir).resolve()),
        backend=backend, boundary="global-sphere", x_coordinate=xname, y_coordinate=yname,
        vertical_velocity_variable=vname, vertical_unit=unit, lmax=lmax, scale_reference=scale_reference,
        resolved_time_indices=time_indices,
        resolved_stencil_coordinates=[[float(coord[i]) for i in stencil] for stencil in stencils],
        resolved_stencil_coordinate_unit="m" if args.vertical_coordinate_type == "z" else "Pa",
    )
    if backend in ("fft", "pairwise"):
        resolved_config["quadrature_tolerance"] = tolerance
    if args.kernel == "mollifier":
        scale_variables = {
            "g_support_radius": ("scale", supports * (
                2 if args.kernel_relationship == "matched" and scale_reference == "h" else 1)),
            "h_support_radius": ("scale", supports * (
                0.5 if args.kernel_relationship == "matched" and scale_reference == "g" else 1)),
        }
    else:
        metric_radii = np.array([args.base_radius if args.atmosphere == "shallow" else radii[s[1]]
                                 for s in stencils])
        full_support = np.broadcast_to(np.pi * metric_radii[:, None], (len(stencils), len(supports)))
        h_support = (full_support if args.kernel_cutoff_multiplier is None
                     else np.minimum(full_support, supports[None, :] * args.kernel_cutoff_multiplier))
        g_support = np.minimum(full_support, h_support * (2 if args.kernel_relationship == "matched" else 1))
        scale_variables = {
            "g_support_radius": (("level", "scale"), g_support),
            "h_support_radius": (("level", "scale"), h_support),
            "h_effective_radius": ("scale", supports),
        }
    out = xr.Dataset(
        {"transfer": (("time", "level", "scale", "formulation", "component", "latitude", "longitude"), cast),
         "reference_radius": ("level", [radii[s[1]] for s in stencils]),
         "stencil_coordinate": (("level", "stencil"), np.array([coord[s] for s in stencils])),
         **scale_variables,
         "representative_length": ("scale", supports * args.representative_factor)},
        coords={"time": ds[args.time_coordinate].values[time_indices], "level": coord[[s[1] for s in stencils]],
                "scale": supports, "stencil": [0, 1, 2], "formulation": list(formulations),
                "component": list(components if args.compute_decomposition else components[:1]),
                "latitude": lat, "longitude": lon},
        attrs={"Conventions": "CF-1.10", "output_schema": "lossett_unified_transfer_v1",
               "geometry": args.geometry, "fluid": args.fluid,
               "atmosphere": args.atmosphere, "backend": backend, "boundary": "global-sphere",
               "vertical_coordinate_type": args.vertical_coordinate_type, "vertical_coordinate_name": dims[1],
               "vertical_velocity_type": args.vertical_velocity_type, "base_radius_m": args.base_radius,
               "gravity_m_s-2": args.gravity, "kernel": args.kernel, "kernel_relationship": args.kernel_relationship,
               "increment_position": args.increment_position, "scale_reference": scale_reference,
               "scale_input_type": "support_radius" if args.support_radii is not None else "representative_length",
               "representative_length_definition": (
                   "input-reference support radius times representative_factor" if args.kernel == "mollifier"
                   else "H effective radius times representative_factor"),
               "representative_factor": args.representative_factor,
               "vertical_derivatives": "three-point stencil",
               "component_comparison": "increment and LES components are not generally termwise equivalent",
               "surface_intersection": "not checked; not implemented",
               "time_selection_format": args.time_coord_sel_format,
               "input_time_indices": ", ".join(map(str, time_indices)),
               "sign_convention": "positive transfer is downscale", "velocity_source": str(Path(args.input).resolve()),
               "input_history": str(ds.attrs.get("history", "unknown")),
               "horizontal_only": args.horizontal_only or "off",
               "velocity_treatment": ("vertical velocity set to zero; input vertical velocity not read"
                                      if args.horizontal_only == "horizontal-velocity" else "full velocity"),
               "prefilter_history": args.prefilter_history or str(ds.attrs.get("prefilter_history", "unknown")),
               "collocation_history": args.collocation_history or str(ds.attrs.get("collocation_history", "unknown")),
               "software_version": package_version, "software_revision": revision, "software_worktree": state,
               "input_variable_names": ", ".join((args.u_variable, args.v_variable)
                                                  if args.horizontal_only == "horizontal-velocity"
                                                  else (args.u_variable, args.v_variable, vname)),
               "input_horizontal_coordinate_names": ", ".join((xname, yname)),
               "input_vertical_unit": unit,
               "resolved_config": json.dumps(resolved_config, sort_keys=True, allow_nan=False),
               "limitations": (
                   ("nominal compact support before spectral truncation; convergence is not guaranteed"
                    if args.kernel == "mollifier"
                    else "finite-bandwidth representation of the chosen kernel; convergence is not guaranteed")
                   if backend == "harmonic" else
                   "finite grid quadrature and finite-difference derivatives; convergence is not guaranteed")},
    )
    if backend == "harmonic":
        out.attrs.update(lmax=lmax, threads=args.threads, increment_product_analysis_lmax=3 * lmax,
                         les_product_analysis_lmax=2 * lmax, filtered_moment_lmax=lmax,
                         normalization="harmonic response equals one at degree zero",
                         horizontal_derivatives="spherical harmonic", ducc0_version=ducc0.__version__)
    else:
        out.attrs.update(normalization="none", horizontal_derivatives="finite difference",
                         quadrature_tolerance=tolerance)
        if len(formulations) == 1:
            out["kernel_mass"] = (("time", "level", "scale", "latitude", "longitude"), masses[..., 0, :, :])
        else:
            out["kernel_mass"] = (("time", "level", "scale", "formulation", "latitude", "longitude"), masses)
        out.kernel_mass.attrs.update(units="1", long_name="unnormalized kernel quadrature mass",
                                     description="G for increment, H for LES")
    if args.kernel != "mollifier":
        out.attrs["kernel_support"] = "full" if args.kernel_cutoff_multiplier is None else "cutoff"
        if args.kernel_cutoff_multiplier is not None:
            out.attrs["kernel_cutoff_multiplier"] = args.kernel_cutoff_multiplier
    if args.reference_pressure is not None:
        out.attrs["reference_pressure_input_value"] = args.reference_pressure
        out.attrs["reference_radius_at_pressure_m"] = args.reference_radius
    if rho is not None:
        out["reference_density"] = (("level", "stencil"), np.array([rho[s] for s in stencils]))
        out.reference_density.attrs["units"] = "kg m-3"
    out.transfer.attrs["units"] = "m2 s-3"
    out.transfer.attrs["long_name"] = "local kinetic-energy transfer"
    out.level.attrs["units"] = out.stencil_coordinate.attrs["units"] = (
        "m" if args.vertical_coordinate_type == "z" else "Pa"
    )
    out.level.attrs["standard_name"] = "height" if args.vertical_coordinate_type == "z" else "air_pressure"
    out.level.attrs["positive"] = "up" if args.vertical_coordinate_type == "z" else "down"
    for name in ("scale", "reference_radius", "g_support_radius", "h_support_radius", "representative_length"):
        out[name].attrs["units"] = "m"
    if args.kernel != "mollifier":
        out.h_effective_radius.attrs.update(
            units="m", description=("Gaussian 1/e radius" if args.kernel == "gaussian"
                                    else "heat diffusion length, sqrt(4t) times metric radius"),
        )
        for name in ("h_support_radius", "g_support_radius"):
            out[name].attrs["description"] = (
                "Full sphere: half the metric sphere circumference."
                if args.kernel_cutoff_multiplier is None else
                "Nominal cutoff support radius, limited by half the metric sphere circumference."
            )
    out.latitude.attrs["units"] = "degrees_north"
    out.longitude.attrs["units"] = "degrees_east"
    out.latitude.attrs["standard_name"] = "latitude"
    out.longitude.attrs["standard_name"] = "longitude"
    if args.subdomain is not None:
        xmin, xmax, ymin, ymax = args.subdomain
        if not (xmin <= xmax and ymin <= ymax):
            raise ValueError("subdomain bounds must be increasing")
        lat_indices = np.flatnonzero((lat >= xmin) & (lat <= xmax))
        lon_indices = np.flatnonzero((lon >= ymin) & (lon <= ymax))
        if not len(lat_indices) or not len(lon_indices):
            raise ValueError("subdomain selects no output origins")
        out = out.isel(latitude=lat_indices, longitude=lon_indices)
        out.attrs["subdomain"] = ", ".join(str(value) for value in args.subdomain)
    return out


def _calculate_cartesian(ds, args):
    from lossett.calc.cartesian_filter import (
        filter_horizontal, increment_transfer_decomposition, les_transfer_decomposition,
        matched_kernel, mollifier_kernel, noncompact_kernel,
    )

    xname, yname = args.x_coordinate or "x", args.y_coordinate or "y"
    dims, arrays, vname = _velocity_inputs(ds, args, xname, yname)
    coordinates = []
    spacing = []
    for name in (xname, yname):
        coordinate = ds[name]
        values = np.asarray(coordinate.values, dtype=float)
        if coordinate.dims != (name,) or len(values) < 3 or not np.isfinite(values).all():
            raise ValueError(f"{name} must be a finite one-dimensional coordinate with at least three points")
        units = str(coordinate.attrs.get("units", "")).strip().lower()
        if units and units not in {"m", "meter", "meters", "metre", "metres"}:
            raise ValueError(f"{name} must be in metres")
        delta = np.diff(values)
        if delta[0] <= 0 or not np.allclose(delta, delta[0], rtol=1e-8, atol=abs(delta[0]) * 1e-10):
            raise ValueError(f"{name} must be uniformly spaced and increasing")
        coordinates.append(values)
        spacing.append(float(delta[0]))
    x, y = coordinates
    time_indices = _time_indices(ds, args)
    levels, coord, rho, _, unit = _vertical_reference(ds, args)
    stencils = _stencils(levels, args)
    raw_scales = np.asarray(args.support_radii or args.representative_lengths, dtype=float)
    supports = raw_scales if args.support_radii is not None else raw_scales / args.representative_factor
    scale_reference = args.scale_reference or (
        "h" if args.kernel != "mollifier" or args.transfer_type == "les" else "g"
    )
    formulations = ("increment", "les") if args.transfer_type == "both" else (args.transfer_type,)
    components = ("total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed")
    shape = (len(time_indices), len(stencils), len(supports), len(formulations),
             len(components) if args.compute_decomposition else 1, len(x), len(y))
    data = np.empty(shape, dtype=float)
    kernels = []
    for support in supports:
        matched = args.kernel_relationship == "matched"
        h_radius = support / 2 if matched and scale_reference == "g" else support
        if args.kernel == "mollifier":
            g_radius = 2 * h_radius if matched else h_radius
            if g_radius >= min(len(x) * spacing[0], len(y) * spacing[1]) / 2:
                raise ValueError("G support must be smaller than half each periodic domain length")
            if 2 * g_radius / max(spacing) < 10:
                warnings.warn("G support diameter is below 10 grid spacings; convergence is not guaranteed",
                              UserWarning, stacklevel=2)
            h_kernel = mollifier_kernel((len(x), len(y)), spacing, h_radius)
        else:
            if 2 * h_radius / max(spacing) < 10:
                warnings.warn("H effective diameter is below 10 grid spacings; convergence is not guaranteed",
                              UserWarning, stacklevel=2)
            h_kernel = noncompact_kernel((len(x), len(y)), spacing, h_radius, kernel=args.kernel,
                                         cutoff_multiplier=args.kernel_cutoff_multiplier)
        kernels.append((h_kernel, matched_kernel(h_kernel) if matched else h_kernel))
    waves = []
    for n, step in zip((len(x), len(y)), spacing):
        wave = 2 * np.pi * np.fft.fftfreq(n, d=step)
        if n % 2 == 0:
            wave[n // 2] = 0
        waves.append(wave)
    for ti, time_index in enumerate(time_indices):
        for zi, stencil in enumerate(stencils):
            fields = np.stack([
                np.asarray(array.isel({dims[0]: time_index, dims[1]: stencil}).values, dtype=float)
                for array in arrays
            ], axis=-1)
            if not np.isfinite(fields).all():
                raise ValueError("velocity fields must be finite")
            velocity = fields[1]
            transform = np.fft.fft2(velocity, axes=(0, 1))
            gradient = np.empty(velocity.shape + (3,))
            gradient[..., 0] = np.fft.ifft2(1j * waves[0][:, None, None] * transform, axes=(0, 1)).real
            gradient[..., 1] = np.fft.ifft2(1j * waves[1][None, :, None] * transform, axes=(0, 1)).real
            factor = -rho[stencil[1]] * args.gravity if args.vertical_coordinate_type == "p" else 1.
            gradient[..., 2] = np.gradient(fields, coord[stencil], axis=0, edge_order=2)[1] * factor
            density_log_gradient = (np.gradient(np.log(rho[stencil]), coord[stencil], edge_order=2)[1]
                                    * factor if args.fluid == "anelastic" else 0.)
            for si, (h_kernel, g_kernel) in enumerate(kernels):
                for fi, formulation in enumerate(formulations):
                    if formulation == "increment":
                        parts = increment_transfer_decomposition(
                            velocity, gradient, g_kernel, density_log_gradient=density_log_gradient)
                    else:
                        mean = filter_horizontal(velocity, h_kernel)
                        stress = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], h_kernel)
                        stress -= mean[..., :, None] * mean[..., None, :]
                        parts = les_transfer_decomposition(stress, filter_horizontal(gradient, h_kernel))
                    ordered = [parts[name] for name in components[1:]]
                    values = [sum(ordered), *ordered] if args.compute_decomposition else [sum(ordered)]
                    data[ti, zi, si, fi] = np.stack(values)
    cast = data.astype(args.output_dtype)
    if not np.isfinite(cast).all():
        raise ArithmeticError("output dtype cannot represent all calculated transfers")
    package_version, revision, state = _software_metadata()
    resolved = vars(args).copy()
    resolved.pop("validate_config")
    resolved.update(
        config=str(Path(args.config).resolve()) if args.config else None,
        input=str(Path(args.input).resolve()), output_dir=str(Path(args.output_dir).resolve()),
        backend="fft", boundary="periodic", x_coordinate=xname, y_coordinate=yname,
        vertical_velocity_variable=vname, vertical_unit=unit, scale_reference=scale_reference,
        resolved_time_indices=time_indices,
        resolved_stencil_coordinates=[[float(coord[i]) for i in stencil] for stencil in stencils],
        resolved_stencil_coordinate_unit="m" if args.vertical_coordinate_type == "z" else "Pa",
    )
    if args.kernel == "mollifier":
        scale_variables = {
            "g_support_radius": ("scale", supports * (
                2 if args.kernel_relationship == "matched" and scale_reference == "h" else 1)),
            "h_support_radius": ("scale", supports * (
                0.5 if args.kernel_relationship == "matched" and scale_reference == "g" else 1)),
        }
    else:
        full_support = np.full_like(supports, np.hypot(len(x) * spacing[0] / 2, len(y) * spacing[1] / 2))
        h_support = (full_support if args.kernel_cutoff_multiplier is None
                     else np.minimum(full_support, supports * args.kernel_cutoff_multiplier))
        g_support = np.minimum(full_support, h_support * (2 if args.kernel_relationship == "matched" else 1))
        scale_variables = {
            "g_support_radius": ("scale", g_support),
            "h_support_radius": ("scale", h_support),
            "h_effective_radius": ("scale", supports),
        }
    out = xr.Dataset(
        {"transfer": (("time", "level", "scale", "formulation", "component", "x", "y"), cast),
         "stencil_coordinate": (("level", "stencil"), np.array([coord[s] for s in stencils])),
         **scale_variables,
         "representative_length": ("scale", supports * args.representative_factor)},
        coords={"time": ds[args.time_coordinate].values[time_indices], "level": coord[[s[1] for s in stencils]],
                "scale": supports, "stencil": [0, 1, 2], "formulation": list(formulations),
                "component": list(components if args.compute_decomposition else components[:1]), "x": x, "y": y},
        attrs={"Conventions": "CF-1.10", "output_schema": "lossett_unified_transfer_v1",
               "geometry": "cartesian", "fluid": args.fluid, "atmosphere": "shallow",
               "backend": "fft", "boundary": "periodic",
               "vertical_coordinate_type": args.vertical_coordinate_type,
               "vertical_coordinate_name": dims[1], "vertical_velocity_type": args.vertical_velocity_type,
               "gravity_m_s-2": args.gravity, "kernel": args.kernel, "kernel_relationship": args.kernel_relationship,
               "increment_position": args.increment_position, "scale_reference": scale_reference,
               "scale_input_type": "support_radius" if args.support_radii is not None else "representative_length",
               "representative_length_definition": (
                   "input-reference support radius times representative_factor" if args.kernel == "mollifier"
                   else "H effective radius times representative_factor"),
               "representative_factor": args.representative_factor,
               "normalization": "unit discrete mass", "horizontal_derivatives": "periodic FFT; Nyquist derivative zero",
               "vertical_derivatives": "three-point velocity and log-density stencil; pressure uses dp/dz=-rho*g",
               "component_comparison": "increment and LES components are not generally termwise equivalent",
               "surface_intersection": "not checked; not implemented",
               "time_selection_format": args.time_coord_sel_format, "input_time_indices": ", ".join(map(str, time_indices)),
               "sign_convention": "positive transfer is downscale", "velocity_source": str(Path(args.input).resolve()),
               "input_history": str(ds.attrs.get("history", "unknown")),
               "horizontal_only": args.horizontal_only or "off",
               "velocity_treatment": ("vertical velocity set to zero; input vertical velocity not read"
                                      if args.horizontal_only == "horizontal-velocity" else "full velocity"),
               "prefilter_history": args.prefilter_history or str(ds.attrs.get("prefilter_history", "unknown")),
               "collocation_history": args.collocation_history or str(ds.attrs.get("collocation_history", "unknown")),
               "software_version": package_version, "software_revision": revision, "software_worktree": state,
               "input_variable_names": ", ".join((args.u_variable, args.v_variable)
                                                  if args.horizontal_only == "horizontal-velocity"
                                                  else (args.u_variable, args.v_variable, vname)),
               "input_horizontal_coordinate_names": ", ".join((xname, yname)),
               "input_vertical_unit": unit, "resolved_config": json.dumps(resolved, sort_keys=True, allow_nan=False),
               "limitations": "periodic discrete convolution; nonlinear products are not dealiased; convergence is not guaranteed"},
    )
    if args.kernel != "mollifier":
        out.attrs["kernel_support"] = "full" if args.kernel_cutoff_multiplier is None else "cutoff"
        if args.kernel_cutoff_multiplier is not None:
            out.attrs["kernel_cutoff_multiplier"] = args.kernel_cutoff_multiplier
    if rho is not None:
        out["reference_density"] = (("level", "stencil"), np.array([rho[s] for s in stencils]))
        out.reference_density.attrs["units"] = "kg m-3"
    out.transfer.attrs.update(units="m2 s-3", long_name="local kinetic-energy transfer")
    out.level.attrs.update(units="m" if args.vertical_coordinate_type == "z" else "Pa",
                           standard_name="height" if args.vertical_coordinate_type == "z" else "air_pressure",
                           positive="up" if args.vertical_coordinate_type == "z" else "down")
    out.stencil_coordinate.attrs["units"] = out.level.attrs["units"]
    for name in ("scale", "g_support_radius", "h_support_radius", "representative_length", "x", "y"):
        out[name].attrs["units"] = "m"
    if args.kernel != "mollifier":
        out.h_effective_radius.attrs.update(
            units="m", description=("Gaussian 1/e radius" if args.kernel == "gaussian"
                                    else "heat diffusion length, sqrt(4t)"),
        )
        for name in ("h_support_radius", "g_support_radius"):
            out[name].attrs["description"] = (
                "Full periodic domain: half the domain diagonal."
                if args.kernel_cutoff_multiplier is None else
                "Nominal cutoff support radius on the periodic domain, limited by half the domain diagonal."
            )
    if args.subdomain is not None:
        xmin, xmax, ymin, ymax = args.subdomain
        if not (xmin <= xmax and ymin <= ymax):
            raise ValueError("subdomain bounds must be increasing")
        xi = np.flatnonzero((x >= xmin) & (x <= xmax))
        yi = np.flatnonzero((y >= ymin) & (y <= ymax))
        if not len(xi) or not len(yi):
            raise ValueError("subdomain selects no output origins")
        out = out.isel(x=xi, y=yi)
        out.attrs["subdomain"] = ", ".join(str(value) for value in args.subdomain)
    return out


def main(argv=None):
    from lossett.calc.transfer_output import write_transfer_dataset

    args = _parse_arguments(argv)
    _check_supported(args)
    if args.validate_config:
        print("Static option checks passed; input, grid and output paths were not checked.")
        return
    output = Path(args.output_dir) / ("transfer.nc" if args.output_format == "netcdf" else "transfer.zarr")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"output directory does not exist: {output.parent}")
    warnings.warn(
        "vertical derivatives use a three-point stencil and may be sensitive to vertical resolution; "
        "compare independently resolved levels or derivative schemes where possible. "
        "Interpolation cannot recover unresolved vertical structure.",
        UserWarning,
    )
    with (xr.open_zarr(args.input) if str(args.input).endswith(".zarr") else xr.open_dataset(args.input)) as ds:
        result = _calculate(ds, args) if args.geometry == "spherical" else _calculate_cartesian(ds, args)
    write_transfer_dataset(result, output)


if __name__ == "__main__":
    main()
