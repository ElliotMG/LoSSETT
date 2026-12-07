# LoSSETT (Local Scale-to-Scale Energy Transfer Tool)

LoSSETT (the Local Scale-to-Scale Energy Transfer Tool) is a Python package for calculating local energy transfer across specified length scales. The kinetic energy transfer from scales larger than $\ell$ to scales smaller than $\ell$ is derived in [Duchon & Robert (2000)](https://iopscience.iop.org/article/10.1088/0951-7715/13/1/312) to be:

$$\mathcal{D}_{\ell} := \frac{1}{4} \int \nabla G _\ell(\mathbf{r}) \cdot \delta \mathbf{u} |\delta \mathbf{u}|^2 \mathrm{d}^d \mathbf{r}.$$

Here $\delta \mathbf{u} := \mathbf{u}(\mathbf{x}+\mathbf{r}) - \mathbf{u}(\mathbf{x})$ is a velocity increment, and $G _\ell(\mathbf{r})$ is a filter kernel with characteristic length scale $\ell$. Similar expressions may be derived for the inter-scale transfer of any quadratic scalar (e.g. buoyancy variance, moisture variance).

With thanks to Valerio Lembo (ISAC-CNR) for sharing some of the original MATLAB code developed with colleagues at CNRS ([Kuzzay et al. 2015](https://pubs.aip.org/aip/pof/article-abstract/27/7/075105/103779), [Faranda et al. 2018](https://journals.ametsoc.org/view/journals/atsc/75/7/jas-d-17-0114.1.xml)). Development work funded as part of the UPSCALE project at the University of Reading funded by the Met Office.

Note that this code is currently a work-in-progress.


> **Notice:** the previous functionality that was in `lossett_control` and `lossett_plotting` is now available in the new repo **[LoSSETT_ANCIL](https://github.com/ElliotMG/LoSSETT_ANCIL)**. This repository is now only focused on the core computation.

---


## Repository Structure

Within `src`:

* `lossett/calc` contains the core computational routines for calculating inter-scale energy transfers.
* `lossett/filtering` contains utilities for filtering and integration.

## Prerequisites
Current distribution of python (Python 3) - built with `xarray` and `numpy`. See `pyproject.toml` for full list of requirements.

## Choosing a workflow

The spherical implementations have different interfaces and output schemas.
They should not be treated as interchangeable command-line backends:

| Workflow | Interface and output | Status |
| --- | --- | --- |
| [Unified CLI](docs/cli.md) | `lossett` or `python -m lossett.cli`, with CLI options or a TOML configuration. | Spherical harmonic, FFT and pairwise, and periodic Cartesian FFT workflows; some options are not yet connected. |
| [Group increments](docs/spherical.md#single-shell-zarr-workflow) | `python -m lossett.calc.compute_group_increments` writes shell and vertical-reconstruction Zarr stores. | Pairwise reference; expensive at large grids. |
| [Group LES](docs/spherical.md#reference-so3-increment-calculation) | `python -m lossett.calc.compute_group_les` writes LES transfer, components and orientation factors. | Separate all-pairs reference workflow, not an increment backend. |
| [Harmonic increment and LES](docs/harmonic.md) | Packaged numerical functions and a three-pressure-level CLI; experimental scripts also benchmark paired maps. | Requires the `harmonic` extra; numerical convergence must be checked. |
| [Paired-map output](docs/spherical.md#paired-compact-transfer-output) | `paired_transfer_dataset` packages already computed maps; `write_transfer_dataset` writes NetCDF or Zarr. | Output API only; it does not calculate the fields or infer missing provenance. |
| [Appendable output](docs/spherical.md#twelve-hour-appendable-transfer-pilot) | `create_paired_block` and `append_paired_block` write a multi-record NetCDF file. | Pilot schema with explicit completion flags and cooperative writer locking. |

The reference and harmonic calculations differ in numerical operators and
resolution requirements. The unified interface does not yet connect every
backend. See the individual sections for input conventions and limitations.
The [ERA5 tutorial](docs/era5-tutorial.md) demonstrates the unified CLI on a
public pressure-level snapshot.

## Core functionality

- **Cartesian filtering:** periodic horizontal filtering, velocity increments,
  matched increment and LES decompositions, and LES orientation factors.
  See [Cartesian workflows](docs/cartesian.md).
- **Spherical reference calculations:** group-filtered velocity and tensor
  fields, increment and LES transfers, three-level vertical reconstruction,
  and optional decompositions. See [spherical workflows](docs/spherical.md).
- **Output:** the paired-map API writes NetCDF or Zarr; an appendable NetCDF
  block writer is available as a pilot. See [output documentation](docs/spherical.md#paired-compact-transfer-output).

Spherical workflows use eastward, northward and physical radial velocities.
The reference pairwise workflows require global pole-inclusive grids and can
be expensive. The spherical-harmonic implementation is currently experimental;
its validation, numerical limits and benchmark scripts are documented in
[benchmarks and experiments](docs/benchmarks.md). Sampling and kernel-mass
checks do not by themselves guarantee accuracy.

## Installation

As a user: activate a suitable environment then pip install:

```bash
pip install  git+https://github.com/ElliotMG/LoSSETT.git
```

As a developer: fork then clone the repository (please create a branch before making any changes!), activate a suitable Python environment, navigate to your LoSSETT directory and

```bash
pip install -e .
```

This will install as the user installation but using the editable cloned code. Please commit code improvements and discuss merging with the master branch with Elliot McKinnon-Gray, Dan Shipley, and other users.

Alternatively:
1. Install poetry [https://github.com/python-poetry/poetry], `pip install poetry`.
2. Clone the repository & install using `poetry`:
   ```bash
   git clone git@github.com:ElliotMG/LoSSETT.git
   cd LoSSETT
   poetry install
   ```
