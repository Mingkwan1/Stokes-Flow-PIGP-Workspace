# Physics-informed Gaussian processes for Stokes flow

![Unsteady Stokes flow in a sinusoidal channel](note/resources/evolution_maps.gif)

*Unsteady case, started from rest. Rows: PIGP, FEM reference, absolute error, relative error.*

Infers Stokes velocity fields and pressure field via Gaussian process regression. The kernels are built so that the momentum equation, incompressibility and periodicity enter as training data. Three independent cases:

| Case | Folder | Domain |
|---|---|---|
| Steady 2D | `sharded_stokes_flow_2d` | Sinusoidal or straight channel |
| Steady 3D | `sharded_stokes_flow_3d` | Sinusoidal or straight pipe |
| Unsteady 2D | `sharded_unsteady_stokes_flow_2d` (currently not built) | Same channel, started from rest |

"Sharded" means the code is split into modules. It runs on a single device, not across several GPUs.

Each folder is self-contained. File names repeat between folders, so do not merge them.

## Table of contents

- [Quickstart](#quickstart)
- [Problem setup](#problem-setup)
- [Requirements](#requirements)
  - [Software](#software)
  - [Memory for optimization](#memory-for-optimization)
- [Running on a cluster](#running-on-a-cluster)
- [Files](#files)
  - [Training points](#training-points)
  - [Settings edited in the files](#settings-edited-in-the-files)
- [Arguments](#arguments)
  - [Hyperparameter files](#hyperparameter-files)
- [Reproducing the outputs](#reproducing-the-outputs)
  - [Commands and expected errors](#commands-and-expected-errors)
  - [Output folders](#output-folders)
  - [Where each file comes from](#where-each-file-comes-from)
- [Known limitations](#known-limitations)
- [References](#references)
- [License](#license)

## Quickstart

Run from the repository root.

```bash
uv sync

# Check the installation with stored hyperparameters (no optimization)
uv run python src/workspace/sharded_stokes_flow_2d/main.py --mode load --hyper_path reference/theta_2d.json

# Optimize, then predict and plot
uv run python src/workspace/sharded_stokes_flow_2d/main.py
uv run python src/workspace/sharded_stokes_flow_3d/main.py --n_iter 2500
uv run python src/workspace/sharded_unsteady_stokes_flow_2d/main.py --n_iter 2500
```

Results are written to `output/` inside the folder of the case.

## Problem setup

Unsteady form (the steady cases drop the time derivative):

```
du/dt + grad p - eta lap u = f,    div u = 0,    f = (F, 0)
u = 0 on the wall,   u and p periodic in x,   u = 0 at t = 0
width(x) = W + 2 a sin(2 pi x / L)
```

| Symbol | Value | Meaning |
|---|---|---|
| `L`, `W`, `a` | 2.5, 1.0, 0.2 | Length, mean width (diameter in 3D), wall amplitude |
| `F`, `eta` | 12, 1 | Body force, viscosity |
| `ϵ` | 1e-6 | Added to the diagonal of K (`k_matrix.py`) |
| `T_MAX`, `N_T` | 0.32, 10 | End time, training time levels (unsteady) |
| `DT` | 0.0008 | FEM time step (unsteady) |

## Requirements

### Software

Managed with [uv](https://docs.astral.sh/uv/). `uv sync` installs everything listed in `pyproject.toml`.

| Package | Required | Tested |
|---|---|---|
| Python | >= 3.14 | 3.13 |
| jax | >= 0.11.0 | 0.12.1 |
| jaxopt | >= 0.8.5 | 0.8.5 |
| optax | >= 0.2.8 | 0.2.9 |
| scikit-fem | >= 12.0.2 | 12.0.2 |
| matplotlib | >= 3.9.4 | 3.11.2 |

- "Tested" is the environment used for the reference errors below.
- `pyproject.toml` requests CUDA 12 support for JAX on Linux only. On other systems JAX runs on the CPU.
- mp4 output (unsteady) needs `ffmpeg` on the path, or `uv add imageio-ffmpeg`. Without it only the gif files are written.

### Memory for optimization

All cases use float64. The working memory is what XLA reports for one compiled evaluation on CPU, and the GPU value can differ.

| Case | Rows in K | Size of K | Optimizer | Working memory per step | Suggested device memory |
|---|---|---|---|---|---|
| Steady 2D | 1,180 | 0.01 GB | Nelder-Mead (no gradient) | 0.03 GB | Any, CPU is enough |
| Steady 3D | 5,080 | 0.21 GB | Adam | 6.0 GB | 12 GB |
| Unsteady 2D | 7,580 | 0.46 GB | Adam | 11.3 GB | 16 GB minimum, 24 GB preferred |

- Memory grows as N^2 and time as N^3, where N is the number of rows in K.
- `--mode load` needs no gradient: about 1 GB in 3D and 1.1 GB in the unsteady case to evaluate the NLL. The posterior needs additional memory.
- JAX reserves most of the GPU memory at startup. On a shared GPU set `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Running on a cluster

Job script for the unsteady case on a system with the PJM scheduler. Replace `<group>` and `<user>`.

```sh
#!/bin/sh
#PJM -L rscgrp=share-short
#PJM -L gpu=1
#PJM -L elapse=1:00:00
#PJM -g <group>
#PJM -j
#PJM -o logs/%n.%j.out

export PATH="/work/<group>/<user>/local/bin:$PATH"
export UV_CACHE_DIR="/work/<group>/<user>/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/work/<group>/<user>/.local/share/uv/python"
export UV_TOOL_DIR="/work/<group>/<user>/.local/share/uv/tools"
export MPLCONFIGDIR=/tmp/mpl_$PJM_JOBID
mkdir -p "$MPLCONFIGDIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_TOOL_DIR"

nvidia-smi

cd /work/<group>/<user>/Stokes-Flow-PIGP-Workspace/src/workspace/sharded_unsteady_stokes_flow_2d
uv run python main.py --n_iter 2500
```

```bash
mkdir -p logs
pjsub unsteady_2d.sh
```

For the other cases, change the folder in the `cd` line.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point: arguments, run order, timing, output folder |
| `data_prep.py` | Geometry, physical constants, training points and targets `y` |
| `kernel_functions.py` | RBF kernel and its derivatives, one function per block of K |
| `k_matrix.py` | Assembles K. `no_cross` switches off the u1-u2, u-p (and u3) cross kernels |
| `optimizer.py` | Negative log marginal likelihood (NLL), optimizer, grid search, starting theta |
| `posterior.py` | Posterior mean and standard deviation at the test points |
| `plotting.py` | Figures and movies, calls the FEM reference |
| `diagnostic.py` | Checks of K (with `-v`), error metrics, `report.json` |
| `fem_stokes.py` (2D, unsteady), `fem_stokes_axi.py` (3D) | Reference solution with scikit-fem, P2/P1 elements |

Only the upper triangle of K is filled. Code that uses K mirrors it first.

### Training points

| Data | Steady 2D | Steady 3D | Unsteady 2D |
|---|---|---|---|
| Wall velocity | 62 | 392 | 40 per level |
| Initial velocity | - | - | 240 at t = 0 |
| Periodicity (u, p) | 15 | 220 | 10 per level |
| Momentum and continuity | 337 | 756 | 200 per level |

Each point gives one row of K per scalar equation or velocity component.

### Settings edited in the files

| Setting | File | Case |
|---|---|---|
| `ADAM_LR` | `optimizer.py` | 3D, unsteady. The 3D reference run used 1e-3 |
| `n_interior`, `N_T`, `T_MAX` | `data_prep.py` | Unsteady |
| `T_END_TEST`, `DT_TEST` | `posterior.py` | Unsteady. Keep `T_END_TEST <= T_MAX` |
| `SNAP_TIMES`, `FPS` | `plotting.py` | Unsteady. Times must be multiples of `DT` |

## Arguments

| Argument | Cases | Default | Description |
|---|---|---|---|
| `--mode` | all | `single` | `single`: optimize from the built-in start. `grid`: optimize from every point of a 96-point grid. `load`: skip optimization |
| `--hyper_path` | all | none | JSON file with theta. Required by `--mode load` |
| `--shape` | all | `sinusoidal` | `sinusoidal`, or `pipe` for straight walls |
| `--dim` | all | 2 or 3 | Fixed by the case |
| `--nm_iter` | 2D | 500 | Nelder-Mead iterations |
| `--n_iter` | 3D, unsteady | 100 | Adam iterations. Use about 2500 at a learning rate of 1e-3 |
| `--params` | 3D, unsteady | `axisym`, `indep` | Free hyperparameters, see below |
| `--interior` | 3D | `rings` | Interior layout: `rings`, `halton` or `grid` |
| `--sparse` | 2D, 3D | off | Replace the wall data with noise-free reference velocities inside the domain. 2D: flag, 40 points. 3D: optional count, 200 if omitted |
| `-v`, `--verbose` | all | off | Print and plot diagnostics of K. Slow for large N |

`--params`:

| Value | Free parameters | Use |
|---|---|---|
| `full` | 40 | Also requires removing the `no_cross` calls in `k_matrix.py` and `posterior.py` |
| `indep` | 16 (12 effective in the unsteady case) | Independent kernels for each velocity and p |
| `axisym` | 9 | 3D only. It sets ly = lz, which is wrong when the third coordinate is time |

### Hyperparameter files

theta is a flat JSON list of natural logarithms, `gamma` followed by the length scales of each block.

| Case | Length | Order of blocks |
|---|---|---|
| 2D | 18 | u1u1, u1u2, u2u2, u1p, u2p, pp (gamma, lx, ly) |
| 3D | 40 | u1u1, u1u2, u1u3, u2u2, u2u3, u3u3, u1p, u2p, u3p, pp (gamma, lx, ly, lz) |
| Unsteady | 40 | As 3D, with lt in place of lz. The u3 blocks are unused |

## Reproducing the outputs

### Commands and expected errors

Errors are relative L2 against the FEM reference, on 2,500 test points (21 times in the unsteady case).

| Case | Command (after `main.py`) | u_x | u_y | u_z |
|---|---|---|---|---|
| 2D | none (500 Nelder-Mead iterations) | 0.74% | 5.8% | - |
| 2D | `--mode load --hyper_path reference/theta_2d.json` | 0.74% | 5.8% | - |
| 3D | `--mode load --hyper_path reference/theta_3d.json` | 0.32% | 3.2% | 3.1% |
| Unsteady | `--mode load --hyper_path reference/theta_unsteady_2d.json` | 0.58% | 5.8% | - |

3D errors are for u_x and u_y on the plane z = 0 and u_z on the plane y = 0.

Origin of the reference hyperparameters:

- `theta_2d.json`: the default 2D run.
- `theta_3d.json`: 2,500 Adam iterations at 1e-3, with an earlier layout of evenly spaced interior sections. Not re-optimized for the current layout.
- `theta_unsteady_2d.json`: a short optimization with 110 interior points per level. Not re-optimized at 200.

### Output folders

```
2D        <date>_N_train<N>_<shape>_<mode>_<nm_iter>[_sparse]
3D        <date>_N_train<N>_<shape>_<mode>_<params>_<interior>_<n_iter>[_sparse<n>]
Unsteady  <date>_<shape>_<mode>_<params>_iter<n_iter>_dt<T_MAX/N_T>_N_train<N>_nosparse
```

A second run with the same settings on the same day overwrites the first.

### Where each file comes from

| Output | Cases | Produced by |
|---|---|---|
| `hyper_nm.json` / `hyper_adam.json` | 2D / 3D, unsteady | `--mode single` |
| `loss_history.json` | 3D, unsteady | `--mode single` or `grid` |
| `loss_history.png` | all | `--mode single` (3D and unsteady: also `grid`) |
| `grid_search_results.json` | all | `--mode grid` |
| `report.json` | all | Every run: NLL, theta, errors, timings |
| `profiles.png` | 2D, unsteady | Every run. Unsteady: last snapshot time |
| `profiles_xy.png`, `profiles_xz.png` | 3D | Every run |
| `plots/u_*_vs_fem_*.png`, `plots/combined_fem_*.png` | all | Every run: PIGP, FEM, absolute and relative error |
| `plots/centerline_error_vs_t.png` | Unsteady | Every run |
| `plots/uncertainty_vs_t.png` | Unsteady | Every run |
| `plots/evolution_u_x.png`, `plots/evolution_u_y.png` | Unsteady | Every run, at `SNAP_TIMES` |
| `plots/evolution_profiles.png` | Unsteady | Every run, at `SNAP_TIMES` |
| `plots/evolution_maps.gif`, `.mp4` | Unsteady | Every run, one frame per test time |
| `plots/evolution_profiles.gif`, `.mp4` | Unsteady | Every run, one frame per test time |
| `K_check_*.png` | 3D, unsteady | `-v` |

FEM solutions are cached as `output/fem_*.npz` and recomputed when the geometry, forcing or sample points change. Delete them after editing the solver or its mesh.

## Known limitations

- A lower NLL does not guarantee a lower error. In 3D, long optimization increased the error. Check `report.json` as well as the loss.
- A regular interior grid can lead the optimizer to a wrong flow with a good NLL. Use `rings` in 3D and the scattered points in the unsteady case.
- The unsteady posterior standard deviation is too small, by up to about 10 times at early times.
- The unsteady prediction degrades quickly beyond `T_MAX`.
- `jaxopt` is no longer maintained or developed. Pin its version.
- The 2D `report.json` always records `maxiter` as 500, whatever `--nm_iter` is.

## References

1. J. J. Molina, K. Ogawa, T. Taniguchi, "Stokesian processes: inferring Stokes flows using physics-informed Gaussian processes", Mach. Learn.: Sci. Technol. 4, 045013 (2023).
2. D. Fujita, "Physics-Informed Gaussian Process Regression for Three-Dimensional Stokes Flow Field Inference under Observational Noise", thesis, Soft Matter Engineering Lab., Department of Chemical Engineering (2026). The unsteady case follows Chapter 7.

## License

Free to use, modify and redistribute for research or personal projects, but not to train generative AI models. See [LICENSE](LICENSE).

This is a source-available license, not an OSI-approved open source license, because it restricts a field of use. Dependencies keep their own licenses.