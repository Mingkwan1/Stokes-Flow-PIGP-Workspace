"""
data_prep.py — training, test and held-out point sets for the PIGP pipeline.

dim = 3: pipe along x, radius(x) = width(x) / 2               (Fujita / our 3D setup)
dim = 2: channel along x, walls at y = ±width(x) / 2         (Molina et al. 2023 point counts)
         "cylinder" in 2D = straight channel (plane Poiseuille)

Training point counts
    3D: wall 24 rings x 16, inlet disk 24 x 16 (polar grid), interior 750 random
    2D: wall 62 per wall (124), inlet line 15, interior grid 20 x 17 = 340

Standalone:
    uv run python data_prep.py --shape cylinder
    uv run python data_prep.py --shape sinusoidal --dim 2 --verbose
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import jax.random as jrd
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

DIMS = (2, 3)


class DataPrep:
    _BUILDERS = {"cylinder": "_build_cylinder", "sinusoidal": "_build_sinusoidal"}
    _AMPLITUDE = {"cylinder": 0.0, "sinusoidal": 0.2}

    def __init__(self, shape: str, dim: int = 3, verbose: bool = False, **shape_params):
        if shape not in self._BUILDERS:
            raise ValueError(f"Unknown shape {shape!r}. Choose from {tuple(self._BUILDERS)}.")
        if dim not in DIMS:
            raise ValueError(f"dim must be one of {DIMS}, got {dim!r}.")
        self.shape = shape
        self.dim = dim
        self.verbose = verbose
        self.shape_params = shape_params
        self.points: dict[str, jnp.ndarray] = {}

        # geometry and fluid
        self.η = 1.0
        self.L = 2.5
        self.avg_width = 1.0
        self.a = self._AMPLITUDE[shape]          # wall amplitude
        self.R0 = self.avg_width / 2
        self.ΔP = -30.0
        self.FBODY = -self.ΔP / self.L * jnp.eye(dim)[0]   # body force along x

        # training points
        if dim == 3:
            self.NX_WALL, self.NT_WALL = 24, 16      # rings along x, points per ring
            self.NR_DISK, self.NT_DISK = 24, 16      # inlet disk: radii, half-turn angles
            self.DISK_MARGIN = 0.99
            self.N_F = 750                           # random interior points
            self.F_MARGIN = 0.99
        else:
            self.NX_WALL = 62                        # points per wall
            self.N_PERIODIC = 15                     # inlet line, spans the full width
            self.DISK_MARGIN = 1.0
            self.N_F, self.N_COLS = 340, 20          # interior grid
            self.F_MARGIN = 0.99                     # grid stays inside 0.99 of the half-width
        self.SEED = 42

        # test and held-out points (diagnostics, not training)
        self.NX_TEST, self.NR_TEST = 61, 41          # plane grid: along x, across
        self.TEST_MARGIN = 0.98
        self.N_PROFILE = 101
        self.X_PROFILE = self.L / 2
        self.N_TEST_VOL = 4000
        self.N_CHECK_IN = 500
        self.N_CHECK_WALL = 300

    # ------------------------------------------------------------------ #
    # Pipeline
    # ------------------------------------------------------------------ #
    def run(self) -> dict[str, jnp.ndarray]:
        builder = getattr(self, self._BUILDERS[self.shape])
        self.points = builder(**self.shape_params)
        if self.verbose:
            self.summary()
            self.plot_interactive()
            self.plot()
        return self.points

    def summary(self) -> None:
        print(f"[DataPrep] shape = {self.shape}   dim = {self.dim}   a = {self.a}")
        for name, pts in self.points.items():
            print(f"[DataPrep]   {name:<12s} {tuple(pts.shape)}  {pts.dtype}")

    # ------------------------------------------------------------------ #
    # Geometry
    # ------------------------------------------------------------------ #
    def width(self, x):
        return self.avg_width + 2 * self.a * jnp.sin(2 * jnp.pi * x / self.L)

    def radius(self, x):
        return self.width(x) / 2

    # ------------------------------------------------------------------ #
    # Training points
    # ------------------------------------------------------------------ #
    def wall_points(self):
        if self.dim == 2:
            x = jnp.linspace(0.0, self.L, self.NX_WALL)
            r = self.radius(x)
            return jnp.concatenate([jnp.stack([x, r], axis=-1), jnp.stack([x, -r], axis=-1)])
        x, t = jnp.meshgrid(jnp.linspace(0.0, self.L, self.NX_WALL),
                            jnp.linspace(0.0, 2 * jnp.pi, self.NT_WALL, endpoint=False),
                            indexing="ij")
        r = self.radius(x)
        return jnp.stack([x, r * jnp.cos(t), r * jnp.sin(t)], axis=-1).reshape(-1, 3)

    def inlet_points(self):
        """Periodic-condition points at x = 0; partners at x = L come from the shift operator."""
        h = self.DISK_MARGIN * self.R0
        if self.dim == 2:
            y = jnp.linspace(-h, h, self.N_PERIODIC)
            return jnp.stack([jnp.zeros_like(y), y], axis=-1)
        r, t = jnp.meshgrid(jnp.linspace(-h, h, self.NR_DISK),
                            jnp.linspace(0.0, jnp.pi, self.NT_DISK, endpoint=False),
                            indexing="ij")
        return jnp.stack([jnp.zeros_like(r), r * jnp.cos(t), r * jnp.sin(t)], axis=-1).reshape(-1, 3)

    def interior_grid(self):
        """2D: N_COLS columns in x, rows across the width, first N_F points (Molina et al. 2023)."""
        n_rows = int(np.ceil(self.N_F / self.N_COLS))
        x_c = (jnp.arange(self.N_COLS) + 0.5) / self.N_COLS * self.L
        e = ((jnp.arange(n_rows) + 0.5) / n_rows - 0.5) * self.F_MARGIN
        X, E = jnp.meshgrid(x_c, e, indexing="ij")
        x = X.ravel()[:self.N_F]
        return jnp.stack([x, E.ravel()[:self.N_F] * self.width(x)], axis=-1)

    def sample_interior(self, n, key, margin):
        """n random points inside: x uniform; 3D uniform over each cross-section disk,
        2D uniform across the width."""
        kx, kr, kt = jrd.split(key, 3)
        x = jrd.uniform(kx, (n,), minval=0.0, maxval=self.L)
        if self.dim == 2:
            y = margin * self.radius(x) * jrd.uniform(kr, (n,), minval=-1.0, maxval=1.0)
            return jnp.stack([x, y], axis=-1)
        r = margin * self.radius(x) * jnp.sqrt(jrd.uniform(kr, (n,)))
        t = jrd.uniform(kt, (n,), minval=0.0, maxval=2 * jnp.pi)
        return jnp.stack([x, r * jnp.cos(t), r * jnp.sin(t)], axis=-1)

    def _build(self) -> dict[str, jnp.ndarray]:
        R_wall = self.wall_points()
        R_disk = self.inlet_points()
        if self.dim == 2:
            R_f = self.interior_grid()
        else:
            R_f = self.sample_interior(self.N_F, jrd.PRNGKey(self.SEED), self.F_MARGIN)
        return {"R_wall": R_wall, "R_dSu": R_disk, "R_sp": R_disk, "R_f": R_f, "R_s": R_f}

    def _build_cylinder(self, **params) -> dict[str, jnp.ndarray]:
        return self._build()

    def _build_sinusoidal(self, **params) -> dict[str, jnp.ndarray]:
        return self._build()

    # ------------------------------------------------------------------ #
    # Test and held-out points
    # ------------------------------------------------------------------ #
    def plane_grid(self, axis: int = 1):
        """Grid on a plane through the axis. 3D: axis 1 = x-y plane (z = 0), axis 2 = x-z plane
        (y = 0). 2D: the whole channel (axis 1). Returns XX, HH (NX_TEST, NR_TEST) and R (N, dim)."""
        XX, EE = jnp.meshgrid(jnp.linspace(0.0, self.L, self.NX_TEST),
                              jnp.linspace(-self.TEST_MARGIN, self.TEST_MARGIN, self.NR_TEST),
                              indexing="ij")
        HH = EE * self.radius(XX)
        R = jnp.zeros(XX.shape + (self.dim,)).at[..., 0].set(XX).at[..., axis].set(HH)
        return np.asarray(XX), np.asarray(HH), R.reshape(-1, self.dim)

    def profile_line(self, axis: int = 1):
        """Line across the channel at x = X_PROFILE along y (axis 1) or z (axis 2)."""
        h = jnp.linspace(-1.0, 1.0, self.N_PROFILE) * self.radius(self.X_PROFILE)
        R = jnp.zeros((self.N_PROFILE, self.dim)).at[:, 0].set(self.X_PROFILE).at[:, axis].set(h)
        return np.asarray(h), R

    def wall_check_points(self, n, key):
        """n random points on the wall."""
        kx, kt = jrd.split(key)
        x = jrd.uniform(kx, (n,), minval=0.0, maxval=self.L)
        r = self.radius(x)
        if self.dim == 2:
            side = jnp.where(jrd.bernoulli(kt, 0.5, (n,)), 1.0, -1.0)
            return jnp.stack([x, side * r], axis=-1)
        t = jrd.uniform(kt, (n,), minval=0.0, maxval=2 * jnp.pi)
        return jnp.stack([x, r * jnp.cos(t), r * jnp.sin(t)], axis=-1)

    def test_sets(self) -> dict:
        """Planes, profile lines, volume points and held-out checks, with fixed seeds."""
        axes = [(1, "xy"), (2, "xz")] if self.dim == 3 else [(1, "xy")]
        lines = [(1, "py"), (2, "pz")] if self.dim == 3 else [(1, "py")]
        return {
            "grids": {tag: self.plane_grid(ax) for ax, tag in axes},
            "lines": {tag: self.profile_line(ax) for ax, tag in lines},
            "R_vol": self.sample_interior(self.N_TEST_VOL, jrd.PRNGKey(self.SEED + 1), self.TEST_MARGIN),
            "R_in": self.sample_interior(self.N_CHECK_IN, jrd.PRNGKey(self.SEED + 2), self.TEST_MARGIN),
            "R_wall_out": self.wall_check_points(self.N_CHECK_WALL, jrd.PRNGKey(self.SEED + 3)),
        }

    # ------------------------------------------------------------------ #
    # Plots of the training points
    # ------------------------------------------------------------------ #
    def plot(self, show: bool = True, save_path: str | None = None):
        if not self.points:
            raise RuntimeError("No points")
        if self.dim == 3:
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(projection="3d")
        else:
            fig = plt.figure(figsize=(9, 4))
            ax = fig.add_subplot()
        for name, pts in self.points.items():
            ax.scatter(*np.asarray(pts).T, s=40 if self.dim == 3 else 20,
                       alpha=0.8, edgecolor="k", linewidth=0.4, label=name)
        if self.dim == 3:
            span = np.ptp(np.concatenate([np.asarray(p) for p in self.points.values()]), axis=0)
            ax.set_box_aspect(np.where(span > 0, span, span.max()))
            ax.set_zlabel("z")
        else:
            ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{self.shape} ({self.dim}D)")
        ax.legend()
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=200)
        if show:
            plt.show()
        return fig, ax

    def plot_interactive(self, show: bool = True, save_path: str | None = None):
        """Plotly scatter in the browser (inline in Jupyter)."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            print("[DataPrep] plotly not installed (`pip install plotly`); skipping interactive plot.")
            return None
        if not self.points:
            raise RuntimeError("No points")
        fig = go.Figure()
        marker = dict(size=4 if self.dim == 3 else 7, opacity=0.8, line=dict(width=0.5, color="black"))
        for name, pts in self.points.items():
            p = np.asarray(pts)
            if self.dim == 3:
                fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2],
                                           mode="markers", name=name, marker=marker))
            else:
                fig.add_trace(go.Scatter(x=p[:, 0], y=p[:, 1], mode="markers", name=name, marker=marker))
        if self.dim == 3:
            fig.update_layout(title=self.shape, scene=dict(xaxis_title="x", yaxis_title="y",
                                                           zaxis_title="z", aspectmode="data"))
        else:
            fig.update_layout(title=f"{self.shape} (2D)", xaxis_title="x", yaxis_title="y",
                              yaxis=dict(scaleanchor="x", scaleratio=1))
        if save_path:
            fig.write_html(save_path)
        if show:
            fig.show()
        return fig


SHAPES = tuple(DataPrep._BUILDERS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate 2D or 3D point sets for PIGP.")
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--dim", type=int, choices=DIMS, default=3)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict[str, jnp.ndarray]:
    args = build_parser().parse_args(argv)
    return DataPrep(shape=args.shape, dim=args.dim, verbose=args.verbose).run()


if __name__ == "__main__":
    main()