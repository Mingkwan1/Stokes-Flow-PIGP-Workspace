"""
data_prep.py — generate the 2D or 3D point sets for the PIGP pipeline.

dim = 3: pipe along x (cylinder or sinusoidal radius), points (N, 3)
dim = 2: channel along x between two walls at y = ±radius(x), points (N, 2)
         ("cylinder" in 2D = straight channel, i.e. plane Poiseuille flow)

Standalone:
    uv run python data_prep.py --shape cylinder
    uv run python data_prep.py --shape sinusoidal --dim 2 --verbose

From main.py:
    from data_prep import DataPrep
    points = DataPrep(shape=args.shape, dim=args.dim, verbose=args.verbose).run()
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
    _BUILDERS = {
        "cylinder": "_build_cylinder",
        "sinusoidal": "_build_sinusoidal",
        }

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

        # fixed value of each geometry and fluid constant at a constant temperature

        self.η = 1.0          # Viscosity of the fluid
        self.L = 2.5          # Characteristic Length
        self.avg_width = 1.0  # Average width
        self.ΔP = -30.0       # Pressure Diff
        self.FBODY = -self.ΔP/self.L * jnp.eye(dim)[0]   # Constant body force in the x-direction, length dim

        # Number of each training points
            # for boundary velocity     3D: NX_WALL rings x NT_WALL points    2D: NX_WALL points per wall
        self.NX_WALL, self.NT_WALL = 24, 16
            # Periodic velocity and pressure   3D: NR_DISK x NT_DISK on the inlet disk   2D: NR_DISK on the inlet line
        self.NR_DISK, self.NT_DISK = 24, 16
        self.DISK_MARGIN      = 0.99
            # for interior collocation points and randomization of those points
        self.N_F              = 750
        self.F_MARGIN         = 0.99
        self.SEED             = 42

    def run(self) -> dict[str, jnp.ndarray]:
        builder = getattr(self, self._BUILDERS[self.shape])
        self.points = builder(**self.shape_params)

        if self.verbose:
            self.summary()
            self.plot_interactive()
            self.plot()
        return self.points

    def summary(self) -> None:
        print(f"[DataPrep] shape = {self.shape}   dim = {self.dim}")
        for name, pts in self.points.items():
            print(f"[DataPrep]   {name:<12s} {tuple(pts.shape)}  {pts.dtype}")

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
            p = np.asarray(pts)
            ax.scatter(*p.T, s=40 if self.dim == 3 else 20,
                       alpha=0.8, edgecolor="k", linewidth=0.4, label=name)

        if self.dim == 3:
            all_pts = np.concatenate([np.asarray(p) for p in self.points.values()])
            span = np.ptp(all_pts, axis=0)
            ax.set_box_aspect(np.where(span > 0, span, span.max()))
            ax.set_zlabel("z")
        else:
            ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{self.shape} ({self.dim}D)")
        if len(self.points) > 1:
            ax.legend()
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200)
        if show:
            plt.show()
        return fig, ax

    def plot_interactive(self, show: bool = True, save_path: str | None = None):
        """Plotly scatter (3D or 2D): opens in the browser (inline in Jupyter). Scroll zoom, hover coords."""
        try:
            import plotly.graph_objects as go   # optional dependency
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
            fig.update_layout(title=self.shape,
                              scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z",
                                         aspectmode="data"))   # equal scaling on x, y, z
        else:
            fig.update_layout(title=f"{self.shape} (2D)", xaxis_title="x", yaxis_title="y",
                              yaxis=dict(scaleanchor="x", scaleratio=1))   # equal scaling on x, y
        if save_path:
            fig.write_html(save_path)
        if show:
            fig.show()
        return fig

    def width(self, x, a):
            """Width of the pipe at position x."""
            return self.avg_width + 2 * a * jnp.sin(2 * jnp.pi * x / self.L)

    def radius(self, x, a):
        return self.width(x, a) / 2

    def sample_interior(self, n, key, margin, a):
        """n random points inside: x uniform; 3D uniform over each cross-section disk,
        2D uniform across the channel width."""
        kx, kr, kt = jrd.split(key, 3)
        x = jrd.uniform(kx, (n,), minval=0.0, maxval=self.L)
        if self.dim == 2:
            y = margin * self.radius(x, a) * jrd.uniform(kr, (n,), minval=-1.0, maxval=1.0)
            return jnp.stack([x, y], axis=-1)
        r = margin * self.radius(x, a) * jnp.sqrt(jrd.uniform(kr, (n,)))
        t = jrd.uniform(kt, (n,), minval=0.0, maxval=2*jnp.pi)
        return jnp.stack([x, r * jnp.cos(t), r * jnp.sin(t)], axis=-1)

    def wall_points(self, a):
        """No-slip wall. 3D: NX_WALL rings x NT_WALL points. 2D: NX_WALL points on each wall (top, then bottom)."""
        if self.dim == 2:
            x_u_b = jnp.linspace(0.0, self.L, self.NX_WALL)
            r = self.radius(x_u_b, a)
            return jnp.concatenate([jnp.stack([x_u_b,  r], axis=-1),
                                    jnp.stack([x_u_b, -r], axis=-1)])
        x_u_b, boundary_theta = jnp.meshgrid(jnp.linspace(0.0, self.L, self.NX_WALL),
                                             jnp.linspace(0.0, 2*jnp.pi, self.NT_WALL, endpoint=False),
                                             indexing="ij")
        return jnp.stack([x_u_b,
                          self.radius(x_u_b, a) * jnp.cos(boundary_theta),
                          self.radius(x_u_b, a) * jnp.sin(boundary_theta)], axis=-1).reshape(-1, 3)

    def inlet_points(self, R0):
        """Periodic-condition points at x = 0 (their partners at x = L come from the shift
        operator in k_matrix). 3D: polar grid on the inlet disk. 2D: NR_DISK points on the inlet line."""
        if self.dim == 2:
            y = jnp.linspace(-self.DISK_MARGIN*R0, self.DISK_MARGIN*R0, self.NR_DISK)
            return jnp.stack([jnp.zeros_like(y), y], axis=-1)
        radial, theta_around_disk = jnp.meshgrid(jnp.linspace(-self.DISK_MARGIN*R0, self.DISK_MARGIN*R0, self.NR_DISK),
                                                jnp.linspace(0.0, jnp.pi, self.NT_DISK, endpoint=False),
                                                indexing="ij")
        return jnp.stack([jnp.zeros_like(radial),
                          radial * jnp.cos(theta_around_disk),
                          radial * jnp.sin(theta_around_disk)], axis=-1).reshape(-1, 3)

    def _build_cylinder(self, **params) -> dict[str, jnp.ndarray]:
        a = 0.0
        R0 = self.avg_width / 2
        R_wall = self.wall_points(a)

        R_disk = self.inlet_points(R0)
        R_dSu = R_disk
        R_sp  = R_disk

        R_f = self.sample_interior(self.N_F, jrd.PRNGKey(self.SEED), self.F_MARGIN,a=a)
        R_s = R_f

        return {"R_wall": R_wall, "R_dSu": R_dSu, "R_sp": R_sp, "R_f": R_f, "R_s": R_s}

    def _build_sinusoidal(self, **params) -> dict[str, jnp.ndarray]:
        a = 0.2
        R0 = self.avg_width / 2
        R_wall = self.wall_points(a)

        R_disk = self.inlet_points(R0)
        R_dSu = R_disk
        R_sp  = R_disk

        R_f = self.sample_interior(self.N_F, jrd.PRNGKey(self.SEED), self.F_MARGIN,a=a)
        R_s = R_f
        return {"R_wall": R_wall, "R_dSu": R_dSu, "R_sp": R_sp, "R_f": R_f, "R_s": R_s}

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