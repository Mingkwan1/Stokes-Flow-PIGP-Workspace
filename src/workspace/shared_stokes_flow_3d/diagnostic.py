"""
diagnostics.py — reference solutions, held-out checks, error statistics and the report.

    Diagnostics.add_args(parser)                           # FEM options
    diag = Diagnostics.from_args(args, dp, km, post, fem_cache_dir="runs")
    ref  = diag.reference_for(T)                           # T = DataPrep.test_sets()
    diagnose = diag.diagnose_fn(T, ref)                    # the optimizer's diagnose line
    diag.report(path, header, theta, alpha, T, preds, ref) # error_stats.txt

Reference: "cylinder" -> exact Poiseuille (3D pipe or 2D channel);
           "sinusoidal" -> FEM, from your fem_stokes_3d.py (3D) or fem_stokes.py (2D).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

FEM_DEFAULTS = dict(fem_nx=64, fem_ny=32, fem_disk_refs=4)


class Diagnostics:
    STAT_COLS = ("min", "max", "mean", "mean|.|")

    def __init__(self, dp, km, post, fem_cache_dir: str | Path = "runs", fem_refit: bool = False,
                 fem_disk_refs: int = FEM_DEFAULTS["fem_disk_refs"], fem_nx: int = FEM_DEFAULTS["fem_nx"],
                 fem_ny: int = FEM_DEFAULTS["fem_ny"], verbose: bool = False):
        self.dp, self.km, self.post = dp, km, post
        self.dim = km.dim
        self.comps = tuple(f"u{a+1}" for a in range(self.dim))
        self.comp_name = {c: f"u_{ax}" for c, ax in zip(self.comps, "xyz")}
        self.reference = "exact" if dp.shape == "cylinder" else "fem"
        self.fem_cache = Path(fem_cache_dir) / f"fem_reference_{self.dim}d.npz"
        self.fem_refit = fem_refit
        self.fem_disk_refs, self.fem_nx, self.fem_ny = fem_disk_refs, fem_nx, fem_ny
        self.verbose = verbose

        if self.reference == "exact":
            self.ref_name = f"exact Poiseuille ({'pipe' if self.dim == 3 else 'plane channel'})"
            self.ref_label = "Poiseuille"
        elif self.dim == 3:
            self.ref_name = (f"3D FEM, scikit-fem Taylor-Hood P2/P1, "
                             f"disk_refs = {fem_disk_refs}, nx = {fem_nx}")
            self.ref_label = "FEM"
        else:
            self.ref_name = f"2D FEM, nx = {fem_nx}, ny = {fem_ny}"
            self.ref_label = "FEM"

    # ------------------------------------------------------------------ #
    # Command line (FEM reference options)
    # ------------------------------------------------------------------ #
    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        g = parser.add_argument_group("FEM reference (sinusoidal shape)")
        g.add_argument("--fem-refit", action="store_true", help="Recompute the FEM reference.")
        g.add_argument("--fem-nx", type=int, default=FEM_DEFAULTS["fem_nx"])
        g.add_argument("--fem-ny", type=int, default=FEM_DEFAULTS["fem_ny"], help="2D only.")
        g.add_argument("--fem-disk-refs", type=int, default=FEM_DEFAULTS["fem_disk_refs"], help="3D only.")

    @classmethod
    def from_args(cls, args, dp, km, post, fem_cache_dir: str | Path = "runs",
                  verbose: bool = False) -> "Diagnostics":
        return cls(dp, km, post, fem_cache_dir=fem_cache_dir, fem_refit=args.fem_refit,
                   fem_disk_refs=args.fem_disk_refs, fem_nx=args.fem_nx, fem_ny=args.fem_ny,
                   verbose=verbose)

    # ------------------------------------------------------------------ #
    # Reference solutions
    # ------------------------------------------------------------------ #
    def u_exact(self, R) -> dict:
        """Poiseuille: 3D u_x = F (R0² - y² - z²) / (4η),  2D u_x = F (h² - y²) / (2η)."""
        R = np.asarray(R)
        F, η, R0 = float(self.dp.FBODY[0]), self.dp.η, self.dp.R0
        r2 = np.sum(R[:, 1:] ** 2, axis=1)
        u1 = F * (R0 ** 2 - r2) / (2 * (self.dim - 1) * η)
        return {c: (u1 if c == "u1" else np.zeros_like(u1)) for c in self.comps}

    def reference_solutions(self, point_sets: dict) -> dict:
        """Reference velocity {"u1", ...} for each named point set. The FEM solve is done once
        for all points together and cached (your fem module decides when to reuse it)."""
        if self.reference == "exact":
            return {k: self.u_exact(R) for k, R in point_sets.items()}

        names = list(point_sets)
        sizes = [point_sets[k].shape[0] for k in names]
        allpts = np.concatenate([np.asarray(point_sets[k]) for k in names])
        self.fem_cache.parent.mkdir(parents=True, exist_ok=True)
        dp = self.dp
        common = dict(L=float(dp.L), a=float(dp.a), avg_width=float(dp.avg_width),
                      eta=float(dp.η), body_force_x=float(dp.FBODY[0]))
        module = "fem_stokes_3d" if self.dim == 3 else "fem_stokes"
        try:
            fem = __import__(module)
        except ImportError as e:
            raise ImportError(f"The sinusoidal reference needs {module}.py next to main.py.") from e
        if self.dim == 3:
            u1, u2, u3, _ = fem.get(allpts, self.fem_cache, refit=self.fem_refit, **common,
                                              disk_refs=self.fem_disk_refs, nx=self.fem_nx)
            us = (u1, u2, u3)
        else:
            u1, u2, _ = fem.get(allpts, self.fem_cache, refit=self.fem_refit, **common,
                                       nx=self.fem_nx, ny=self.fem_ny)
            us = (u1, u2)
        out, i = {}, 0
        for k, n in zip(names, sizes):
            out[k] = {c: np.asarray(u)[i:i + n] for c, u in zip(self.comps, us)}
            i += n
        return out

    def reference_for(self, T: dict) -> dict:
        """Reference velocity on every test set of DataPrep.test_sets()."""
        return self.reference_solutions({"vol": T["R_vol"],
                                         **{t: g[2] for t, g in T["grids"].items()},
                                         **{t: ln[1] for t, ln in T["lines"].items()}})

    # ------------------------------------------------------------------ #
    # Held-out checks (the optimizer's diagnose line)
    # ------------------------------------------------------------------ #
    def diagnose_fn(self, T: dict, ref: dict):
        """theta -> (mom, wall, line), on the held-out sets of T."""
        return lambda th: self.held_out(th, T["R_in"], T["R_wall_out"], T["R_vol"], ref["vol"])

    def held_out(self, theta, R_in, R_wall_out, R_err, ref) -> tuple:
        """Returns (mom, wall, line).
        mom  = rms|f - F| / |F| of the posterior mean at held-out interior points R_in
        wall = rms|u| / U at held-out wall points R_wall_out, U = |F| R0² / (2 (d-1) η)
        line also has mean |u - u_ref| per component at R_err."""
        post, F = self.post, self.dp.FBODY
        _, alpha = post.factorize(theta)
        f_err = sum((post.predict_mean(theta, alpha, R_in, f"f{a+1}") - F[a]) ** 2 for a in range(self.dim))
        u_wall = sum(post.predict_mean(theta, alpha, R_wall_out, c) ** 2 for c in self.comps)
        U = float(jnp.linalg.norm(F)) * self.dp.R0 ** 2 / (2 * (self.dim - 1) * self.dp.η)
        mom = float(jnp.sqrt(jnp.mean(f_err)) / jnp.linalg.norm(F))
        wall = float(jnp.sqrt(jnp.mean(u_wall)) / U)
        vel = "   ".join(
            f"{self.comp_name[c]} {np.nanmean(np.abs(np.asarray(post.predict_mean(theta, alpha, R_err, c)) - ref[c])):.3e}"
            for c in self.comps)
        return mom, wall, f"held-out residual: momentum {mom:.3e}  wall {wall:.3e}   mean |u - u_ref|: {vel}"

    # ------------------------------------------------------------------ #
    # Error and residual statistics
    # ------------------------------------------------------------------ #
    @staticmethod
    def _stats(e) -> dict:
        """Statistics over the finite values (NaN = point outside the FEM mesh)."""
        e = e[np.isfinite(e)]
        return {"min": e.min(), "max": e.max(), "mean": e.mean(), "mean|.|": np.abs(e).mean()}

    def error_stats(self, pred, exact) -> dict:
        """Per component: absolute error u_pred - u_ref, and relative error
        (u_pred - u_ref) / u_ref (0 where u_ref = 0)."""
        absolute, relative = {}, {}
        for c in self.comps:
            e = pred[c][0] - exact[c]
            nz = exact[c] != 0
            rel = np.where(nz, e / np.where(nz, exact[c], 1.0), 0.0)
            absolute[self.comp_name[c]] = self._stats(e)
            relative[self.comp_name[c]] = self._stats(rel)
        n_skip = int((~np.isfinite(exact["u1"])).sum())
        note = f"   ({n_skip} points outside the FEM mesh skipped)" if n_skip else ""
        return {"absolute error  e = u_pred - u_ref" + note: absolute,
                "relative error  (u_pred - u_ref) / u_ref   (0 where u_ref = 0)": relative}

    def residual_stats(self, theta, alpha, R) -> dict:
        """PDE residuals of the posterior mean: div u and f_a - F_a (no reference needed)."""
        rows = {"div u": np.asarray(self.post.predict_mean(theta, alpha, R, "s"))}
        for a in range(self.dim):
            rows[f"f{a+1} - F{a+1}"] = (np.asarray(self.post.predict_mean(theta, alpha, R, f"f{a+1}"))
                                        - float(self.dp.FBODY[a]))
        return {"residual of the posterior mean": {k: self._stats(v) for k, v in rows.items()}}

    # ------------------------------------------------------------------ #
    # Report
    # ------------------------------------------------------------------ #
    def report(self, path, header: list[str], theta, alpha, T: dict, preds: dict, ref: dict) -> str:
        """Error tables (volume, planes) and PDE residuals -> error_stats.txt."""
        sections = [("error, volume", T["R_vol"].shape[0], self.error_stats(preds["vol"], ref["vol"]))]
        for tag, (_, _, R) in T["grids"].items():
            sections.append((f"error, plane {tag}", R.shape[0], self.error_stats(preds["grids"][tag], ref[tag])))
        sections.append(("PDE residual, volume", T["R_vol"].shape[0],
                         self.residual_stats(theta, alpha, T["R_vol"])))
        header = header + [
            f"reference = {self.ref_name}",
            "columns: min, max, mean of the signed value;  mean|.| = mean of its absolute value",
            "absolute error: u_pred - u_ref;  relative error: (u_pred - u_ref) / u_ref, 0 where u_ref = 0",
            "residual: div u and f_a - F_a of the posterior mean (no reference needed)",
        ]
        return self.write_report(path, header, sections)

    def write_report(self, path, header: list[str], sections: list) -> str:
        """sections: [(title, n_points, {table_title: {row: {stat: value}}})]"""
        lines = [f"# {h}" for h in header] + [""]
        for title, n, tables in sections:
            lines.append(f"[{title}]  n = {n}")
            for table_title, rows in tables.items():
                lines.append(f"  {table_title}")
                lines.append(f"  {'':12s}" + "".join(f"{c:>14s}" for c in self.STAT_COLS))
                for name, st in rows.items():
                    lines.append(f"  {name:12s}" + "".join(f"{st[c]:14.6e}" for c in self.STAT_COLS))
            lines.append("")
        text = "\n".join(lines)
        Path(path).write_text(text)
        print(text)
        print(f"[save] {path}", flush=True)
        return text