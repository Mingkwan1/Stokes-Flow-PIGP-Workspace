"""
plotting.py — result figures for the PIGP pipeline (saved to files, never shown, so it
also works on a cluster without a display).

    plotter = Plotter(dim=2)
    plotter.plot_all(out_dir, dp, T, preds, ref, res.history, ref_label="FEM")   # everything below
    plotter.plane(XX, HH, pred, ref, "$y$", wall_x, wall_r, "plane_xy.png")
    plotter.profiles({"$y$": (h, mean, std, ref_u1)}, x_profile, "profiles_ux.png", ref_label="FEM")
    plotter.history(res.history, "history.png")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm

SEQ, SEQ_STD, DIV = "Blues", "Oranges", "RdBu_r"


class Plotter:
    def __init__(self, dim: int, dpi: int = 200, verbose: bool = False):
        self.dim = dim
        self.dpi = dpi
        self.verbose = verbose
        self.comps = tuple(f"u{a+1}" for a in range(dim))
        self.comp_name = {c: f"$u_{ax}$" for c, ax in zip(self.comps, "xyz")}

    def plot_all(self, out_dir, dp, T: dict, preds: dict, ref: dict, history: dict,
                 ref_label: str = "reference") -> None:
        """Plane plots, u_x profiles and the optimization history into out_dir.
        T = DataPrep.test_sets(), preds = Posterior.predict_sets(...), ref = Diagnostics.reference_for(T)."""
        out_dir = Path(out_dir)
        wall_x = np.linspace(0.0, dp.L, 300)
        wall_r = np.asarray(dp.radius(wall_x))
        vlabels = {"xy": "$y$", "xz": "$z$"}
        for tag, (XX, HH, _) in T["grids"].items():
            self.plane(XX, HH, preds["grids"][tag], ref[tag], vlabels[tag], wall_x, wall_r,
                       out_dir / f"plane_{tag}.png")
        plabels = {"py": "$y$" + ("  ($z = 0$)" if self.dim == 3 else ""), "pz": "$z$  ($y = 0$)"}
        profiles = {plabels[tag]: (h, *preds["lines"][tag]["u1"], ref[tag]["u1"])
                    for tag, (h, _) in T["lines"].items()}
        self.profiles(profiles, dp.X_PROFILE, out_dir / "profiles_ux.png", ref_label=ref_label)
        self.history(history, out_dir / "history.png")

    def _save(self, fig, path) -> None:
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"[save] {path}", flush=True)

    @staticmethod
    def _norm(*arrays, signed_ok=True):
        """Shared colour scale; diverging around 0 if the values change sign."""
        v = np.concatenate([np.ravel(a)[np.isfinite(np.ravel(a))] for a in arrays])
        lo, hi = float(v.min()), float(v.max())
        if signed_ok and lo < 0 < hi:
            m = max(-lo, hi)
            return TwoSlopeNorm(0.0, -m, m), DIV
        if hi == lo:
            hi = lo + 1e-12
        return Normalize(lo, hi), SEQ

    def plane(self, XX, HH, pred, ref, vlabel, wall_x, wall_r, path) -> None:
        """Rows: velocity components. Columns: posterior mean, reference, error, posterior std."""
        n = len(self.comps)
        fig, axes = plt.subplots(n, 4, figsize=(17, 2.6 * n), squeeze=False, constrained_layout=True)
        for i, c in enumerate(self.comps):
            mean = np.asarray(pred[c][0]).reshape(XX.shape)
            std = np.asarray(pred[c][1]).reshape(XX.shape)
            r = np.asarray(ref[c]).reshape(XX.shape)
            err = mean - r
            norm, cmap = self._norm(mean, r)
            e = np.nanmax(np.abs(err)) or 1e-12
            panels = [(mean, norm, cmap, "posterior mean"),
                      (r, norm, cmap, "reference"),
                      (err, TwoSlopeNorm(0.0, -e, e), DIV, "error = mean - reference"),
                      (std, Normalize(0.0, np.nanmax(std) or 1e-12), SEQ_STD, "posterior std")]
            for j, (val, nrm, cm, title) in enumerate(panels):
                ax = axes[i, j]
                levels = np.linspace(nrm.vmin, nrm.vmax, 41)
                cs = ax.contourf(XX, HH, np.clip(val, nrm.vmin, nrm.vmax), levels=levels, norm=nrm, cmap=cm)
                ax.plot(wall_x, wall_r, color="0.3", lw=1.0)
                ax.plot(wall_x, -wall_r, color="0.3", lw=1.0)
                ax.set_aspect("equal")
                ax.set_title(f"{self.comp_name[c]}: {title}", fontsize=10)
                ax.set_xlabel("$x$")
                if j == 0:
                    ax.set_ylabel(vlabel)
                fig.colorbar(cs, ax=ax, shrink=0.85)
        self._save(fig, path)

    def profiles(self, profiles: dict, x_profile: float, path, ref_label: str = "reference") -> None:
        """profiles: {axis label: (h, mean, std, reference)} for u_x across the channel."""
        n = len(profiles)
        fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4), squeeze=False, constrained_layout=True)
        for ax, (label, (h, m, s, r)) in zip(axes[0], profiles.items()):
            h, m, s, r = (np.asarray(v) for v in (h, m, s, r))
            ax.fill_between(h, m - 2 * s, m + 2 * s, color="C0", alpha=0.25, lw=0, label="±2σ")
            ax.plot(h, m, color="C0", lw=2, label="posterior mean")
            ax.plot(h, r, color="0.15", lw=1.5, ls="--", label=ref_label)
            ax.set_xlabel(label)
            ax.set_ylabel("$u_x$")
            ax.set_title(f"$u_x$ at $x$ = {x_profile:.3g}", fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(frameon=False)
        self._save(fig, path)

    def history(self, history: dict, path) -> None:
        """L and |grad L| per iteration (two panels, one y-scale each)."""
        L = np.asarray(history["L"], dtype=float)
        g = np.asarray(history["grad_norm"], dtype=float)
        stage = np.asarray(history["stage"])
        it = np.arange(1, L.size + 1)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
        for s in dict.fromkeys(stage):
            k = stage == s
            a1.plot(it[k], L[k], lw=1.5, label=s)
            if np.isfinite(g[k]).any():
                a2.semilogy(it[k], g[k], lw=1.5, label=s)
        a1.set_title("L = nlp / N", fontsize=10)
        a2.set_title("|grad L|", fontsize=10)
        for ax in (a1, a2):
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
            if len(set(stage)) > 1:
                ax.legend(frameon=False)
        self._save(fig, path)