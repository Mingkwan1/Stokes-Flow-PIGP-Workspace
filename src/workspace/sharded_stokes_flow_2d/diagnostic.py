import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from k_matrix import ϵ


class Diagnostics:
    def __init__(self, groups, y, verbose=False):
        self.y, self.verbose = np.asarray(y), verbose
        ends = np.cumsum([n for _, n in groups])
        self.slices = [(g, slice(e - n, e)) for (g, n), e in zip(groups, ends)]

    def K(self, K, label=""):
        if not self.verbose:
            return
        K = np.asarray(K); n = len(K); d = np.diag(K)
        ev, V = np.linalg.eigh(K)
        c = V.T @ self.y
        fit = c**2 / (ev + ϵ)
        weak = ev < ϵ
        print(f"[K {label}] {K.shape}  all finite: {np.isfinite(K).all()}")
        print("  diag mean  " + "  ".join(f"{g}:{d[s].mean():.2g}" for g, s in self.slices))
        print(f"  eig max {ev[-1]:.2e}  min {ev[0]:+.2e}  negative {np.sum(ev < 0)}  below eps {weak.sum()}/{n}"
              f"  cond(K+eps) {(ev[-1] + ϵ) / (ev[0] + ϵ):.2e}")
        print("  cholesky ok at jitter  " + "  ".join(
            f"{j:.0e}:{bool(jnp.all(jnp.isfinite(jnp.linalg.cholesky(K + j*np.eye(n)))))}" for j in (0.0, 1e-8, 1e-6, ϵ, 1e-4)))
        print(f"  y in eig<eps: {np.sum(c[weak]**2) / np.sum(c**2):.1%} of |y|^2, giving {0.5*fit[weak].sum():.4g}"
              f" of the data term 0.5 y^T(K+eps)^-1 y = {0.5*fit.sum():.4g}")
        for i in range(5):
            share = sorted(((np.sum(V[s, i]**2), g) for g, s in self.slices), reverse=True)[:3]
            print(f"  eig {ev[i]:+.2e}: " + "  ".join(f"{g} {w:.0%}" for w, g in share))

    def field_errors(self, P, F):
        """Same metrics the plotting file prints: l2_rel, rms, max_abs, med_rel."""
        P = np.asarray(P, dtype=np.float64)
        F = np.asarray(F, dtype=np.float64)
        ok = np.isfinite(P) & np.isfinite(F)
        P, F = P[ok], F[ok]
        d = P - F
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(d) / np.abs(F)
        return {
            "l1_rel":  float(np.sum(np.abs(d)) / np.sum(np.abs(F))),
            "l2_rel":  float(np.linalg.norm(d) / np.linalg.norm(F)),
            "rms":     float(np.sqrt(np.mean(d ** 2))),
            "max_abs": float(np.max(np.abs(d))),
            "min_abs": float(np.min(np.abs(d))),
            "med_rel": float(np.median(rel[np.isfinite(rel)])),
        }

    def save_summary(self, path, logGP, theta_init, theta_opt, pigp_mean, fem, **extra):
        out = {
            "nll_initial":     float(logGP(theta_init)),
            "nll_optimized":   float(logGP(theta_opt)),
            "theta_initial":   [float(x) for x in theta_init],
            "theta_optimized": [float(x) for x in theta_opt],
            "errors_vs_fem":   {k: self.field_errors(pigp_mean[k], fem[k]) for k in pigp_mean},
            **extra,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        for k, e in out["errors_vs_fem"].items():
            print(f"{k}: " + "  ".join(f"{m}={v:.4g}" for m, v in e.items()))
        print(f"NLL initial = {out['nll_initial']:.2f}   optimized = {out['nll_optimized']:.2f}")
        print(f"[summary] wrote {path}")
        return out