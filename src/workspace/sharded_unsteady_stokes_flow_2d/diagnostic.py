import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from k_matrix import ϵ

def inspect_K(K, groups, jitter=(1e-8, 1e-6, 1e-5, 1e-4), outfile="K_check.png"):
    """groups: list of (name, size) in the row order of K."""
    K = np.asarray(K, dtype=np.float64)
    names = [g[0] for g in groups]
    edges = np.cumsum([0] + [g[1] for g in groups])
    assert edges[-1] == K.shape[0], f"group sizes sum to {edges[-1]}, K has {K.shape[0]} rows"

    # 1) basic health
    print(f"shape {K.shape}   finite: {np.isfinite(K).all()}   "
          f"max|K-K.T| = {np.abs(K - K.T).max():.2e}")
    d = np.diag(K)
    print(f"diagonal: min {d.min():.3e}  max {d.max():.3e}  (all > 0: {(d > 0).all()})")

    # 2) per-block magnitude table
    print("\nmax |entry| per block (log10):")
    print("        " + "".join(f"{n:>7}" for n in names))
    for i, ni in enumerate(names):
        row = []
        for j in range(len(names)):
            B = K[edges[i]:edges[i+1], edges[j]:edges[j+1]]
            m = np.abs(B).max()
            row.append(f"{np.log10(m):7.1f}" if m > 0 else "      -")
        print(f"{ni:>7} " + "".join(row))

    # 3) eigenvalues
    ev = np.linalg.eigvalsh(K)
    neg = ev[ev < 0]
    print(f"\neigenvalues: min {ev.min():.3e}   max {ev.max():.3e}   "
          f"cond = {ev.max() / max(abs(ev.min()), 1e-300):.2e}")
    print(f"negative eigenvalues: {neg.size}  (most negative {neg.min() if neg.size else 0:.3e})")
    print(f"eigenvalues below 1e-8 * max: {(ev < 1e-8 * ev.max()).sum()}")

    # 4) which jitter makes Cholesky succeed
    for eps in jitter:
        try:
            np.linalg.cholesky(K + eps * np.eye(K.shape[0]))
            ok = "ok"
        except np.linalg.LinAlgError:
            ok = "FAILS"
        print(f"cholesky(K + {eps:.0e} I): {ok}")

    # 5) pictures: |K| heat map with block lines, and the spectrum
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    im = ax[0].imshow(np.log10(np.abs(K) + 1e-16), cmap="viridis", vmin=-8,
                      interpolation="nearest")
    for e in edges[1:-1]:
        ax[0].axhline(e - 0.5, color="w", lw=0.6); ax[0].axvline(e - 0.5, color="w", lw=0.6)
    mid = (edges[:-1] + edges[1:]) / 2
    ax[0].set_xticks(mid, names, rotation=90); ax[0].set_yticks(mid, names)
    fig.colorbar(im, ax=ax[0], label=r"$\log_{10}|K_{ij}|$")
    ax[1].semilogy(np.sort(np.abs(ev))[::-1], ".", ms=2)
    ax[1].set_xlabel("index"); ax[1].set_ylabel(r"$|\lambda|$ (sorted)")
    ax[1].set_title(f"{neg.size} negative eigenvalues"); ax[1].grid(alpha=0.3)
    fig.savefig(outfile, dpi=150)
    print(f"\n[saved] {outfile}")
    return ev


class Diagnostics:
    def __init__(self, groups, y, verbose=False, outdir="."):
        self.y, self.verbose, self.groups, self.outdir = np.asarray(y), verbose, groups, Path(outdir)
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

        start = 0
        print(f"{'group':<10}{'points':>8}{'rows in K':>16}")
        for name, n in self.groups:
            print(f"{name:<10}{n:>8}   {start:>5} – {start + n - 1:<5}")
            start += n
        print(f"{'total':<10}{start:>8}")
        assert start == K.shape[0], f"groups give {start} rows but K has {K.shape[0]}"
        inspect_K(K, self.groups, outfile=self.outdir / f"K_check_{label.replace(' ', '_')}.png")
        plt.close("all")

    def field_errors(self, P, F):
        """Same metrics the plotting file prints: l2_rel, rms, max_abs, med_rel."""
        P = np.asarray(P, dtype=np.float64)
        F = np.asarray(F, dtype=np.float64)
        ok = np.isfinite(P) & np.isfinite(F)
        P, F = P[ok], F[ok]
        d = P - F
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(d) / np.abs(F)
        with np.errstate(divide="ignore", invalid="ignore"):    # relative metrics are None when the reference is 0 (u_y in the straight pipe)
            out = {
            "l1_rel":  float(np.sum(np.abs(d)) / np.sum(np.abs(F))),
            "l2_rel":  float(np.linalg.norm(d) / np.linalg.norm(F)),
            "rms":     float(np.sqrt(np.mean(d ** 2))),
            "max_abs": float(np.max(np.abs(d))),
            "min_abs": float(np.min(np.abs(d))),
            "med_rel": float(np.median(rel[np.isfinite(rel)])) if np.isfinite(rel).any() else np.nan,
            }
        return {k: (v if np.isfinite(v) else None) for k, v in out.items()}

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
            print(f"{k}: " + "  ".join(f"{m}={v:.4g}" if v is not None else f"{m}=n/a" for m, v in e.items()))
        print(f"NLL initial = {out['nll_initial']:.2f}   optimized = {out['nll_optimized']:.2f}")
        print(f"[summary] wrote {path}")
        return out