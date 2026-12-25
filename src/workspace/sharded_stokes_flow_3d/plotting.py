from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LogNorm

SHOW_TITLES = False
FS_CBAR     = 14       # was 24
FS_LEGEND   = 12  

# (mean_key, symbol, diverging) - p uses a sequential map because its sign is
# not physically meaningful: only grad(p) and periodicity are constrained.
FIELDS = [("u_x", r"$u_x$", True),
          ("u_y", r"$u_y$", True),
          ("u_z", r"$u_z$", True)]
# add ("p", r"$p$", False) back here once the pressure posterior is computed

REL_VLIM = (1e-3, 1e0)     # shared across all fields, as in the paper
ABS_VLIM = (1e-4, 1e-1)

@dataclass
class PlotCtx:
    XX: np.ndarray          # (NX, NY) test-grid x
    YY: np.ndarray          # (NX, NY) test-grid y
    NX: int
    NY: int
    L: float
    a: float
    avg_width: float
    R_wall: np.ndarray      # (n, 2) no-slip points
    outdir: Path
    tag: str = ""           # fingerprint, appended to filenames
    subdir: str = "base"                        
    sparse_pts: np.ndarray = None          # (N,2) velocity training points
    vlabel: str = "y"                      # vertical axis of the plane: y on z = 0, z on y = 0

    def width(self, x):
        return self.avg_width + 2*self.a*np.sin(2*np.pi*np.asarray(x)/self.L)

    def grid(self, flat):
        arr = np.asarray(flat, dtype=np.float64) 
        return arr.reshape(self.NX, self.NY)

    def save(self, fig, name):
        path = Path(self.outdir) / "plots" / f"{name}_{self.tag}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        print(f"[plot] saved {path}")

TITLE_GAP = 0.5            # blank strip in inches between title and plots, so the title can be cropped off

def _fig_title(fig, text):
    w, h = fig.get_size_inches()
    H = h + TITLE_GAP + 0.4
    fig.set_size_inches(w, H)
    fig.get_layout_engine().set(rect=(0, 0, 1, h/H))
    fig.suptitle(text, y=1 - 0.1/H, va="top", fontsize=16).set_in_layout(False)

def _plane(v):
    return "plane z = 0" if v == "y" else "plane y = 0"

def _draw_map(ctx, fig, ax, F, symbol, title, diverging=True, cmap=None,
              mark_wall=False, log=False, vlim=None):
    F = np.asarray(F, dtype=np.float64)
    finite = np.isfinite(F)
    if not finite.any():
        print(f"[plot] WARNING: '{title}' is entirely non-finite")

    if diverging:
        vmax = float(np.max(np.abs(F[finite]))) if finite.any() else 0.0
        if not np.isfinite(vmax) or vmax <= 0.0:
            vmax = 1.0
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        cmap = cmap or "RdBu_r"
    elif log:
        if vlim is not None:
            norm, extend = LogNorm(vmin=vlim[0], vmax=vlim[1]), "both"
        else:
            pos = F[finite & (F > 0)]
            norm = LogNorm(vmin=max(float(np.percentile(pos, 1)),
                                    float(pos.max())*1e-6),
                           vmax=float(pos.max())) if pos.size else None
        cmap = cmap or "magma"
    else:
        norm, cmap = None, cmap or "viridis"

    pc = ax.pcolormesh(ctx.XX, ctx.YY, F, cmap=cmap, norm=norm,
                       shading="gouraud")
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.02, shrink=0.9)
    cb.set_label(symbol, fontsize=FS_CBAR)
    cb.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])

    xw = np.linspace(0.0, ctx.L, 400)
    w = ctx.width(xw)
    ax.plot(xw, w/2, "k", lw=2.2)
    ax.plot(xw, -w/2, "k", lw=2.2)
    if mark_wall:
        ax.scatter(ctx.R_wall[:, 0], ctx.R_wall[:, 1], s=6, c="k",
                   alpha=0.5, zorder=4, label="no-slip points")
    if ctx.sparse_pts is not None:
        ax.scatter(ctx.sparse_pts[:, 0], ctx.sparse_pts[:, 1], s=34,
                   c="lime", marker="o", edgecolors="k", linewidths=0.6,
                   zorder=5, label="velocity training points")
    ax.set_xlabel("$x$")
    ax.set_ylabel(f"${ctx.vlabel}$")
    if SHOW_TITLES:                        # CHANGE 10c
        ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

def _draw_profiles(ctx, ax, F, S, symbol, title):
    for frac, c in zip([0.0, 0.25, 0.5, 0.75],
                       ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
        i = int(frac*(ctx.NX - 1))
        ax.plot(F[i], ctx.YY[i], color=c, lw=2.8, label=f"$x={ctx.XX[i,0]:.2f}$")
        if S is not None:
            ax.fill_betweenx(ctx.YY[i], F[i] - 2*S[i], F[i] + 2*S[i],
                             color=c, alpha=0.15, lw=0)
    ax.axvline(0.0, color="gray", lw=1.4, ls=":")      # CHANGE 11b
    ax.set_xlabel(symbol)
    ax.set_ylabel(f"${ctx.vlabel}$")
    if SHOW_TITLES:                                     # CHANGE 11b
        ax.set_title(title)
    ax.legend(fontsize=FS_LEGEND) 
    ax.grid(alpha=0.25)


def _row_pigp(ctx, fig, axes, mean, std, symbol, diverging, legend=False):
    F = ctx.grid(mean)
    S = ctx.grid(std) if std is not None else None
    _draw_map(ctx, fig, axes[0], F, symbol, f"posterior mean {symbol}",
              diverging, mark_wall=(ctx.sparse_pts is None))
    if legend:
        axes[0].legend(loc="upper right", fontsize=FS_LEGEND, framealpha=0.9)
    _draw_profiles(ctx, axes[1], F, S, symbol,
                   f"profiles{r' ($\pm2\sigma$)' if S is not None else ''}")

def error_metrics(P, F, name):
    """Return (panels, stats).
    panels: list of (array, colorbar_label, title_suffix, cmap, log, vlim)
    stats:  dict printed by _row_compare
    """
    absE = np.abs(P - F)
    with np.errstate(divide="ignore", invalid="ignore"):
        relE = absE / np.abs(F)
    relE = np.where(np.isfinite(relE), relE, REL_VLIM[1]*10)
    zero_ref = not np.any(F)                  # e.g. u_z on z = 0: the reference is exactly 0, relative error is undefined
    if zero_ref:
        relE = np.full_like(absE, np.nan)

    panels = [
        (absE, r"$|\Delta|$",  "abs error", "magma", True, ABS_VLIM),
        (relE, "rel. error",   "rel error", "magma", True, REL_VLIM),
    ]
    stats = {
        "max_abs": np.nanmax(absE),
        "rms":     np.sqrt(np.nanmean((P - F)**2)),
        "med_rel": np.nan if zero_ref else np.median(relE[np.isfinite(relE)]),
        "l2_rel":  np.nan if zero_ref else np.linalg.norm(P - F) / np.linalg.norm(F),   # e.g. add your own
    }
    return panels, stats

def _row_compare(ctx, fig, axes, mean, fem, symbol, name, diverging):
    P = ctx.grid(mean)
    F = np.asarray(fem, dtype=np.float64).reshape(ctx.NX, ctx.NY)
    if name == "p":
        P = P - np.nanmean(P)
        F = F - np.nanmean(F)

    _draw_map(ctx, fig, axes[0], P, symbol, f"PIGP {symbol}", diverging)
    _draw_map(ctx, fig, axes[1], F, symbol, f"FEM {symbol}",  diverging)

    panels, stats = error_metrics(P, F, name)
    for ax, (A, lab, ttl, cmap, log, vlim) in zip(axes[2:], panels):
        _draw_map(ctx, fig, ax, A, lab, f"{ttl} {symbol}", False,
                  cmap=cmap, log=log, vlim=vlim)

    print(f"  {name:<4} " + "  ".join(f"{k}={v:9.4g}" for k, v in stats.items()))


def plot_all(ctx, pigp, fem=None):
    """pigp: {'u_x': (mean, std), 'u_y': (...)}
       fem:  {'u_x': array, ...} or None.
    Saves each field individually, then one combined figure.
    Rows follow FIELDS, and constrained layout keeps ticks, labels and
    colorbars from overlapping at any window size."""
    nrow = len(FIELDS)
    if fem is None:
        for name, symbol, div in FIELDS:
            f, ax = plt.subplots(1, 2, figsize=(14, 4.2), layout="constrained",
                                 gridspec_kw={"width_ratios": [2.4, 1]})
            _row_pigp(ctx, f, ax, *pigp[name], symbol, div, legend=True)
            ctx.save(f, name)
            plt.close(f)

        fig, axes = plt.subplots(nrow, 2, figsize=(14, 4.2*nrow),
                                 layout="constrained", squeeze=False,
                                 gridspec_kw={"width_ratios": [2.4, 1]})
        for r, (name, symbol, div) in enumerate(FIELDS):
            _row_pigp(ctx, fig, axes[r], *pigp[name], symbol, div, legend=(r == 0))
        combined = "combined"
    else:
        print("\n[error] PIGP vs FEM:")
        for name, symbol, div in FIELDS:
            f, ax = plt.subplots(1, 4, figsize=(22, 3.6), layout="constrained")
            _row_compare(ctx, f, ax, pigp[name][0], fem[name], symbol, name, div)
            _fig_title(f, f"{symbol}: PIGP, reference, absolute error, relative error ({_plane(ctx.vlabel)})")
            ctx.save(f, f"{name}_vs_fem")
            plt.close(f)

        fig, axes = plt.subplots(nrow, 4, figsize=(22, 3.6*nrow),
                                 layout="constrained", squeeze=False)
        for r, (name, symbol, div) in enumerate(FIELDS):
            _row_compare(ctx, fig, axes[r], pigp[name][0], fem[name],
                         symbol, name, div)
        combined = "combined_fem"

    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.04)
    _fig_title(fig, f"PIGP, reference, absolute error, relative error ({_plane(ctx.vlabel)})")
    ctx.save(fig, combined)
    return fig


class Plotter:
    def __init__(self, data, outdir, verbose=False):
        self.t, self.outdir, self.verbose = data.train, Path(outdir), verbose
        self.sparse_pts = data.sparse_pts

    def fem(self, x_test, y_test, cache_path, plane="xy"):
        """Reference velocities on the plane: exact Poiseuille for the straight pipe, axisymmetric FEM otherwise.
        plane "xy": points (x, y_test, 0); plane "xz": points (x, 0, y_test)."""
        import fem_stokes_axi
        from data_prep import L, W, F, eta
        v, zero = np.asarray(y_test), np.zeros(len(x_test))
        R_test = np.stack([np.asarray(x_test), *((v, zero) if plane == "xy" else (zero, v))], axis=1)
        f1, f2, f3, fpres = fem_stokes_axi.get(
            R_test, cache_path,
            refit=False,                       # set True after changing a, F, eta or the grid
            L=float(L), a=float(self.t.a), avg_width=float(W),
            eta=float(eta), body_force_x=float(F),
            nx=240, nr=48)
        return {"u_x": f1, "u_y": f2, "u_z": f3}

    PROFILES = (("u_x", 0.25), ("u_x", 0.75), ("u_y", 0.375), ("u_y", 0.625))   # (field, x/L) as in the paper's Fig. 5

    def profile_points(self, n=100):
        from data_prep import L, W
        x = np.concatenate([np.full(n, f * L) for _, f in self.PROFILES])
        h = W / 2 + self.t.a * np.sin(2 * np.pi * x / L)
        y = np.tile(np.linspace(0.0, 1.0, n), len(self.PROFILES)) * h
        return x, y

    def profiles(self, x, y, pigp, fem_data, n=100, plane="xy"):
        """plane "xy": u_x and u_y against y on z = 0. plane "xz": u_x and u_z against z on y = 0."""
        v = plane[1]
        fig, axes = plt.subplots(2, 2, figsize=(7, 6.5), layout="constrained")
        for k, (ax, (field, _)) in enumerate(zip(axes.T.ravel(), self.PROFILES)):
            field = field if field == "u_x" else f"u_{v}"
            s = slice(k * n, (k + 1) * n)
            ax.plot(np.asarray(fem_data[field])[s], y[s], color="black", lw=2.2, label="FEM" if self.t.a else "exact")
            ax.plot(np.asarray(pigp[field][0])[s], y[s], color="#2a9d8f", lw=1.6, label="SP")
            m, sd = np.asarray(pigp[field][0])[s], np.asarray(pigp[field][1])[s]
            ax.fill_betweenx(y[s], m - 2*sd, m + 2*sd, color="#2a9d8f", alpha=0.25, lw=0, label=r"SP $\pm2\sigma$")
            right = field == "u_x"
            ax.text(0.95 if right else 0.05, 0.95, f"$x = {x[s][0]:g}$", transform=ax.transAxes,
                    ha="right" if right else "left", va="top", fontsize=12)
            ax.set_ylim(bottom=0.0)
        for ax in axes[:, 0]:
            ax.set_ylabel(f"${v}$", fontsize=13)
        axes[1, 0].set_xlabel("$u^x$", fontsize=13)
        axes[1, 1].set_xlabel(f"$u^{v}$", fontsize=13)
        axes[0, 0].legend(frameon=False, loc="lower left")
        _fig_title(fig, f"Velocity profiles along {v} ({_plane(v)})")
        path = self.outdir / f"profiles_{plane}.png"
        fig.savefig(path, dpi=200)
        print(f"[plot] saved {path}")

    LOSS_STYLE = {"Adam": dict(color="#2a9d8f", lw=2.0),
                  "candidate": dict(color="#2a9d8f", lw=1.0, alpha=0.6), "exploded": dict(color="0.75", lw=0.8),
                  "best": dict(color="black", lw=2.0)}

    def loss(self, history):
        """NLL (the loss) against iteration. Single run: one line per optimizer.
        Grid search: one line per start, exploded starts in grey, the best start in black."""
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        seen = set()
        for h in sorted(history, key=lambda h: h["label"] == "best"):
            v = np.asarray(h["values"], dtype=np.float64)
            it = h["start"] + np.arange(len(v))
            ax.plot(it, v, label=None if h["label"] in seen else h["label"], **self.LOSS_STYLE.get(h["label"], {}))
            seen.add(h["label"])
        ax.set_yscale("symlog", linthresh=1e2)        # NLL runs from ~1e12 (K not PD) down to negative values
        ax.set_xlabel("iteration")
        ax.set_ylabel("NLL")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        _fig_title(fig, "Loss against iteration")
        path = self.outdir / "loss_history.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[plot] saved {path}")

    def plot(self, post, u1_mean, u1_std, u2_mean, u2_std, u3_mean, u3_std, fem_data):
        """Maps of u_x, u_y, u_z on the plane of `post`: z = 0 ("xy") or y = 0 ("xz")."""
        from data_prep import L, W
        plane = post.plane
        n_test_x, n_test_y = post.n_test_x, post.n_test_y
        ctx = PlotCtx(
            XX=np.asarray(post.x_test).reshape(n_test_x, n_test_y), YY=np.asarray(post.y_test).reshape(n_test_x, n_test_y),
            NX=n_test_x, NY=n_test_y, L=L, a=self.t.a, avg_width=W,           # a=0: straight channel walls
            R_wall=np.asarray(self.t.coord_wall if plane == "xy" else self.t.coord_wall_xz),
            outdir=self.outdir, tag=plane, vlabel=plane[1],
            sparse_pts=None if self.sparse_pts is None else self._near_plane(plane))
        pigp = {"u_x": (np.asarray(u1_mean), np.asarray(u1_std)),
                "u_y": (np.asarray(u2_mean), np.asarray(u2_std)),
                "u_z": (np.asarray(u3_mean), np.asarray(u3_std))}
        plot_all(ctx, pigp, fem_data)

    def _near_plane(self, plane, tol=0.1):
        """Sparse points within tol of the drawn plane, so the maps don't show points from the rest of the pipe."""
        i, j = (1, 2) if plane == "xy" else (2, 1)
        return self.sparse_pts[np.abs(self.sparse_pts[:, j]) < tol][:, [0, i]]

    def show(self):
        """Opens every figure still open (the combined maps of both planes) at once."""
        plt.show()