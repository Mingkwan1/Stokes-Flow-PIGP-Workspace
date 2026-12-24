import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.colors import TwoSlopeNorm, LogNorm

# Times shown in the evolution images: early, a little later, late. Any number of times,
# each a multiple of DT and <= T_MAX (data_prep.py)
SNAP_TIMES = (0.016, 0.032, 0.32)
FPS = 6                    # frames per second of the gif / mp4 (one frame per test time, see DT_TEST in posterior.py)

SHOW_TITLES = False
FS_CBAR     = 14       # was 24
FS_LEGEND   = 12  

# (mean_key, symbol, diverging) - p uses a sequential map because its sign is
# not physically meaningful: only grad(p) and periodicity are constrained.
FIELDS = [("u_x", r"$u_x$", True),
          ("u_y", r"$u_y$", True)]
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
    ax.set_ylabel("$y$")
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
    ax.set_ylabel("$y$")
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

    panels = [
        (absE, r"$|\Delta|$",  "abs error", "magma", True, ABS_VLIM),
        (relE, "rel. error",   "rel error", "magma", True, REL_VLIM),
    ]
    stats = {
        "max_abs": np.nanmax(absE),
        "rms":     np.sqrt(np.nanmean((P - F)**2)),
        "med_rel": np.median(relE[np.isfinite(relE)]),
        "l2_rel":  np.linalg.norm(P - F) / np.linalg.norm(F),   # e.g. add your own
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
            ctx.save(f, f"{name}_vs_fem")
            plt.close(f)

        fig, axes = plt.subplots(nrow, 4, figsize=(22, 3.6*nrow),
                                 layout="constrained", squeeze=False)
        for r, (name, symbol, div) in enumerate(FIELDS):
            _row_compare(ctx, fig, axes[r], pigp[name][0], fem[name],
                         symbol, name, div)
        combined = "combined_fem"

    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.04)
    ctx.save(fig, combined)
    return fig


class Plotter:
    def __init__(self, data, outdir, verbose=False):
        self.t, self.outdir, self.verbose = data.train, Path(outdir), verbose
        self.sparse_pts = getattr(data, "sparse_pts", None)

    def fem(self, x_test, y_test, times, cache_path):
        """Reference at the test points and test times: {"u_x": (times, points), "u_y": ...}."""
        import fem_stokes
        from data_prep import DT, L, W, F, eta
        steps = np.rint(np.asarray(times) / DT).astype(int)
        if not np.allclose(steps * DT, times, atol=1e-9):
            raise ValueError(f"every test / snapshot time must be a multiple of DT = {DT}")
        R_test = np.stack([np.asarray(x_test), np.asarray(y_test)], axis=1)
        res = fem_stokes.get_unsteady(
            R_test, steps[steps > 0], cache_path,
            refit=False,
            L=float(L), a=float(self.t.a), avg_width=float(W),
            eta=float(eta), rho=1.0, body_force_x=float(F), dt=float(DT),
            nx=120, ny=48)
        zero = np.zeros(len(R_test))                       # t = 0: at rest
        return {k: np.stack([res[n][c] if n > 0 else zero for n in steps]) for c, k in enumerate(("u_x", "u_y"))}

    PROFILES = (("u_x", 0.25), ("u_x", 0.75), ("u_y", 0.375), ("u_y", 0.625))   # (field, x/L) as in the paper's Fig. 5

    def profile_points(self, n=100):
        from data_prep import L, W
        x = np.concatenate([np.full(n, f * L) for _, f in self.PROFILES])
        h = W / 2 + self.t.a * np.sin(2 * np.pi * x / L)
        y = np.tile(np.linspace(0.0, 1.0, n), len(self.PROFILES)) * h
        return x, y

    def profiles(self, x, y, pigp, fem_data, n=100):
        fig, axes = plt.subplots(2, 2, figsize=(7, 6.5), layout="constrained")
        for k, (ax, (field, _)) in enumerate(zip(axes.T.ravel(), self.PROFILES)):
            s = slice(k * n, (k + 1) * n)
            ax.plot(np.asarray(fem_data[field])[s], y[s], color="black", lw=2.2, label="FEM")
            ax.plot(np.asarray(pigp[field][0])[s], y[s], color="#2a9d8f", lw=1.6, label="SP")
            m, sd = np.asarray(pigp[field][0])[s], np.asarray(pigp[field][1])[s]
            ax.fill_betweenx(y[s], m - 2*sd, m + 2*sd, color="#2a9d8f", alpha=0.25, lw=0, label=r"SP $\pm2\sigma$")
            right = field == "u_x"
            ax.text(0.95 if right else 0.05, 0.95, f"$x = {x[s][0]:g}$", transform=ax.transAxes,
                    ha="right" if right else "left", va="top", fontsize=12)
            ax.set_ylim(bottom=0.0)
        for ax in axes[:, 0]:
            ax.set_ylabel("$y$", fontsize=13)
        axes[1, 0].set_xlabel("$u^x$", fontsize=13)
        axes[1, 1].set_xlabel("$u^y$", fontsize=13)
        axes[0, 0].legend(frameon=False, loc="lower left")
        path = self.outdir / "profiles.png"      # at the last snapshot time
        fig.savefig(path, dpi=200)
        print(f"[plot] saved {path}")

    def plot(self, post, u1_mean, u1_std, u2_mean, u2_std, fem_data):
        global FIELDS
        from data_prep import L, W
        FIELDS = FIELDS[:2]         # u_x and u_y only; p isn't computed yet
        n_test_x, n_test_y = post.n_test_x, post.n_test_y
        ctx = PlotCtx(
            XX=np.asarray(post.x_map).reshape(n_test_x, n_test_y), YY=np.asarray(post.y_map).reshape(n_test_x, n_test_y),
            NX=n_test_x, NY=n_test_y, L=float(L), a=self.t.a, avg_width=W,           # a=0: straight channel walls
            R_wall=np.stack([np.asarray(self.t.u1_wall["xcoord"]), np.asarray(self.t.u1_wall["ycoord"])], axis=1),
            outdir=self.outdir, tag="test", sparse_pts=self.sparse_pts)
        pigp = {"u_x": (np.asarray(u1_mean), np.asarray(u1_std)),
                "u_y": (np.asarray(u2_mean), np.asarray(u2_std))}
        plot_all(ctx, pigp, fem_data)

    # ---------------- unsteady plots. pigp: {"u_x": (mean, std), "u_y": ...}, fem: {"u_x": ..., "u_y": ...},
    # ---------------- every array has shape (times, points)

    def _save(self, fig, name):
        path = self.outdir / "plots" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
        print(f"[plot] saved {path}")

    def _movie(self, fig, update, n_frames, name):
        """Draws every frame once, then writes name.gif and name.mp4 (mp4 only if ffmpeg is found)."""
        path = self.outdir / "plots" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        fig.set_layout_engine("none")                      # keep the layout fixed between frames
        frames = []
        for k in range(n_frames):
            update(k)
            fig.canvas.draw()
            im = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            frames.append(im[:im.shape[0]//2*2, :im.shape[1]//2*2].copy())     # mp4 needs even sizes
        plt.close(fig)
        hold = FPS                                         # stay 1 s on the last frame
        gif = [Image.fromarray(f).quantize(256, dither=Image.Dither.NONE) for f in frames]
        gif[0].save(f"{path}.gif", save_all=True, append_images=gif[1:] + [gif[-1]]*hold,
                    duration=int(1000/FPS), loop=0)
        print(f"[plot] saved {path}.gif")
        exe = shutil.which("ffmpeg")
        if exe is None:
            try:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                print("[plot] no ffmpeg, so no mp4. Fix: uv add imageio-ffmpeg")
                return
        h, w = frames[0].shape[:2]
        subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", f"{path}.mp4"],
                       input=b"".join(f.tobytes() for f in frames + [frames[-1]]*hold), check=True)
        print(f"[plot] saved {path}.mp4")

    def _snap_index(self, times):
        return [int(np.argmin(np.abs(np.asarray(times) - t))) for t in SNAP_TIMES]

    def centerline_error(self, times, pigp, fem):
        """Error of u_x on the centerline y = 0 against t."""
        d, F = np.asarray(pigp["u_x"][0]) - fem["u_x"], fem["u_x"]
        k = np.asarray(times) > 0                          # t = 0: the reference is 0, no relative error
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        ax[0].plot(times[k], 100*np.linalg.norm(d[k], axis=1)/np.linalg.norm(F[k], axis=1), "-o", color="#2a9d8f", lw=2, ms=4)
        ax[0].set_ylabel(r"relative $L_2$ error of $u_x$ [%]")
        ax[1].plot(times, np.abs(d).max(axis=1), "-o", color="#d1495b", lw=2, ms=4, label="max")
        ax[1].plot(times, np.abs(d).mean(axis=1), "-o", color="#2a9d8f", lw=2, ms=4, label="mean")
        ax[1].set_ylabel(r"absolute error of $u_x$")
        ax[1].legend(frameon=False)
        for a_ in ax:
            a_.set_yscale("log")
            a_.set_xlabel("$t$")
            a_.grid(alpha=0.25)
        fig.suptitle("Centerline $y = 0$")
        self._save(fig, "centerline_error_vs_t")

    def uncertainty(self, times, pigp, fem):
        """Posterior standard deviation of u_x over the whole channel against t, with the true error next to it."""
        m, sd = (np.asarray(v) for v in pigp["u_x"])
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.plot(times, sd.max(axis=1), "-o", color="#e09f3e", lw=2, ms=4, label=r"$\sigma$, max over the channel")
        ax.plot(times, sd.mean(axis=1), "-o", color="#2a9d8f", lw=2, ms=4, label=r"$\sigma$, mean over the channel")
        ax.plot(times, np.abs(m - fem["u_x"]).mean(axis=1), "--", color="black", lw=1.6, label=r"mean $|\Delta u_x|$ (PIGP - FEM)")
        ax.set_yscale("log")
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"uncertainty of $u_x$")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        self._save(fig, "uncertainty_vs_t")

    def _map_norms(self, P, F):
        v = float(np.abs(F).max()) or 1.0
        e = max(float(np.abs(P - F).max()), 1e-12)
        return TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v), LogNorm(e*1e-3, e), LogNorm(*REL_VLIM)

    @staticmethod
    def _map_rows(p, f):
        d = np.abs(p - f)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(f != 0, d/np.abs(f), np.nan)
        return p, f, d, rel

    @staticmethod
    def _map_title(t, p, f):
        n = np.linalg.norm(f)
        return f"$t = {t:.3f}$\n" + (f"rel $L_2$ = {100*np.linalg.norm(p - f)/n:.1f}%" if n > 0 else "at rest")

    def _map_axes(self, post, ncol):
        from data_prep import L
        shape = (post.n_test_x, post.n_test_y)
        X, Y = (np.asarray(v).reshape(shape) for v in (post.x_map, post.y_map))
        fig, axes = plt.subplots(4, ncol, figsize=(3.7*ncol + 1.6, 8.6), layout="constrained",
                                 sharex=True, sharey=True, squeeze=False)
        for r_, lab in enumerate(("PIGP", "FEM", r"$|\Delta|$", "rel. err.")):
            axes[r_, 0].set_ylabel(f"{lab}\n$y$")
        for a_ in axes.ravel():
            a_.plot(X[:, 0], Y[:, 0], "k", lw=0.9)
            a_.plot(X[:, -1], Y[:, -1], "k", lw=0.9)
            a_.set_aspect("equal")
            a_.set_xlim(0, float(L))
        for a_ in axes[-1]:
            a_.set_xlabel("$x$")
        return fig, axes, X, Y, shape

    def evolution_maps(self, post, times, pigp, fem):
        """One image per velocity: PIGP, FEM, error and relative error (rows) at SNAP_TIMES (columns)."""
        for name, symbol, _ in FIELDS:
            P, F, idx = np.asarray(pigp[name][0]), fem[name], self._snap_index(times)
            norms = self._map_norms(P[idx], F[idx])
            fig, axes, X, Y, shape = self._map_axes(post, len(idx))
            for c, i in enumerate(idx):
                for r_, A in enumerate(self._map_rows(P[i], F[i])):
                    pc = axes[r_, c].pcolormesh(X, Y, A.reshape(shape), shading="gouraud", cmap="RdBu_r" if r_ < 2 else "hot",
                                                norm=norms[max(r_ - 1, 0)])
                    if c == len(idx) - 1 and r_ != 0:
                        fig.colorbar(pc, ax=axes[:2, :] if r_ == 1 else axes[r_, :], pad=0.02, shrink=0.8 if r_ == 1 else 0.9,
                                     label=(symbol, rf"$|\Delta|$ {symbol} (log)", "rel. error (log)")[r_ - 1])
                axes[0, c].set_title(self._map_title(times[i], P[i], F[i]))
            self._save(fig, f"evolution_{name}")

    def evolution_maps_movie(self, post, times, pigp, fem):
        """Same rows as evolution_maps, u_x in the left column and u_y in the right, one frame per test time."""
        fig, axes, X, Y, shape = self._map_axes(post, 2)
        meshes = []
        for c, (name, symbol, _) in enumerate(FIELDS):
            P, F = np.asarray(pigp[name][0]), fem[name]
            norms = self._map_norms(P, F)
            for r_, A in enumerate(self._map_rows(P[-1], F[-1])):
                pc = axes[r_, c].pcolormesh(X, Y, A.reshape(shape), shading="gouraud", cmap="RdBu_r" if r_ < 2 else "hot",
                                            norm=norms[max(r_ - 1, 0)])
                fig.colorbar(pc, ax=axes[r_, c], pad=0.02, shrink=0.9)
                meshes.append((pc, name, r_))
            axes[0, c].set_title(symbol + "\n" + self._map_title(times[-1], P[-1], F[-1]))

        def update(k):
            for pc, name, r_ in meshes:
                pc.set_array(self._map_rows(np.asarray(pigp[name][0])[k], fem[name][k])[r_].reshape(shape))
            for c, (name, symbol, _) in enumerate(FIELDS):
                axes[0, c].set_title(symbol + "\n" + self._map_title(times[k], np.asarray(pigp[name][0])[k], fem[name][k]))
        self._movie(fig, update, len(times), "evolution_maps")

    def _profile_axes(self, x, y, pigp, fem, n):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7.6), layout="constrained")
        for k, (ax, (field, _)) in enumerate(zip(axes.T.ravel(), self.PROFILES)):
            s_ = slice(k*n, (k + 1)*n)
            v = np.concatenate([np.asarray(pigp[field][0])[:, s_].ravel(), fem[field][:, s_].ravel()])
            pad = 0.06*(v.max() - v.min())
            ax.set_xlim(v.min() - pad, v.max() + pad)      # same axes at every time
            ax.set_ylim(0.0, y[s_].max()*1.02)
            ax.set_title(f"$x = {x[s_][0]:g}$", fontsize=11)
            ax.set_xlabel("$u_x$" if field == "u_x" else "$u_y$")
            ax.set_ylabel("$y$")
            ax.grid(alpha=0.25)
        return fig, axes.T.ravel()

    def evolution_profiles(self, x, y, times, pigp, fem, n=100):
        """The four profiles at SNAP_TIMES in one image."""
        fig, axes = self._profile_axes(x, y, pigp, fem, n)
        idx = self._snap_index(times)
        colors = plt.get_cmap("viridis")(np.linspace(0.1, 0.8, len(idx)))
        for k, (ax, (field, _)) in enumerate(zip(axes, self.PROFILES)):
            s_ = slice(k*n, (k + 1)*n)
            for i, c in zip(idx, colors):
                m, sd = (np.asarray(v)[i, s_] for v in pigp[field])
                ax.fill_betweenx(y[s_], m - 2*sd, m + 2*sd, color=c, alpha=0.25, lw=0)
                ax.plot(m, y[s_], color=c, lw=2.4, label=f"$t = {times[i]:.3f}$")
                ax.plot(fem[field][i, s_], y[s_], color="black", lw=1.2, ls="--", label="FEM" if i == idx[-1] else None)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside upper center", ncol=len(l), frameon=False)
        self._save(fig, "evolution_profiles")

    def evolution_profiles_movie(self, x, y, times, pigp, fem, n=100):
        """The four profiles, one frame per test time."""
        fig, axes = self._profile_axes(x, y, pigp, fem, n)
        lines = []
        for k, (ax, (field, _)) in enumerate(zip(axes, self.PROFILES)):
            s_ = slice(k*n, (k + 1)*n)
            f, = ax.plot(fem[field][-1, s_], y[s_], color="black", lw=2.4, label="FEM")
            p, = ax.plot(np.asarray(pigp[field][0])[-1, s_], y[s_], color="#2a9d8f", lw=2.0, ls="--", label="PIGP")
            band = ax.fill_betweenx(y[s_], 0*y[s_], 0*y[s_], color="#2a9d8f", alpha=0.25, lw=0, label=r"PIGP $\pm2\sigma$")
            lines.append((f, p, band, field, s_))
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
        title = fig.suptitle(f"$t = {times[-1]:.3f}$")

        def update(k):
            for f, p, band, field, s_ in lines:
                m, sd = (np.asarray(v)[k, s_] for v in pigp[field])
                f.set_xdata(fem[field][k, s_])
                p.set_xdata(m)
                band.set_data(y[s_], m - 2*sd, m + 2*sd)
            title.set_text(f"$t = {times[k]:.3f}$")
        self._movie(fig, update, len(times), "evolution_profiles")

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
        fig.suptitle("Loss against iteration")
        path = self.outdir / "loss_history.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"[plot] saved {path}")

    def show(self):
        plt.show()