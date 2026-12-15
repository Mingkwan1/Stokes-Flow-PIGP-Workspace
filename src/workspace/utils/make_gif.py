"""Animated GIFs of the PIGP march.

1. build_state_gif   : three colour maps (u_x, u_y, p) per time step.
2. build_profile_gif : the 2x2 velocity-profile figure (u_x at two x, u_y at
                       two x; PIGP + 2 sigma band + FEM) per time step, with
                       one fixed set of axis limits for the whole run.

Every frame of the colour-map GIF uses ONE fixed colour scale for the whole
run, so colour changes in the GIF are real changes in the flow, not a
rescaling from frame to frame:

    u_x : -ux_max ... +ux_max   (ux_max = max |u_x| over all frames)
    u_y : -uy_max ... +uy_max   (uy_max = max |u_y| over all frames)
    p   : global min ... global max over all frames

No training points, no profile/uncertainty panels. Frames are read from the
state_t*.npz files the march writes at every step, so a GIF can also be rebuilt
for an old run without re-running it.

From the main script:
    from utils import make_gif
    make_gif.build_state_gif(OUTDIR, OUTDIR / "evolution.gif", XX=XX, YY=YY,
                             L=L, a=a, avg_width=avg_width)

    make_gif.build_profile_gif(OUTDIR, OUTDIR / "profiles.gif", XX=XX, YY=YY,
                               L=L, a=a, avg_width=avg_width, fem=fem_march)

As a script (run from src/workspace):
    python -m utils.make_gif <run_dir> [--out run.gif] [--fps 10] [--dpi 100]
        [--L 2.5 --a 0.2 --avg-width 1.0 --test-margin 0.98]
        [--max-step N] [--vmax-ux V] [--vmax-uy V] [--frames-dir DIR]
    python -m utils.make_gif <run_dir> --profiles [--out profiles.gif]
        [--x-ux 0.625 1.875] [--x-uy 0.9375 1.5625] [--fem-npz FILE]
        (FEM defaults to <run_dir>/fem_unsteady_reference.npz if it exists)
"""
import argparse
import io
import re
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PIL import Image

from .evolution_plot import _column_at_x


def _state_files(state_dir, max_step=None):
    """[(step, path), ...] of state_t*.npz files, sorted by step."""
    found = []
    for p in Path(state_dir).glob("state_t*.npz"):
        m = re.fullmatch(r"state_t(\d+)\.npz", p.name)
        if m and (max_step is None or int(m.group(1)) <= max_step):
            found.append((int(m.group(1)), p))
    return sorted(found)


def load_states(state_dir, max_step=None):
    """[(step, t, u1, u2, p), ...] sorted by step, from state_t*.npz files."""
    frames = []
    for step, p in _state_files(state_dir, max_step):
        z = np.load(p)
        frames.append((step, float(z["t"]), z["u1"], z["u2"], z["p"]))
    return frames


def _save_gif(images, out_path, fps):
    """Write palette images as a looping GIF, holding the last frame 1.5 s."""
    dur = int(1000 / fps)
    durations = [dur] * (len(images) - 1) + [1500]
    out_path = Path(out_path)
    images[0].save(out_path, save_all=True, append_images=images[1:],
                   duration=durations, loop=0, disposal=2)
    return out_path


def _grid(NX, NY, L, a, avg_width, margin):
    """Same test grid as the march: x uniform, y = eta * local width."""
    x = np.linspace(0.0, L, NX)
    e = np.linspace(-margin, margin, NY) * 0.5
    XX, EE = np.meshgrid(x, e, indexing="ij")
    return XX, EE * (avg_width + 2.0 * a * np.sin(2.0 * np.pi * XX / L))


def _fixed_palette(cmap, p_cmap):
    """ONE 256-colour palette shared by every frame: 120 shades of the u map,
    90 of the p map, 46 greys (black/white/text). A per-frame adaptive palette
    would starve the colour bars on the nearly-white early frames and make
    colours jump between frames."""
    from matplotlib import colormaps
    cols = []
    for name, n in ((cmap, 120), (p_cmap, 90)):
        cm = colormaps[name]
        cols += [tuple(int(round(255 * c)) for c in cm(i / (n - 1))[:3])
                 for i in range(n)]
    cols += [(int(g), int(g), int(g)) for g in np.linspace(0, 255, 46).round()]
    pimg = Image.new("P", (1, 1))
    pimg.putpalette([v for c in cols for v in c])
    return pimg


def _render(frame, XX, YY, xw, wall, scales, cmap, p_cmap, dpi):
    step, t, U1, U2, P = frame
    vx, vy, p_lo, p_hi = scales
    fig = Figure(figsize=(7.5, 9.5), constrained_layout=True)
    axes = fig.subplots(3, 1, sharex=True)
    specs = [(U1, r"$u_x$", -vx, vx, cmap),
             (U2, r"$u_y$", -vy, vy, cmap),
             (P,  r"$p$",   p_lo, p_hi, p_cmap)]
    for ax, (F, label, lo, hi, cm) in zip(axes, specs):
        pc = ax.pcolormesh(XX, YY, np.asarray(F), cmap=cm, vmin=lo, vmax=hi,
                           shading="gouraud")
        ax.plot(xw, wall / 2, "k", lw=1.5)
        ax.plot(xw, -wall / 2, "k", lw=1.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylabel("$y$", fontsize=14)
        ax.tick_params(labelsize=11)
        cb = fig.colorbar(pc, ax=ax, pad=0.02)
        cb.set_label(label, fontsize=14)
        cb.ax.tick_params(labelsize=11)
    axes[-1].set_xlabel("$x$", fontsize=14)
    fig.suptitle(rf"$t = {t:.3f}$", fontsize=16)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_state_gif(state_dir, out_path, *, L, a, avg_width, XX=None, YY=None,
                    test_margin=0.98, fps=10, dpi=100, max_step=None,
                    vmax_ux=None, vmax_uy=None, frames_dir=None,
                    cmap="RdBu_r", p_cmap="viridis"):
    frames = load_states(state_dir, max_step)
    if not frames:
        print(f"[gif] no state_t*.npz files found in {state_dir}")
        return None

    NX, NY = frames[0][2].shape
    if XX is None or YY is None:
        XX, YY = _grid(NX, NY, L, a, avg_width, test_margin)
    XX, YY = np.asarray(XX), np.asarray(YY)
    xw = np.linspace(0.0, L, 400)
    wall = avg_width + 2.0 * a * np.sin(2.0 * np.pi * xw / L)

    # ---- ONE colour scale for the whole run ------------------------------
    vx = vmax_ux or max(float(np.nanmax(np.abs(f[2]))) for f in frames)
    vy = vmax_uy or max(float(np.nanmax(np.abs(f[3]))) for f in frames)
    p_lo = min(float(np.nanmin(f[4])) for f in frames)
    p_hi = max(float(np.nanmax(f[4])) for f in frames)
    vx, vy = max(vx, 1e-12), max(vy, 1e-12)
    if p_hi - p_lo < 1e-12:
        p_lo, p_hi = p_lo - 1e-6, p_hi + 1e-6
    scales = (vx, vy, p_lo, p_hi)
    print(f"[gif] fixed colour scale: u_x +/-{vx:.4f}  u_y +/-{vy:.4f}  "
          f"p [{p_lo:.3f}, {p_hi:.3f}]  ({len(frames)} frames)")

    if frames_dir is not None:
        frames_dir = Path(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

    no_dither = getattr(Image, "Dither", Image).NONE   # dithering would flicker
    shared_palette = _fixed_palette(cmap, p_cmap)
    pal = []
    for fr in frames:
        im = _render(fr, XX, YY, xw, wall, scales, cmap, p_cmap, dpi)
        if frames_dir is not None:
            im.save(frames_dir / f"frame_t{fr[0]:04d}.png")
        pal.append(im.quantize(palette=shared_palette, dither=no_dither))

    out_path = _save_gif(pal, out_path, fps)
    print(f"[gif] {len(pal)} frames (steps {frames[0][0]}..{frames[-1][0]}) "
          f"-> {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    return out_path


# =========================================================== profile GIF
# Font sizes / line widths for the profile GIF only (the static profiles_*.png
# from evolution_plot.plot_profiles is left unchanged).
PROF_FIGSIZE   = (12, 10)
PROF_FS_LABEL  = 28      # axis titles: u^x, u^y, y
PROF_FS_TICK   = 20      # tick values
PROF_FS_PANEL  = 22      # "x = ..." above each panel
PROF_FS_TITLE  = 28      # "t = ..." on top
PROF_FS_LEGEND = 18
PROF_LW        = 3.2     # PIGP and FEM curves
PROF_AXIS_LW   = 2.0     # spines and ticks
PIGP_COLOR     = "#1f4e9c"
FEM_COLOR      = "black"

# (row, col, component, axis label); x positions are passed in the same order
_PROFILE_PANELS = ((0, 0, 0, r"$u^x$"), (1, 0, 0, r"$u^x$"),
                   (0, 1, 1, r"$u^y$"), (1, 1, 1, r"$u^y$"))


def load_profile_states(state_dir, max_step=None):
    """[(step, t, u1, u2, s1, s2), ...] sorted by step. s1 / s2 are None when
    the state file has no u1_std / u2_std (u2_std is only saved by runs made
    after the profile GIF was added)."""
    frames = []
    for step, p in _state_files(state_dir, max_step):
        z = np.load(p)
        frames.append((step, float(z["t"]), z["u1"], z["u2"],
                       z["u1_std"] if "u1_std" in z.files else None,
                       z["u2_std"] if "u2_std" in z.files else None))
    return frames


def load_fem_npz(path):
    """{step: (u1, u2)} from the fem_unsteady_reference.npz cache."""
    d = np.load(path)
    return {int(s): (d[f"u1_{s}"], d[f"u2_{s}"]) for s in d["steps"]}


def _profile_curves(frame, fem, XX, YY, xs, n_sigma, upper_half):
    """Per panel: dict(y, u, band=(lo, hi) or None, fem=(y, u) or None)."""
    step, _, U1, U2, S1, S2 = frame
    out = []
    for (_, _, comp, _), x_t in zip(_PROFILE_PANELS, xs):
        U, S = (U1, S1) if comp == 0 else (U2, S2)
        y, u = _column_at_x(XX, YY, U, x_t)
        m = (y >= 0.0) if upper_half else np.ones(y.shape, dtype=bool)
        cur = {"y": y[m], "u": u[m], "band": None, "fem": None}
        if S is not None:
            _, sd = _column_at_x(XX, YY, S, x_t)
            cur["band"] = (u[m] - n_sigma * sd[m], u[m] + n_sigma * sd[m])
        if fem is not None and step in fem:
            F = np.asarray(fem[step][comp]).reshape(XX.shape)
            yf, uf = _column_at_x(XX, YY, F, x_t)
            mf = (yf >= 0.0) if upper_half else np.ones(yf.shape, dtype=bool)
            cur["fem"] = (yf[mf], uf[mf])
        out.append(cur)
    return out


def _profile_limits(curves_all, pad=0.05):
    """ONE set of axis limits for the whole run: x shared per column (u_x /
    u_y), y shared per row, covering PIGP, its band and FEM in every frame."""
    def _span(arrays):
        v = np.concatenate([np.ravel(a) for a in arrays])
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        d = max(hi - lo, 1e-12) * pad
        return lo - d, hi + d

    xvals, yvals = {0: [], 1: []}, {0: [], 1: []}
    for curves in curves_all:
        for (r, c, _, _), cur in zip(_PROFILE_PANELS, curves):
            xvals[c].append(cur["u"])
            yvals[r].append(cur["y"])
            if cur["band"] is not None:
                xvals[c] += list(cur["band"])
            if cur["fem"] is not None:
                xvals[c].append(cur["fem"][1])
                yvals[r].append(cur["fem"][0])
    return ({c: _span(xvals[c]) for c in (0, 1)},
            {r: _span(yvals[r]) for r in (0, 1)})


def _render_profiles(t, curves, xs, xlim, ylim, handles, dpi):
    fig = Figure(figsize=PROF_FIGSIZE, constrained_layout=True)
    axes = fig.subplots(2, 2, sharex="col", sharey="row")
    for (r, c, _, sym), x_t, cur in zip(_PROFILE_PANELS, xs, curves):
        ax = axes[r][c]
        if cur["band"] is not None:
            ax.fill_betweenx(cur["y"], *cur["band"], color=PIGP_COLOR,
                             alpha=0.25, lw=0, zorder=1)
        if cur["fem"] is not None:
            ax.plot(cur["fem"][1], cur["fem"][0], color=FEM_COLOR, ls="--",
                    lw=PROF_LW, zorder=2)
        ax.plot(cur["u"], cur["y"], color=PIGP_COLOR, lw=PROF_LW, zorder=3)
        ax.set_xlim(*xlim[c])
        ax.set_ylim(*ylim[r])
        ax.set_title(rf"$x = {x_t:g}$", fontsize=PROF_FS_PANEL)
        if r == 1:
            ax.set_xlabel(sym, fontsize=PROF_FS_LABEL)
        if c == 0:
            ax.set_ylabel("$y$", fontsize=PROF_FS_LABEL)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))   # big labels must not overlap
        ax.tick_params(labelsize=PROF_FS_TICK, width=PROF_AXIS_LW, length=7)
        for sp in ax.spines.values():
            sp.set_linewidth(PROF_AXIS_LW)
        ax.grid(alpha=0.25)
    # upper right of the u_x panel stays empty (u_x peaks at the centreline)
    axes[0][0].legend(handles=handles, loc="upper right",
                      fontsize=PROF_FS_LEGEND, framealpha=0.92,
                      handlelength=2.4)
    fig.suptitle(rf"$t = {t:.3f}$", fontsize=PROF_FS_TITLE)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_profile_gif(state_dir, out_path, *, L, a, avg_width, XX=None,
                      YY=None, test_margin=0.98,
                      x_ux=(0.625, 1.875), x_uy=(0.9375, 1.5625),
                      fem=None, n_sigma=2.0, upper_half=True,
                      fps=10, dpi=100, max_step=None, frames_dir=None):
    """GIF of the 2x2 profile figure, one frame per saved time step.

    fem : {step: (u1, u2, ...)} as returned by fem_stokes.get_unsteady
          (fem_march in the main script), or None.
    """
    frames = load_profile_states(state_dir, max_step)
    if not frames:
        print(f"[gif-prof] no state_t*.npz files found in {state_dir}")
        return None
    if any(f[4] is not None for f in frames) and all(f[5] is None for f in frames):
        print("[gif-prof] state files have no u2_std -- u_y bands skipped")

    NX, NY = frames[0][2].shape
    if XX is None or YY is None:
        XX, YY = _grid(NX, NY, L, a, avg_width, test_margin)
    XX, YY = np.asarray(XX), np.asarray(YY)
    xs = (x_ux[0], x_ux[1], x_uy[0], x_uy[1])

    curves_all = [_profile_curves(fr, fem, XX, YY, xs, n_sigma, upper_half)
                  for fr in frames]
    xlim, ylim = _profile_limits(curves_all)
    print(f"[gif-prof] fixed axes: u_x [{xlim[0][0]:.4f}, {xlim[0][1]:.4f}]  "
          f"u_y [{xlim[1][0]:.4f}, {xlim[1][1]:.4f}]  ({len(frames)} frames)")

    # legend is the same on every frame
    handles = [Line2D([], [], color=PIGP_COLOR, lw=PROF_LW, label="PIGP")]
    if any(cur["fem"] is not None for cs in curves_all for cur in cs):
        handles.append(Line2D([], [], color=FEM_COLOR, ls="--", lw=PROF_LW,
                              label="FEM"))
    if any(cur["band"] is not None for cs in curves_all for cur in cs):
        handles.append(Patch(facecolor=PIGP_COLOR, alpha=0.25,
                             label=rf"PIGP $\pm{n_sigma:g}\sigma$"))

    if frames_dir is not None:
        frames_dir = Path(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

    no_dither = getattr(Image, "Dither", Image).NONE
    palette, pal = None, []
    for fr, curves in zip(frames, curves_all):
        im = _render_profiles(fr[1], curves, xs, xlim, ylim, handles, dpi)
        if frames_dir is not None:
            im.save(frames_dir / f"frame_t{fr[0]:04d}.png")
        if palette is None:
            # every frame has the same few colours, so the first frame's
            # palette fits all of them and nothing flickers between frames
            palette = im.quantize(colors=128, dither=no_dither)
            pal.append(palette)
        else:
            pal.append(im.quantize(palette=palette, dither=no_dither))

    out_path = _save_gif(pal, out_path, fps)
    print(f"[gif-prof] {len(pal)} frames (steps {frames[0][0]}..{frames[-1][0]}) "
          f"-> {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    return out_path


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="folder containing state_t*.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--max-step", type=int, default=None)
    ap.add_argument("--L", type=float, default=2.5)
    ap.add_argument("--a", type=float, default=0.2, help="0 for flat plates")
    ap.add_argument("--avg-width", type=float, default=1.0)
    ap.add_argument("--test-margin", type=float, default=0.98,
                    help="0.98 when the run used --fem, else 0.999")
    ap.add_argument("--vmax-ux", type=float, default=None,
                    help="override the automatic +/-ux_max")
    ap.add_argument("--vmax-uy", type=float, default=None,
                    help="override the automatic +/-uy_max")
    ap.add_argument("--frames-dir", default=None,
                    help="also save every frame as a PNG here")
    ap.add_argument("--profiles", action="store_true",
                    help="build the velocity-profile GIF instead of the "
                         "colour-map GIF")
    ap.add_argument("--x-ux", type=float, nargs=2, default=[0.625, 1.875])
    ap.add_argument("--x-uy", type=float, nargs=2, default=[0.9375, 1.5625])
    ap.add_argument("--fem-npz", default=None,
                    help="FEM cache for the profile GIF (default: "
                         "<run_dir>/fem_unsteady_reference.npz if present)")
    A = ap.parse_args()
    if A.profiles:
        fem_path = Path(A.fem_npz) if A.fem_npz else \
            Path(A.run_dir) / "fem_unsteady_reference.npz"
        fem = load_fem_npz(fem_path) if fem_path.exists() else None
        print(f"[gif-prof] FEM: {fem_path if fem is not None else 'none'}")
        build_profile_gif(A.run_dir, A.out or (Path(A.run_dir) / "profiles.gif"),
                          L=A.L, a=A.a, avg_width=A.avg_width,
                          test_margin=A.test_margin,
                          x_ux=tuple(A.x_ux), x_uy=tuple(A.x_uy), fem=fem,
                          fps=A.fps, dpi=A.dpi, max_step=A.max_step,
                          frames_dir=A.frames_dir)
        raise SystemExit
    out = A.out or (Path(A.run_dir) / "evolution.gif")
    build_state_gif(A.run_dir, out, L=A.L, a=A.a, avg_width=A.avg_width,
                    test_margin=A.test_margin, fps=A.fps, dpi=A.dpi,
                    max_step=A.max_step, vmax_ux=A.vmax_ux, vmax_uy=A.vmax_uy,
                    frames_dir=A.frames_dir)