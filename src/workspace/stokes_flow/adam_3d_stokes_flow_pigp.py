"""
Fujita (2026) setup for the 3D Stokes flow PIGP (forward problem), thesis Sec. 2.4, 3.1.2, 4.2.1.

Steady Stokes flow in an x-periodic pipe of radius R(x) = width(x) / 2,
width(x) = avg_width + 2 a sin(2 pi x / L).

    uv run python src/workspace/stokes_flow/3d_stokes_flow_pigp_fujita.py                        straight pipe, vs exact Poiseuille
    uv run python src/workspace/stokes_flow/3d_stokes_flow_pigp_fujita.py --geometry sinusoidal  sinusoidal pipe, vs a 3D FEM reference

Setup:
    training points  392 wall, 219 periodic (x = 0), 746 interior on 26 cross-sections
    kernels          4 base kernels u_x-u_x, u_y-u_y, u_z-u_z, p-p (16 hyperparameters, no cross correlations)
    start values     gamma = 0, log l = -0.5
    optimizer        Adam (lr 1e-3) on L = nlp / N, stop when |grad L| < 0.1 twice in a row
The held-out residuals and the velocity error printed during the run are diagnostics only.
"""

### Importing Libraries and Modules
import argparse
import time
from functools import partial
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jrd
import numpy as onp
import optax
from jax.scipy.linalg import solve_triangular

import fem_stokes_3d
import plotting_3d

## Command line

WALL_AMP = {"pipe": 0.0, "sinusoidal": 0.2}               # wall amplitude a per geometry

parser = argparse.ArgumentParser(description="Steady 3D Stokes flow in a periodic pipe with a PIGP.")
parser.add_argument("--geometry", choices=list(WALL_AMP), default="pipe",
                    help="pipe: straight, compared with exact Poiseuille (default); "
                         "sinusoidal: a = 0.2, compared with a 3D FEM reference")
parser.add_argument("--fem-refit", action="store_true",
                    help="re-solve the FEM reference even if a matching cache exists")
args = parser.parse_args()
GEOMETRY = args.geometry

## Output

OUTDIR = Path(__file__).resolve().parent / "output_adam_interior" / GEOMETRY   # next to this script
ERRDIR = OUTDIR / "errors"
ERRDIR.mkdir(parents=True, exist_ok=True)

## Functions

def Product_Squared_Exponential_Kernel(r, rp, theta):
    gamma, log_lx, log_ly, log_lz = theta[0], theta[1], theta[2], theta[3]
    return jnp.exp(gamma - 0.5*((r[0]-rp[0])/jnp.exp(log_lx))**2
                         - 0.5*((r[1]-rp[1])/jnp.exp(log_ly))**2
                         - 0.5*((r[2]-rp[2])/jnp.exp(log_lz))**2)

def u_exact(R):
    """Poiseuille (straight pipe only): u = (F (R0^2 - r^2) / (4 eta), 0, 0)."""
    R  = onp.asarray(R)
    r2 = R[:, 1]**2 + R[:, 2]**2
    ux = float(FBODY[0]) * (float(R0)**2 - r2) / (4 * η)
    return {"u1": ux, "u2": onp.zeros_like(ux), "u3": onp.zeros_like(ux)}

### Setting of the fluid characteristics and wall geometry

def width(x):
    """Width of the pipe at position x."""
    return avg_width + 2 * a * jnp.sin(2 * jnp.pi * x / L)

def radius(x):
    return width(x) / 2

η = 1.0          # Viscosity of the fluid
L = 2.5          # Characteristic Length
avg_width = 1.0  # Average width
a = WALL_AMP[GEOMETRY]           # wall amplitude, set by --geometry
REFERENCE = {"pipe": "exact", "sinusoidal": "fem"}[GEOMETRY]   # what errors are measured against

ΔP = -30.0                                     # Pressure Diff
FBODY = -ΔP/L * jnp.array([1.0, 0.0, 0.0])     # Body force

R0 = radius(0.0)                               # = radius(L)

### Input data

# ---- training points: Fujita (2026) Sec. 4.2.1 -------------------------------
NX_WALL, NT_WALL = 14, 14    # wall: 14 x-positions x 14 half-turn angles, mirrored    -> 392
N_PERIODIC       = 219       # periodic cross-section x = 0                            -> 219
N_SLICES, N_F    = 26, 746   # interior: 26 cross-sections                             -> 746
DISK_MARGIN      = 0.98      # periodic points inside 0.98 R0
F_MARGIN         = 0.98      # interior points inside 0.98 R(x)
SEED             = 42        # random test points only

## Fujita's point layouts (thesis Sec. 4.2.1). The wall points follow the thesis exactly. For the periodic
## and interior points the thesis gives the counts and the layout but not his generator (his code is not
## public), so these match the counts and the layout, not necessarily his exact positions.

GOLDEN_ANGLE = onp.pi * (3.0 - onp.sqrt(5.0))

def disk_points(n, rad, x0):
    """n points spread evenly over the disk of radius rad at x = x0 (Vogel spiral)."""
    j = onp.arange(n)
    rho = rad * onp.sqrt((j + 0.5) / n)
    phi = j * GOLDEN_ANGLE
    return onp.stack([onp.full(n, x0), rho * onp.cos(phi), rho * onp.sin(phi)], axis=-1)

def wall_points(nx, ntheta):
    """2 nx ntheta wall points: x_i = i L / nx, theta_j = j pi / (ntheta - 1), plus the mirrored points (-y, -z).
    As in the thesis, theta = 0 and pi appear in both halves, so 2 nx points are repeated
    (repeated rows only add the constant 1/2 log(eps^2) to the nlp)."""
    X, T = onp.meshgrid(onp.arange(nx) * L / nx, onp.arange(ntheta) * onp.pi / (ntheta - 1), indexing="ij")
    Rx = onp.asarray(radius(X))
    half = onp.stack([X, Rx * onp.cos(T), Rx * onp.sin(T)], axis=-1).reshape(-1, 3)
    return onp.concatenate([half, half * onp.array([1.0, -1.0, -1.0])])

def interior_points(n, nslices, margin):
    """n points on nslices equally spaced cross-sections x_i = (i + 1/2) L / nslices. The number on each
    section is proportional to its area (equal density), spread evenly over r < margin R(x_i)."""
    x = onp.linspace(0.0, L, nslices)
    r = onp.asarray(radius(x))
    share = n * r**2 / onp.sum(r**2)
    counts = onp.floor(share).astype(int)
    counts[onp.argsort(counts - share)[: n - counts.sum()]] += 1      # hand out the remainder
    return onp.concatenate([disk_points(c, margin * ri, xi) for xi, ri, c in zip(x, r, counts)])

## 1.) velocity at boundary (no-slip)
R_wall = jnp.asarray(wall_points(NX_WALL, NT_WALL))

## 2.) + 3.) periodic velocity and pressure, cross-section at x = 0 (vs x = L)
R_disk = jnp.asarray(disk_points(N_PERIODIC, DISK_MARGIN * float(R0), 0.0))
R_dSu = R_disk
R_sp  = R_disk

## 4.) + 5.) governing equations: momentum f and continuity s (same points)
R_f = jnp.asarray(interior_points(N_F, N_SLICES, F_MARGIN))
R_s = R_f

def sample_interior(n, key, margin):
    """n random points inside the pipe (test points): x uniform, uniform over each cross-section disk."""
    kx, kr, kt = jrd.split(key, 3)
    x = jrd.uniform(kx, (n,), minval=0.0, maxval=L)
    r = margin * radius(x) * jnp.sqrt(jrd.uniform(kr, (n,)))
    t = jrd.uniform(kt, (n,), minval=0.0, maxval=2*jnp.pi)
    return jnp.stack([x, r * jnp.cos(t), r * jnp.sin(t)], axis=-1)

### Kernel functions

theta = lambda t, i: jax.lax.dynamic_slice(t, (4*i,), (4,))

# ---- operator combinators (unprimed = slot 0, primed = slot 1) --------------
D    = lambda k, a: None if k is None else (lambda r, rp, t: jax.grad(k, 0)(r, rp, t)[a])
Dp   = lambda k, a: None if k is None else (lambda r, rp, t: jax.grad(k, 1)(r, rp, t)[a])
Lap  = lambda k:    None if k is None else (lambda r, rp, t: jnp.trace(jax.hessian(k, 0)(r, rp, t)))
Lapp = lambda k:    None if k is None else (lambda r, rp, t: jnp.trace(jax.hessian(k, 1)(r, rp, t)))
mul  = lambda c, k: None if k is None else (lambda r, rp, t: c * k(r, rp, t))

def add(*ks):
    ks = [k for k in ks if k is not None]
    if not ks:
        return None
    if len(ks) == 1:
        return ks[0]
    return lambda r, rp, t: sum(k(r, rp, t) for k in ks)

_eL = jnp.array([L, 0.0, 0.0])
S   = lambda k: None if k is None else (lambda r, rp, t: k(r, rp, t) - k(r + _eL, rp, t))
Sp  = lambda k: None if k is None else (lambda r, rp, t: k(r, rp, t) - k(r, rp + _eL, t))

### Base kernels (4 kernels x 4 = 16 parameters; u_a-u_b (a != b) = 0 and u-p = 0, Fujita Sec. 3.1.2)

_k = lambda i: (lambda r, rp, t: Product_Squared_Exponential_Kernel(r, rp, theta(t, i)))

k_uu = [[_k(0), None,  None ],
        [None,  _k(1), None ],
        [None,  None,  _k(2)]]

k_pp = _k(3)

KERNEL_NAMES = ["ux-ux", "uy-uy", "uz-uz", "p-p"]     # theta = 4 blocks of (gamma, log lx, log ly, log lz)

k_up = [None, None, None]
k_pu = [None, None, None]

### Derived kernels

k_u_dsu = lambda a, b: Sp(k_uu[a][b])
k_u_dsp = lambda a:    Sp(k_up[a])
k_uf    = lambda a, b: add(Dp(k_up[a], b), mul(-η, Lapp(k_uu[a][b])))
k_us    = lambda a:    add(*[Dp(k_uu[a][b], b) for b in range(3)])

k_pf    = lambda a: add(Dp(k_pp, a), mul(-η, Lapp(k_pu[a])))
k_ps    =           add(*[Dp(k_pu[b], b) for b in range(3)])

k_dsu_dsu = lambda a, b: Sp(S(k_uu[a][b]))
k_dsu_dsp = lambda a:    Sp(S(k_up[a]))
k_dsu_f   = lambda a, b: S(k_uf(a, b))
k_dsu_s   = lambda a:    S(k_us(a))

k_dsp_dsp = Sp(S(k_pp))
k_dsp_f   = lambda b: S(k_pf(b))
k_dsp_s   = S(k_ps)

k_ff = lambda a, b: add(D(k_pf(b), a), mul(-η, Lap(k_uf(a, b))))
k_fs = lambda a:    add(D(k_ps, a),    mul(-η, Lap(k_us(a))))

k_ss = add(*[D(k_us(a), a) for a in range(3)])

### Kernel Matrix

nu  = lambda a: f"u{a+1}"
nSu = lambda a: f"Su{a+1}"
nf  = lambda a: f"f{a+1}"

kfn = {
    ("u1","u1"): k_uu[0][0],        ("u1","u2"): k_uu[0][1],        ("u1","u3"): k_uu[0][2],
    ("u2","u2"): k_uu[1][1],        ("u2","u3"): k_uu[1][2],
    ("u3","u3"): k_uu[2][2],

    ("u1","Su1"): k_u_dsu(0,0),     ("u1","Su2"): k_u_dsu(0,1),     ("u1","Su3"): k_u_dsu(0,2),
    ("u2","Su1"): k_u_dsu(1,0),     ("u2","Su2"): k_u_dsu(1,1),     ("u2","Su3"): k_u_dsu(1,2),
    ("u3","Su1"): k_u_dsu(2,0),     ("u3","Su2"): k_u_dsu(2,1),     ("u3","Su3"): k_u_dsu(2,2),

    ("u1","Sp"):  k_u_dsp(0),       ("u2","Sp"):  k_u_dsp(1),       ("u3","Sp"):  k_u_dsp(2),

    ("Su1","Su1"): k_dsu_dsu(0,0),  ("Su1","Su2"): k_dsu_dsu(0,1),  ("Su1","Su3"): k_dsu_dsu(0,2),
    ("Su2","Su1"): k_dsu_dsu(1,0),  ("Su2","Su2"): k_dsu_dsu(1,1),  ("Su2","Su3"): k_dsu_dsu(1,2),
    ("Su3","Su1"): k_dsu_dsu(2,0),  ("Su3","Su2"): k_dsu_dsu(2,1),  ("Su3","Su3"): k_dsu_dsu(2,2),

    ("Su1","Sp"):  k_dsu_dsp(0),    ("Su2","Sp"):  k_dsu_dsp(1),    ("Su3","Sp"):  k_dsu_dsp(2),

    ("Sp","Sp"):   k_dsp_dsp,
    ("Sp","f1"):   k_dsp_f(0),      ("Sp","f2"):   k_dsp_f(1),      ("Sp","f3"):   k_dsp_f(2),
    ("Sp","s"):    k_dsp_s,

    ("u1","f1"): k_uf(0,0),         ("u1","f2"): k_uf(0,1),         ("u1","f3"): k_uf(0,2),
    ("u2","f1"): k_uf(1,0),         ("u2","f2"): k_uf(1,1),         ("u2","f3"): k_uf(1,2),
    ("u3","f1"): k_uf(2,0),         ("u3","f2"): k_uf(2,1),         ("u3","f3"): k_uf(2,2),

    ("u1","s"):  k_us(0),           ("u2","s"):  k_us(1),           ("u3","s"):  k_us(2),

    ("Su1","f1"): k_dsu_f(0,0),     ("Su1","f2"): k_dsu_f(0,1),     ("Su1","f3"): k_dsu_f(0,2),
    ("Su2","f1"): k_dsu_f(1,0),     ("Su2","f2"): k_dsu_f(1,1),     ("Su2","f3"): k_dsu_f(1,2),
    ("Su3","f1"): k_dsu_f(2,0),     ("Su3","f2"): k_dsu_f(2,1),     ("Su3","f3"): k_dsu_f(2,2),

    ("Su1","s"):  k_dsu_s(0),       ("Su2","s"):  k_dsu_s(1),       ("Su3","s"):  k_dsu_s(2),

    ("f1","f1"): k_ff(0,0),         ("f1","f2"): k_ff(0,1),         ("f1","f3"): k_ff(0,2),
    ("f2","f1"): k_ff(1,0),         ("f2","f2"): k_ff(1,1),         ("f2","f3"): k_ff(1,2),
    ("f3","f1"): k_ff(2,0),         ("f3","f2"): k_ff(2,1),         ("f3","f3"): k_ff(2,2),

    ("f1","s"):  k_fs(0),           ("f2","s"):  k_fs(1),           ("f3","s"):  k_fs(2),

    ("s","s"):   k_ss,
}

KSTAR = {"u1": k_uu[0][0], "u2": k_uu[1][1], "u3": k_uu[2][2]}   # prior variance at test points

def kmat(k):
    if k is None:
        return lambda R1, R2, t: jnp.zeros((R1.shape[0], R2.shape[0]))
    return jax.vmap(jax.vmap(k, (None, 0, None)), (0, None, None))

def kblock(ki, Ri, kj, Rj, theta):
    if (ki, kj) in kfn:
        return kmat(kfn[(ki, kj)])(Ri, Rj, theta)
    return kmat(kfn[(kj, ki)])(Rj, Ri, theta).T

## Training blocks: (kind, points, values). Order = order of K and y.

n_wall, n_disk = R_wall.shape[0], R_disk.shape[0]

BLOCKS = ([(nu(a),  R_wall, jnp.zeros(n_wall))       for a in range(3)] +   # no-slip
          [(nSu(a), R_dSu,  jnp.zeros(n_disk))       for a in range(3)] +   # u periodic
          [("Sp",   R_sp,   jnp.zeros(n_disk))] +                           # p periodic
          [(nf(a),  R_f,    jnp.full(N_F, FBODY[a])) for a in range(3)] +   # momentum
          [("s",    R_s,    jnp.zeros(N_F))])                               # continuity

y      = jnp.concatenate([v for _, _, v in BLOCKS])
NTRAIN = y.shape[0]

def build_K(theta):
    n = len(BLOCKS)
    rows = [[None]*n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            ki, Ri, _ = BLOCKS[i]
            kj, Rj, _ = BLOCKS[j]
            rows[i][j] = kblock(ki, Ri, kj, Rj, theta)
            rows[j][i] = rows[i][j].T
    return jnp.block(rows)

EPS_JITTER = 1e-3

### Posterior Calculation

@jax.jit
def neg_log_posterior(theta):
    K  = build_K(theta) + (EPS_JITTER**2) * jnp.eye(NTRAIN)
    Lc = jnp.linalg.cholesky(K)
    v  = solve_triangular(Lc, y, lower=True)
    jeffreys_nlp = jnp.sum(theta) 
    nlp = (0.5*jnp.dot(v, v) + jnp.sum(jnp.log(jnp.diag(Lc)))
           + 0.5*NTRAIN*jnp.log(2.0*jnp.pi)) + jeffreys_nlp
    return nlp

### Optimization: Adam (optax)

ADAM_LR      = 1e-3          # learning rate
ADAM_ITER    = 10000          # maximum iterations (raise it, with a longer elapse in run_gpu.sh, if the 0.1 stop is not reached)
GRAD_TOL     = 0.1           # stop when |grad L| < GRAD_TOL twice in a row
PRINT_EVERY  = 25            # progress line interval
DIAG_EVERY   = 100           # diagnostics line interval (0 = off); does not change the optimization
N_CHECK_IN   = 500           # held-out interior points for the diagnostics (not training points)
N_CHECK_WALL = 300           # held-out wall points for the diagnostics

GAMMA_INIT   = 0.0           # initial gamma (A = e^gamma = 1), all 4 kernels
LOG_ELL_INIT = -0.5          # initial log l (l = 0.61), all 4 kernels and 3 axes


def loss(theta):
    """L = nlp / NTRAIN (Fujita: log posterior divided by the number of training data)."""
    return neg_log_posterior(theta) / NTRAIN


def optimize(theta0, diagnose):
    """Adam from theta0. Prints L and |grad L| every PRINT_EVERY iterations and the line
    diagnose(theta)[2] every DIAG_EVERY iterations. Returns (last theta, iterations)."""
    adam = optax.adam(ADAM_LR)

    @jax.jit
    def step(theta, state):
        L, g = jax.value_and_grad(loss)(theta)
        updates, state = adam.update(g, state, theta)
        return optax.apply_updates(theta, updates), state, L, jnp.linalg.norm(g)

    theta, state = theta0, adam.init(theta0)
    n_below, t0 = 0, time.time()
    for it in range(1, ADAM_ITER + 1):
        theta, state, L, gnorm = step(theta, state)          # L, |grad L| before this update
        L, gnorm = float(L), float(gnorm)
        if not onp.isfinite(L):
            raise RuntimeError(f"[Adam] L is not finite at iteration {it}")
        if it % PRINT_EVERY == 0:
            print(f"[Adam] iter {it:5d}   L = {L:.6e}   |grad L| = {gnorm:.3e}   "
                  f"({time.time() - t0:.0f} s)", flush=True)
        if DIAG_EVERY and it % DIAG_EVERY == 0:
            print(f"[Adam]   {diagnose(theta)[2]}", flush=True)
        n_below = n_below + 1 if gnorm < GRAD_TOL else 0
        if n_below == 2:
            print(f"[Adam] stop: |grad L| < {GRAD_TOL} twice in a row", flush=True)
            break
    print(f"[Adam] done: {it} iterations, L = {float(loss(theta)):.6e}", flush=True)
    return theta, it


### Prediction

NX_TEST, NR_TEST = 61, 41    # plane grids: points along x  x  across the pipe
TEST_MARGIN      = 0.98      # plane grids stay inside 0.98 R
N_PROFILE        = 101       # points on each profile line
X_PROFILE        = L / 2     # x position of the profile lines
N_TEST_VOL       = 4000      # random points over the whole volume (error statistics)

# ---- FEM reference (sinusoidal pipe), see fem_stokes_3d.py ---------------------
FEM_DISK_REFS    = 4         # cross-section mesh: 64 wall points per ring, 1024 triangles
FEM_NX           = 64        # slices along x
FEM_CACHE        = OUTDIR / "fem_reference.npz"

@jax.jit
def factorize(th):
    Lc    = jnp.linalg.cholesky(build_K(th) + EPS_JITTER**2 * jnp.eye(NTRAIN))
    alpha = solve_triangular(Lc.T, solve_triangular(Lc, y, lower=True), lower=False)
    return Lc, alpha

@partial(jax.jit, static_argnames=("star",))
def predict(th, Lc, alpha, R_star, star):
    Q     = jnp.concatenate([kblock(star, R_star, kind, R, th) for kind, R, _ in BLOCKS], axis=1)
    mean  = Q @ alpha
    V     = solve_triangular(Lc, Q.T, lower=True)
    prior = jax.vmap(lambda r: KSTAR[star](r, r, th))(R_star)
    std   = jnp.sqrt(jnp.clip(prior - jnp.sum(V**2, axis=0), 0.0))
    return mean, std

@partial(jax.jit, static_argnames=("star",))
def predict_mean(th, alpha, R_star, star):
    """Posterior mean of any training kind at R_star (u1..3, f1..3, s)."""
    Q = jnp.concatenate([kblock(star, R_star, kind, R, th) for kind, R, _ in BLOCKS], axis=1)
    return Q @ alpha

def predict_u(th, Lc, alpha, R_star):
    return {c: tuple(onp.asarray(v) for v in predict(th, Lc, alpha, R_star, c))
            for c in ("u1", "u2", "u3")}

def plane_grid(axis):
    """axis = 1: x-y plane (z = 0);  axis = 2: x-z plane (y = 0)."""
    XX, EE = jnp.meshgrid(jnp.linspace(0.0, L, NX_TEST),
                          jnp.linspace(-TEST_MARGIN, TEST_MARGIN, NR_TEST), indexing="ij")
    HH = EE * radius(XX)
    R  = jnp.zeros(XX.shape + (3,)).at[..., 0].set(XX).at[..., axis].set(HH)
    return onp.asarray(XX), onp.asarray(HH), R.reshape(-1, 3)

def profile_line(axis):
    """Line across the pipe at x = X_PROFILE along y (axis 1) or z (axis 2)."""
    h = jnp.linspace(-1.0, 1.0, N_PROFILE) * radius(X_PROFILE)
    R = jnp.zeros((N_PROFILE, 3)).at[:, 0].set(X_PROFILE).at[:, axis].set(h)
    return onp.asarray(h), R

## Diagnostic

COMPS      = ("u1", "u2", "u3")
COMP_NAME  = {"u1": "u_x", "u2": "u_y", "u3": "u_z"}
STAT_COLS  = ("min", "max", "mean", "mean|.|")

def _stats(e):
    """Statistics over the finite values (NaN = reference point outside the FEM mesh)."""
    e = e[onp.isfinite(e)]
    return {"min": e.min(), "max": e.max(), "mean": e.mean(), "mean|.|": onp.abs(e).mean()}

def error_stats(pred, exact):
    """Per component, two tables against the reference u_ref (exact or FEM):
    absolute error  e     = u_pred - u_ref
    relative error  e_rel = (u_pred - u_ref) / u_ref,  set to 0 where u_ref = 0."""
    absolute, relative = {}, {}
    for c in COMPS:
        e   = pred[c][0] - exact[c]
        nz  = exact[c] != 0
        rel = onp.where(nz, e / onp.where(nz, exact[c], 1.0), 0.0)
        absolute[COMP_NAME[c]] = _stats(e)
        relative[COMP_NAME[c]] = _stats(rel)
    n_skip = int((~onp.isfinite(exact["u1"])).sum())
    note = f"   ({n_skip} points outside the FEM mesh skipped)" if n_skip else ""
    return {"absolute error  e = u_pred - u_ref" + note: absolute,
            "relative error  (u_pred - u_ref) / u_ref   (0 where u_ref = 0)": relative}

def diagnostics(th, R_in, R_wall_out, R_err, ref):
    """Held-out checks (no reference needed) and the velocity error (printed only). Returns (mom, wall, line).
    mom  = rms|f - F| / |F| of the posterior mean at held-out interior points R_in
           (1 or more when the model drifts toward u = 0 everywhere)
    wall = rms|u| / U at held-out wall points R_wall_out, U = |F| R0^2 / (4 eta)
           (grows when the length scales are too long to follow the wall)"""
    _, alpha = factorize(th)
    f_err = sum((predict_mean(th, alpha, R_in, nf(i)) - FBODY[i])**2 for i in range(3))
    u_wall = sum(predict_mean(th, alpha, R_wall_out, nu(i))**2 for i in range(3))
    mom = float(jnp.sqrt(jnp.mean(f_err)) / jnp.linalg.norm(FBODY))
    wall = float(jnp.sqrt(jnp.mean(u_wall)) / (jnp.linalg.norm(FBODY) * R0**2 / (4 * η)))
    vel = "   ".join(f"{COMP_NAME[c]} {onp.nanmean(onp.abs(onp.asarray(predict_mean(th, alpha, R_err, c)) - ref[c])):.3e}"
                     for c in COMPS)
    return mom, wall, f"held-out residual: momentum {mom:.3e}  wall {wall:.3e}   mean |u - u_ref|: {vel}"

def wall_check_points(n, key):
    """n random points on the wall (held-out, not training points)."""
    kx, kt = jrd.split(key)
    x = jrd.uniform(kx, (n,), minval=0.0, maxval=L)
    t = jrd.uniform(kt, (n,), minval=0.0, maxval=2*jnp.pi)
    return jnp.stack([x, radius(x) * jnp.cos(t), radius(x) * jnp.sin(t)], axis=-1)

def residual_stats(th, alpha, R):
    """PDE residuals of the posterior mean: div u and f_a - F_a (no reference needed)."""
    rows = {"div u": onp.asarray(predict_mean(th, alpha, R, "s"))}
    for i in range(3):
        rows[f"f{i+1} - F{i+1}"] = onp.asarray(predict_mean(th, alpha, R, nf(i))) - float(FBODY[i])
    return {"residual of the posterior mean": {k: _stats(v) for k, v in rows.items()}}

def write_report(path, header, sections):
    """sections: [(title, n_points, {table_title: {row: {stat: value}}})]"""
    lines = [f"# {h}" for h in header] + [""]
    for title, n, tables in sections:
        lines.append(f"[{title}]  n = {n}")
        for table_title, rows in tables.items():
            lines.append(f"  {table_title}")
            lines.append(f"  {'':12s}" + "".join(f"{c:>14s}" for c in STAT_COLS))
            for name, st in rows.items():
                lines.append(f"  {name:12s}" + "".join(f"{st[c]:14.6e}" for c in STAT_COLS))
        lines.append("")
    text = "\n".join(lines)
    path.write_text(text)
    print(text)
    print(f"[save] {path}")

## Reference solution

def reference_solutions(point_sets):
    """Reference velocity {"u1", "u2", "u3"} for each named point set.

    pipe       : exact Poiseuille
    sinusoidal : 3D FEM (scikit-fem), solved once for all points together and
                 cached in FEM_CACHE; the cache is reused while the geometry,
                 mesh and points are unchanged.
    """
    if REFERENCE == "exact":
        return {k: u_exact(R) for k, R in point_sets.items()}
    names = list(point_sets)
    sizes = [point_sets[k].shape[0] for k in names]
    allpts = onp.concatenate([onp.asarray(point_sets[k]) for k in names])
    u1, u2, u3, _ = fem_stokes_3d.get(
        allpts, FEM_CACHE, refit=args.fem_refit,
        L=float(L), a=float(a), avg_width=float(avg_width), eta=float(η),
        body_force_x=float(FBODY[0]), disk_refs=FEM_DISK_REFS, nx=FEM_NX)
    out, i = {}, 0
    for k, n in zip(names, sizes):
        out[k] = {"u1": u1[i:i+n], "u2": u2[i:i+n], "u3": u3[i:i+n]}
        i += n
    return out

REF_NAME = {"exact": "exact Poiseuille",
            "fem": f"3D FEM, scikit-fem Taylor-Hood P2/P1, disk_refs = {FEM_DISK_REFS}, nx = {FEM_NX}"}[REFERENCE]
REF_LABEL = {"exact": "Poiseuille", "fem": "FEM"}[REFERENCE]

### Main Driver

if __name__ == "__main__":
    # JAX uses the GPU automatically when a CUDA-enabled jax is installed (jax[cuda12])
    # and the job runs on a GPU node; otherwise it falls back to the CPU.
    print(f"[setup] JAX device: {jax.devices()[0]}   (backend: {jax.default_backend()})")
    if jax.default_backend() == "cpu":
        print("[setup] WARNING: running on the CPU. For the GPU: uv add \"jax[cuda12]\" "
              "and submit the job to a GPU node (see run_gpu.sh).")
    print(f"[setup] reference: {REF_NAME}")
    print(f"[setup] geometry = {GEOMETRY}   a = {a}   R0 = {float(R0):.3f}   F = {float(FBODY[0]):.3f}")
    print(f"[setup] wall {n_wall} pts, periodic {n_disk} pts, interior {N_F} pts "
          f"->  ntrain = {NTRAIN}")
    print(f"[setup] blocks: {[kind for kind, _, _ in BLOCKS]}")
    print(f"[setup] output: {OUTDIR}")

    theta_init = jnp.tile(jnp.array([GAMMA_INIT, LOG_ELL_INIT, LOG_ELL_INIT, LOG_ELL_INIT]), 4)

    t0 = time.time()
    L0 = float(loss(theta_init))
    print(f"[init] L = nlp / N = {L0:.6e}   (compile + 1 eval: {time.time() - t0:.1f} s)")
    if not onp.isfinite(L0):
        raise RuntimeError("Initial K is not positive definite: increase EPS_JITTER.")

    grids = {tag: plane_grid(axis) for axis, tag in [(1, "xy"), (2, "xz")]}
    lines = {tag: profile_line(axis) for axis, tag in [(1, "py"), (2, "pz")]}
    R_vol = sample_interior(N_TEST_VOL, jrd.PRNGKey(SEED + 1), TEST_MARGIN)
    R_in = sample_interior(N_CHECK_IN, jrd.PRNGKey(SEED + 2), TEST_MARGIN)
    R_wall_out = wall_check_points(N_CHECK_WALL, jrd.PRNGKey(SEED + 3))
    ref = reference_solutions({"vol": R_vol,
                               **{t: g[2] for t, g in grids.items()},
                               **{t: ln[1] for t, ln in lines.items()}})
    diagnose = lambda th: diagnostics(th, R_in, R_wall_out, R_vol, ref["vol"])
    print(f"[init] {diagnose(theta_init)[2]}")

    t0 = time.time()
    theta_opt, n_iter = optimize(theta_init, diagnose)
    print(f"[opt] {n_iter} iterations in {time.time() - t0:.1f} s   L = {float(loss(theta_opt)):.6e}")

    th = onp.asarray(theta_opt).reshape(4, 4)
    print(f"{'kernel':>6} {'A=e^g':>10} {'lx':>10} {'ly':>10} {'lz':>10}")
    for nm, (g, lx, ly, lz) in zip(KERNEL_NAMES, th):
        print(f"{nm:>6} {onp.exp(g):10.4f} {onp.exp(lx):10.4f} {onp.exp(ly):10.4f} {onp.exp(lz):10.4f}")

    Lc, alpha = factorize(theta_opt)
    wall_x = onp.linspace(0.0, L, 300)
    wall_r = onp.asarray(radius(jnp.asarray(wall_x)))

    # ---- whole volume: errors -------------------------------------------------
    sections = [("error, volume", N_TEST_VOL,
                 error_stats(predict_u(theta_opt, Lc, alpha, R_vol), ref["vol"]))]

    # ---- planes: x-y (z = 0) and x-z (y = 0) ---------------------------------
    results = {}
    for tag, vlabel in [("xy", "$y$"), ("xz", "$z$")]:
        XX, HH, R = grids[tag]
        pred = predict_u(theta_opt, Lc, alpha, R)
        sections.append((f"error, plane {tag}", R.shape[0], error_stats(pred, ref[tag])))
        plotting_3d.plot_plane(XX, HH, pred, ref[tag], vlabel, wall_x, wall_r,
                               OUTDIR / f"plane_{tag}.png")
        results.update({f"{tag}_X": XX, f"{tag}_H": HH,
                        **{f"{tag}_{c}_mean": m for c, (m, _) in pred.items()},
                        **{f"{tag}_{c}_std": s for c, (_, s) in pred.items()},
                        **{f"{tag}_{c}_ref": ref[tag][c] for c in COMPS}})

    # ---- profiles of u_x across the pipe at x = X_PROFILE ---------------------
    profiles = {}
    for tag, vlabel in [("py", "$y$  ($z = 0$)"), ("pz", "$z$  ($y = 0$)")]:
        h, R = lines[tag]
        m, s = (onp.asarray(v) for v in predict(theta_opt, Lc, alpha, R, "u1"))
        profiles[vlabel] = (h, m, s, ref[tag]["u1"])
    plotting_3d.plot_profiles(profiles, X_PROFILE, OUTDIR / "profiles_ux.png", ref_label=REF_LABEL)

    # ---- PDE residuals (no reference needed) -----------------------------------
    sections.append(("PDE residual, volume", N_TEST_VOL, residual_stats(theta_opt, alpha, R_vol)))

    write_report(ERRDIR / "error_stats.txt", [
        f"geometry = {GEOMETRY}   a = {a}   L = {L}   R0 = {float(R0)}   F = {float(FBODY[0])}",
        f"reference = {REF_NAME}",
        f"ntrain = {NTRAIN}   L = nlp / N = {float(loss(theta_opt)):.6e}   Adam iterations = {n_iter}",
        "columns: min, max, mean of the signed value;  mean|.| = mean of its absolute value",
        "absolute error: u_pred - u_ref;  relative error: (u_pred - u_ref) / u_ref, 0 where u_ref = 0",
        "residual: div u and f_a - F_a of the posterior mean (no reference needed)",
    ], sections)

    onp.savez(OUTDIR / "results.npz", theta_init=onp.asarray(theta_init),
              theta_opt=onp.asarray(theta_opt), **results)
    print(f"[save] {OUTDIR / 'results.npz'}")