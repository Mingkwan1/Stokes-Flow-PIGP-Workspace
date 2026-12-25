from types import SimpleNamespace

import jax
import jax.numpy as jnp
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)

DIMS = 2
SHAPES = ("pipe", "sinusoidal")

# 1.) Creating points (2D channel, y = -width(x)/2 .. width(x)/2, time is the third coordinate)

## Parameters

L = 2.5
W = 1.0
a = 0.2
F = 12
eta = 1
def width(x, a=a):
    """Width of the channel at position x."""
    return W + 2 * a * jnp.sin(2 * jnp.pi * x / L)

T_MAX = 0.32
DT = 0.0008       # fine time step (reference solution)
N_T = 10          # time levels used for training: T_MAX/N_T, 2*T_MAX/N_T, ..., T_MAX
t_train = jnp.arange(1, N_T + 1) * T_MAX / N_T

n_wall = 20      # per wall
n_inlet = 10
n_interior = 200   # per time level, scattered, different at every level
n_init_x, n_init_y = 16, 15

eL = jnp.array([L, 0.0, 0.0])

def grid(nx, ny, a):
    """nx x ny points at the cell centres, spread over the local width."""
    X, E = jnp.meshgrid((jnp.arange(nx) + 0.5) / nx * L, (jnp.arange(ny) + 0.5) / ny - 0.5, indexing="ij")
    return X.ravel(), (E * width(X, a)).ravel()

def scattered(n, a):
    """n scattered (Halton) points for every time level, a new set at each level."""
    h = jnp.asarray(qmc.Halton(d=2, scramble=True, seed=0).random(n * N_T))
    x = h[:, 0] * L
    return x, (h[:, 1] - 0.5) * 0.98 * width(x, a), jnp.repeat(t_train, n)

def all_times(x, y):
    """Repeat the points (x, y) at every training time."""
    return jnp.tile(x, N_T), jnp.tile(y, N_T), jnp.repeat(t_train, x.size)

def make(id_, x, y, t, val=0.0):
    return {"id": id_, "val": jnp.full(x.size, float(val)), "xcoord": x, "ycoord": y, "time": t}

# The initial points are velocity values, like the wall points, so they go in the same u block of K
def join(p, q):
    return {k: p[k] if k == "id" else jnp.concatenate([p[k], q[k]]) for k in p}


class DataPrep:
    def __init__(self, shape="sinusoidal", dim=DIMS, verbose=False):
        self.shape, self.dim, self.verbose = shape, dim, verbose
        amp = a if shape == "sinusoidal" else 0.0
        t = self.train = SimpleNamespace(a=amp)

        ## 1.1) Wall points (u = 0 at y = +-width/2, every time level)
        x_w = jnp.linspace(0.0, L, n_wall)
        wall = all_times(jnp.concatenate([x_w, x_w]), jnp.concatenate([width(x_w, amp), -width(x_w, amp)]) / 2)

        ## 1.2) Initial points (u = 0 at t = 0)
        x_i, y_i = grid(n_init_x, n_init_y, amp)
        init = (x_i, y_i, jnp.zeros(x_i.size))
        t.u1_init, t.u2_init = make("u1", *init), make("u2", *init)
        t.u1_wall = join(make("u1", *wall), t.u1_init)
        t.u2_wall = join(make("u2", *wall), t.u2_init)

        ## 1.3) Inlet points (Ru, Rp, every time level)
        y_in = jnp.linspace(-0.5, 0.5, n_inlet + 2)[1:-1] * width(0.0, amp)
        inlet = all_times(jnp.zeros(n_inlet), y_in)
        t.u1_inlet, t.u2_inlet, t.p_inlet = make("u1", *inlet), make("u2", *inlet), make("p", *inlet)

        ## 1.4) Interior points (f, s, every time level)
        interior = scattered(n_interior, amp)
        t.f1_interior = make("u1", *interior, val=F)
        t.f2_interior = make("u2", *interior)
        t.s_interior = make("s", *interior)

        self.y = jnp.concatenate([d["val"] for d in (t.u1_wall, t.u2_wall, t.u1_inlet, t.u2_inlet, t.p_inlet,
                                                     t.f1_interior, t.f2_interior, t.s_interior)])
        nw, n0, ni, nf = wall[0].size, x_i.size, inlet[0].size, interior[0].size
        self.groups = [("u1", nw), ("u1_init", n0), ("u2", nw), ("u2_init", n0),
                       ("Ru1", ni), ("Ru2", ni), ("Rp", ni), ("f1", nf), ("f2", nf), ("s", nf)]


# kernel_functions.py builds a few blocks when it is imported, so it needs one default set of points
_t = DataPrep().train
u1_wall, u2_wall, u1_inlet, u2_inlet, p_inlet = _t.u1_wall, _t.u2_wall, _t.u1_inlet, _t.u2_inlet, _t.p_inlet
f1_interior, f2_interior, s_interior = _t.f1_interior, _t.f2_interior, _t.s_interior