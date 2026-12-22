from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
import jax.random as jrd
import numpy as np

jax.config.update("jax_enable_x64", True)

DIMS = 2
SHAPES = ("pipe", "sinusoidal")

# 1.) Creating points

## Parameters

L = 2.5
W = 1.0
a = 0.2
F = 12
eta = 1
def width(x):
    """Width of the pipe at position x."""
    return W + 2 * a * jnp.sin(2 * jnp.pi * x / L)
## 1.1) Wall points
n_wall = 31

x_coor_top_wall = jnp.linspace(0, L, n_wall)
y_coor_top_wall = jnp.full_like(x_coor_top_wall, W/2)

u1_top_wall = jnp.zeros_like(x_coor_top_wall)
u1_top_wall = {"id":"u1", "val":u1_top_wall,"xcoord":x_coor_top_wall,"ycoord":y_coor_top_wall}
u2_top_wall = jnp.zeros_like(x_coor_top_wall)
u2_top_wall = {"id":"u2", "val":u2_top_wall,"xcoord":x_coor_top_wall,"ycoord":y_coor_top_wall}

x_coor_bottom_wall = jnp.linspace(0, L, n_wall)
y_coor_bottom_wall = jnp.full_like(x_coor_bottom_wall, -W/2)

u1_bottom_wall = jnp.zeros_like(x_coor_bottom_wall)
u1_bottom_wall = {"id":"u1", "val":u1_bottom_wall,"xcoord":x_coor_bottom_wall,"ycoord":y_coor_bottom_wall}
u2_bottom_wall = jnp.zeros_like(x_coor_bottom_wall)
u2_bottom_wall = {"id":"u2", "val":u2_bottom_wall,"xcoord":x_coor_bottom_wall,"ycoord":y_coor_bottom_wall}

coord_wall = jnp.stack([jnp.concatenate([x_coor_top_wall, x_coor_bottom_wall]),
                        jnp.concatenate([y_coor_top_wall, y_coor_bottom_wall])], axis=1)

u1_wall = {"id":"u1", "val":jnp.concatenate([u1_top_wall["val"], u1_bottom_wall["val"]]), 
           "xcoord":jnp.concatenate([u1_top_wall["xcoord"], u1_bottom_wall["xcoord"]]), 
           "ycoord":jnp.concatenate([u1_top_wall["ycoord"], u1_bottom_wall["ycoord"]])}

u2_wall = {"id":"u2", "val":jnp.concatenate([u2_top_wall["val"], u2_bottom_wall["val"]]), 
           "xcoord":jnp.concatenate([u2_top_wall["xcoord"], u2_bottom_wall["xcoord"]]), 
           "ycoord":jnp.concatenate([u2_top_wall["ycoord"], u2_bottom_wall["ycoord"]])}

u_wall = jnp.concatenate([u1_top_wall["val"], u1_bottom_wall["val"], u2_top_wall["val"], u2_bottom_wall["val"]]) # there are 124 wall points. 32 u1 and 32 u2 on each side of the wall

## 1.2) Interior points (f,s)
n_interior = 337 # for 1180 n_train
# n_interior = 124 #for 541 total n_train

def points_grid(N=n_interior, n_cols=25):
    n_rows = int(jnp.ceil(N / n_cols))                 # 17 -> 340, trim 3
    x_c = (jnp.arange(n_cols) + 0.5) / n_cols * L      # x in [0,L), no duplicate at L
    eta = ((jnp.arange(n_rows) + 0.5) / n_rows - 0.5) * (1 - 2*0.01)
    X, E = jnp.meshgrid(x_c, eta, indexing="ij")
    idx = jnp.round(jnp.linspace(0, n_cols * n_rows - 1, N)).astype(int)   # drop the extra points evenly, not all from the last column
    x = jnp.asarray(X.ravel()[idx])
    return x, E.ravel()[idx]

x_f, y_f = points_grid(N=n_interior, n_cols=25)

coor_interior = jnp.stack([x_f, y_f], axis=1)

u1_f_interior = jnp.full_like(x_f, F)
u2_f_interior = jnp.zeros_like(x_f)

f_interior = jnp.concatenate([u1_f_interior, u2_f_interior]) # there are 680 interior points. 340 u1 and 340 u2
s_interior = jnp.zeros_like(x_f)

f1_interior = {"id":"u1", "val":u1_f_interior, 
           "xcoord":x_f, 
           "ycoord":y_f}

f2_interior = {"id":"u2", "val":u2_f_interior, 
           "xcoord":x_f, 
           "ycoord":y_f}

s_interior = {"id":"s", "val":s_interior, 
           "xcoord":x_f, 
           "ycoord":y_f}



## 1.3) Inlet points (Ru, Rp)

n_inlet = 15

y_coor_inlet = jnp.linspace(-W/2, W/2, n_inlet+2)[1:-1]
x_coor_inlet = jnp.zeros_like(y_coor_inlet)

u1_inlet = jnp.zeros(n_inlet)
u2_inlet = jnp.zeros(n_inlet)
p_inlet = jnp.zeros(n_inlet)

u1_inlet = {"id":"u1", "val":u1_inlet,"xcoord":x_coor_inlet,"ycoord":y_coor_inlet}
u2_inlet = {"id":"u2", "val":u2_inlet,"xcoord":x_coor_inlet,"ycoord":y_coor_inlet}
p_inlet = {"id":"p", "val":p_inlet,"xcoord":x_coor_inlet,"ycoord":y_coor_inlet}

coor_inlet = jnp.stack([x_coor_inlet, y_coor_inlet], axis=1)
Ru_inlet = jnp.concatenate([u1_inlet["val"], u2_inlet["val"]]) # there are 30 inlet points. 15 u1 and 15 u2
Rp_inlet = jnp.concatenate([p_inlet["val"]]) # there are 15 inlet points. 15 p

u1_inlet = {"id":"u1", "val":u1_inlet["val"], 
           "xcoord":x_coor_inlet, 
           "ycoord":y_coor_inlet}

u2_inlet = {"id":"u2", "val":u2_inlet["val"], 
           "xcoord":x_coor_inlet, 
           "ycoord":y_coor_inlet}

p_inlet = {"id":"p", "val":p_inlet["val"], 
           "xcoord":x_coor_inlet,
              "ycoord":y_coor_inlet}

# Sin points 

## 2.1) Wall points: y = ±width(x)/2
x_wall_sin = jnp.linspace(0, L, n_wall)
y_top_sin  =  width(x_wall_sin) / 2
y_bot_sin  = -width(x_wall_sin) / 2

coord_wall_sin = jnp.stack([jnp.concatenate([x_wall_sin, x_wall_sin]),
                            jnp.concatenate([y_top_sin,  y_bot_sin])], axis=1)

def make_wall(id_):
    return {"id": id_, "val": jnp.zeros(2*n_wall),
            "xcoord": jnp.concatenate([x_wall_sin, x_wall_sin]),
            "ycoord": jnp.concatenate([y_top_sin,  y_bot_sin])}

u1_wall_sin, u2_wall_sin = make_wall("u1"), make_wall("u2")
u_wall_sin = jnp.concatenate([u1_wall_sin["val"], u2_wall_sin["val"]])

def points_grid_sin(N, n_cols=25):
    n_rows = int(jnp.ceil(N / n_cols))
    x_c = (jnp.arange(n_cols) + 0.5) / n_cols * L
    eta = ((jnp.arange(n_rows) + 0.5) / n_rows - 0.5) * (1 - 2*0.01)   # fraction of local width
    X, E = jnp.meshgrid(x_c, eta, indexing="ij")
    Y = E * width(X)                                                   # only change vs. the straight channel
    idx = jnp.round(jnp.linspace(0, n_cols * n_rows - 1, N)).astype(int)   # drop the extra points evenly, not all from the last column
    return jnp.asarray(X.ravel()[idx]), Y.ravel()[idx]

x_f_sin, y_f_sin = points_grid_sin(n_interior, n_cols=25)
f1_interior_sin = {"id": "u1", "val": jnp.full_like(x_f_sin, F), "xcoord": x_f_sin, "ycoord": y_f_sin}
f2_interior_sin = {"id": "u2", "val": jnp.zeros_like(x_f_sin),   "xcoord": x_f_sin, "ycoord": y_f_sin}
s_interior_sin  = {"id": "s",  "val": jnp.zeros_like(x_f_sin),   "xcoord": x_f_sin, "ycoord": y_f_sin}

y_inlet_sin = jnp.linspace(-width(0.0)/2, width(0.0)/2, n_inlet + 2)[1:-1]
x_inlet_sin = jnp.zeros_like(y_inlet_sin)
make_inlet = lambda id_: {"id": id_, "val": jnp.zeros(n_inlet), "xcoord": x_inlet_sin, "ycoord": y_inlet_sin}
u1_inlet_sin, u2_inlet_sin, p_inlet_sin = make_inlet("u1"), make_inlet("u2"), make_inlet("p")

y = jnp.concatenate([
    u_wall,
    u1_inlet["val"],
    u2_inlet["val"],
    p_inlet["val"],
    f1_interior["val"],
    f2_interior["val"],
    s_interior["val"], 
    ])


class DataPrep:
    def __init__(self, shape="sinusoidal", dim=DIMS, verbose=False, n_sparse=0, fem_cache=None):
        g, sfx = globals(), ("_sin" if shape == "sinusoidal" else "")
        self.shape, self.dim, self.verbose, self.y = shape, dim, verbose, y
        self.train = SimpleNamespace(a=a if sfx else 0.0, **{k: g[k + sfx] for k in (
            "u1_wall", "u2_wall", "u1_inlet", "u2_inlet", "p_inlet",
            "f1_interior", "f2_interior", "s_interior", "coord_wall", "points_grid")})
        self.groups = [("u1", 2*n_wall), ("u2", 2*n_wall), ("Ru1", n_inlet), ("Ru2", n_inlet),
                       ("Rp", n_inlet), ("f1", n_interior), ("f2", n_interior), ("s", n_interior)]
        self.sparse_pts = None
        if n_sparse:
            self.use_sparse(n_sparse, fem_cache)

    def use_sparse(self, n, fem_cache, seed=0):
        import fem_stokes
        kx, ky = jrd.split(jrd.PRNGKey(seed))
        xs = jrd.uniform(kx, (n,), minval=0.0, maxval=L)
        ys = jrd.uniform(ky, (n,), minval=-0.49, maxval=0.49) * (W + 2*self.train.a*jnp.sin(2*jnp.pi*xs/L))
        u1, u2, _ = fem_stokes.get(np.asarray(jnp.stack([xs, ys], axis=1)), fem_cache, refit=False,
                                   L=float(L), a=float(self.train.a), avg_width=float(W),
                                   eta=float(eta), body_force_x=float(F), nx=240, ny=64)
        u1, u2 = jnp.asarray(u1), jnp.asarray(u2)
        self.train.u1_wall = {"id": "u1", "val": u1, "xcoord": xs, "ycoord": ys}
        self.train.u2_wall = {"id": "u2", "val": u2, "xcoord": xs, "ycoord": ys}
        self.y = jnp.concatenate([u1, u2, self.y[len(u_wall):]])
        self.groups[:2] = [("u1", n), ("u2", n)]
        self.sparse_pts = np.asarray(jnp.stack([xs, ys], axis=1))