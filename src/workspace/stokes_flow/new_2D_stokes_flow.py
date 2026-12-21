import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
import jax.random as jrd
from pathlib import Path

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt

OUTPUT_DIR = Path("src/workspace/stokes_flow/new_2D_output_exp/N_train1180_sin_1.4_-0.8_nm100_lbfgs200")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Put the name of the hyperparam here

# 1.) Creating points

## Parameters

L = 2.5
W = 1.0
a = 0.1 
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
    x = jnp.asarray(X.ravel()[:N])
    return x, E.ravel()[:N] 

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
    return jnp.asarray(X.ravel()[:N]), Y.ravel()[:N]

x_f_sin, y_f_sin = points_grid_sin(n_interior, n_cols=25)
f1_interior_sin = {"id": "u1", "val": jnp.full_like(x_f_sin, F), "xcoord": x_f_sin, "ycoord": y_f_sin}
f2_interior_sin = {"id": "u2", "val": jnp.zeros_like(x_f_sin),   "xcoord": x_f_sin, "ycoord": y_f_sin}
s_interior_sin  = {"id": "s",  "val": jnp.zeros_like(x_f_sin),   "xcoord": x_f_sin, "ycoord": y_f_sin}

y_inlet_sin = jnp.linspace(-width(0.0)/2, width(0.0)/2, n_inlet + 2)[1:-1]
x_inlet_sin = jnp.zeros_like(y_inlet_sin)
make_inlet = lambda id_: {"id": id_, "val": jnp.zeros(n_inlet), "xcoord": x_inlet_sin, "ycoord": y_inlet_sin}
u1_inlet_sin, u2_inlet_sin, p_inlet_sin = make_inlet("u1"), make_inlet("u2"), make_inlet("p")

# 2.) Creating K Matrix

def rbf(theta, x, y):
    return jnp.exp(
        theta[0]
        - ((x[0] - y[0]) ** 2) / (2.0 * jnp.exp(2.0 * theta[1]))
        - ((x[1] - y[1]) ** 2) / (2.0 * jnp.exp(2.0 * theta[2]))
    )

theta = lambda t, i: jax.lax.dynamic_slice(t, (2*i,), (2,))

theta_init = jnp.array([
    1.2, -1.2, -1.2,   # u1-u1
   1.2, -1.2, -1.2,   # u1-u2  
    1.2, -1.2, -1.2,   # u2-u2
   0.0, -1.2, -1.2,   # u1-p
   0.0, -1.2, -1.2,   # u2-p
    1.2, -1.2, -1.2,   # p-p
])

def build_k_u1u1(u1_wall,u2_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    k_u1u1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u1, X, X)
    return k_u1u1

k_u1u1 = build_k_u1u1(u1_wall,u2_wall,theta_init)

def build_k_u1u2(u1_wall,u2_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    k_u1u2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u2, X, Xp)
    return k_u1u2

k_u1u2 = build_k_u1u2(u1_wall,u2_wall,theta_init)

def build_k_u2u2(u1_wall,u2_wall,theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    k_u2u2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u2u2, X, X)
    return k_u2u2

k_u2u2 = build_k_u2u2(u1_wall,u2_wall,theta_init)

k_uu = jnp.block([
    [k_u1u1, k_u1u2],
    [k_u1u2, k_u2u2],
]) 
# print("K matrix for u-u:")
# print(k_uu.shape)  # Should print (20, 20) for 10
# print(k_uu)  # Print the K matrix for inspection

eL  = jnp.array([L, 0.0])

def build_k_u1Ru1(u1_wall, u1_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    k_u1Ru1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp + eL)
    return k_u1Ru1

k_u1Ru1 = build_k_u1Ru1(u1_wall, u1_inlet, theta_init)

def build_k_u1Ru2(u1_wall, u2_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    k_u1Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp + eL)
    return k_u1Ru2

k_u1Ru2 = build_k_u1Ru2(u1_wall, u2_inlet, theta_init)

def build_k_u2Ru1(u2_wall, u1_inlet, theta):
    X  = jnp.stack([u2_wall["xcoord"],  u2_wall["ycoord"]],  axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    th = theta[3:6]   # u2-u1 shares the u1-u2 hyperparameters
    def gram(f):
            return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_u2Ru1 = gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)
    return k_u2Ru1

k_u2Ru1 = build_k_u2Ru1(u2_wall, u1_inlet, theta_init)

def build_k_u2Ru2(u2_wall, u2_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    k_u2Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp + eL)
    return k_u2Ru2

k_u2Ru2 = build_k_u2Ru2(u2_wall, u2_inlet, theta_init)

k_uRu = jnp.block([
    [k_u1Ru1, k_u1Ru2],
    [k_u2Ru1, k_u2Ru2],
]) 

# print("K matrix for u-Ru:")
# print(k_uRu.shape)  # Should print (20, 20) for 10
# print(k_uRu)  # Print the K matrix for inspection

def build_k_u1Rp(u1_wall, u2_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    k_u1Rp = jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X, Xp) - \
        jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X, Xp + eL)
    return k_u1Rp

def build_k_u2Rp(u2_wall, u2_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    k_u2Rp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp + eL)
    return k_u2Rp

k_uRp = jnp.block([
    [build_k_u1Rp(u1_wall, u2_inlet, theta_init)],
    [build_k_u2Rp(u2_wall, u2_inlet, theta_init)],
    ])
# print(k_up.shape)  # Should print (20, 10) for 10
# print(k_up)  # Should print (20, 10) for 10

def build_k_u1f1(u1_wall, f1_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_dy1 = gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 0]          # ∂k_u1p/∂y[0]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u1  -> (N, M)

    k_u1f1 = dp_dy1 -eta*lap_u
    return k_u1f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u1f2(u1_wall, f2_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du1p = gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 1]          # ∂k_u1p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u2  -> (N, M)

    k_u1f2 = dp_du1p -eta*lap_u
    return k_u1f2

k_u1f2 = build_k_u1f2(u1_wall, f2_interior, theta_init)

def build_k_u2f1(u2_wall, f1_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    theta_u2u1 = theta[3:6] # u2-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du2p = gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 0]          # ∂k_u2p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u1  -> (N, M)

    k_u2f1 = dp_du2p -eta*lap_u
    return k_u2f1

k_u2f1 = build_k_u2f1(u2_wall, f1_interior, theta_init)

def build_k_u2f2(u2_wall, f2_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du2p = gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 1]          # ∂k_u2p/∂y[0]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f2 = dp_du2p -eta*lap_u
    return k_u2f2

k_u2f2 = build_k_u2f2(u2_wall, f2_interior, theta_init)

k_uf = jnp.block([
    [k_u1f1, k_u1f2],
    [k_u2f1, k_u2f2],
])

# print("K matrix for u-f:")
# print(k_uf.shape)  # Should print (20, 20) for 10
# print(k_uf)  # Print the K matrix for inspection

def build_k_u1s(u1_wall, s_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_u1s = gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 1]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u1u1, X, Xp)[..., 0]

    return k_u1s

k_u1s = build_k_u1s(u1_wall, s_interior, theta_init)

def build_k_u2s(u2_wall, s_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_u2s = gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 0]    + \
            gram(jax.grad(rbf, argnums=2))(theta_u2u2, X, Xp)[..., 1]
    return k_u2s

k_u2s = build_k_u2s(u2_wall, s_interior, theta_init)

k_us = jnp.block([
    [k_u1s],
    [k_u2s],
])

# print("K matrix for u-s:")
# print(k_us.shape)  # Should print (20, 20) for 10
# print(k_us)  # Print the K matrix for inspection

def build_k_Ru1Ru1(u1_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    k_Ru1Ru1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1u1, X+ eL, Xp + eL) 
    return k_Ru1Ru1 

def build_k_Ru1Ru2(u1_inlet, u2_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    k_Ru1Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1u2, X+ eL, Xp + eL) 
    return k_Ru1Ru2 

def build_k_Ru2Ru2(u2_inlet, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    k_Ru2Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u2u2, X+ eL, Xp + eL) 
    return k_Ru2Ru2

k_RuRu = jnp.block([
    [build_k_Ru1Ru1(u1_inlet, theta_init), build_k_Ru1Ru2(u1_inlet, u2_inlet, theta_init)],
    [build_k_Ru1Ru2(u1_inlet, u2_inlet, theta_init), build_k_Ru2Ru2(u2_inlet, theta_init)],
])

# print("K matrix for Ru-Ru:")
# print(k_RuRu.shape)  # Should print (20, 20) for 10
# print(k_RuRu)  # Print the K matrix for inspection

def build_k_Ru1Rp(u1_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    k_Ru1Rp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1p, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1p, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1p, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X+ eL, Xp + eL) 
    return k_Ru1Rp 

def build_k_Ru2Rp(u2_inlet, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    k_Ru2Rp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u2p, X+ eL, Xp + eL) 
    return k_Ru2Rp 

k_RuRp = jnp.block([
    [build_k_Ru1Rp(u1_inlet, theta_init)], 
    [build_k_Ru2Rp(u2_inlet, theta_init)],
])

# print("K matrix for Ru-Rp:")
# print(k_RuRp.shape)  # Should print (20, 10) for 10
# print(k_RuRp)  # Print the K matrix for inspection

def build_k_Ru1_f1(u1_inlet, f1_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru1_f1 = (gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 0] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1p, X+eL, Xp)[..., 0] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f1


def build_k_Ru1_f2(u1_inlet, f2_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru1_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1p, X+eL, Xp)[..., 1] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f2


def build_k_Ru2_f1(u2_inlet, f1_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    theta_u2u1 = theta[3:6] # u2-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru2_f1 = (gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 0] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2p, X+eL, Xp)[..., 0] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f1

def build_k_Ru2_f2(u2_inlet, f2_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru2_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2p, X+eL, Xp)[..., 1] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f2

k_Ruf = jnp.block([
    [build_k_Ru1_f1(u1_inlet, f1_interior, theta_init), build_k_Ru1_f2(u1_inlet, f2_interior, theta_init)],
    [build_k_Ru2_f1(u2_inlet, f1_interior, theta_init), build_k_Ru2_f2(u2_inlet, f2_interior, theta_init)],
])

# print("K matrix for Ru-f:")
# print(k_Ruf.shape)  # Should print (20, 20) for 10
# print(k_Ruf)  # Print the K matrix for inspection

def build_k_Ru1s(u1_inlet, s_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Ru1s = (gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u1, X, Xp)[..., 0]) - \
              (gram(jax.grad(rbf, argnums=2))(theta_u1u2, X+eL, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u1, X+eL, Xp)[..., 0])
    return k_Ru1s

def build_k_Ru2s(u2_inlet, s_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Ru2s = (gram(jax.grad(rbf, argnums=2))(theta_u2u2, X, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 0]) - \
              (gram(jax.grad(rbf, argnums=2))(theta_u1u2, X+eL, Xp)[..., 0] + 
              gram(jax.grad(rbf, argnums=2))(theta_u2u2, X+eL, Xp)[..., 1])
    return k_Ru2s

k_Rus = jnp.block([
    [build_k_Ru1s(u1_inlet, s_interior, theta_init)],
    [build_k_Ru2s(u2_inlet, s_interior, theta_init)],
])

def build_k_RpRp(u1_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    theta_pp = theta[15:18] # p-p hyperparameters
    k_RpRp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_pp, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_pp, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_pp, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_pp, X+ eL, Xp + eL) 
    return k_RpRp
k_RpRp = build_k_RpRp(u1_inlet, theta_init)
# print("RpRp K block")
# print(k_RpRp.shape)
# print(k_RpRp)

def build_k_Rp_f1(u1_inlet, f1_interior,theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_pp = theta[15:18] # p-p hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Rp_f1 = (gram(jax.grad(rbf, argnums=2))(theta_pp, X, Xp)[..., 0] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1p, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_pp, X+eL, Xp)[..., 0] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1p, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Rp_f1

def build_k_Rp_f2(u1_inlet, f2_interior,theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u2p = theta[12:15] # u2-p hyperparameters
    theta_pp = theta[15:18] # p-p hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Rp_f2 = (gram(jax.grad(rbf, argnums=2))(theta_pp, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2p, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_pp, X+eL, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2p, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Rp_f2

k_Rpf = jnp.block(
    [
        [build_k_Rp_f1(u1_inlet, f1_interior, theta_init), build_k_Rp_f2(u1_inlet, f2_interior, theta_init)]
    ]
)
# print(k_Rpf.shape)
# print(k_Rpf)

def build_k_Rp_s(u1_inlet, s_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1p = theta[9:12] # u1-up hyperparameters
    theta_u2p = theta[12:15] # u1-up hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Rp_s = (gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 0] + 
                gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 1]) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1p, X+eL, Xp)[..., 0] + 
                gram(jax.grad(rbf, argnums=2))(theta_u2p, X+eL, Xp)[..., 1])
    return k_Rp_s
k_Rps = build_k_Rp_s(u1_inlet, s_interior, theta_init)
# print(k_Rp_s.shape)
# print(k_Rp_s)

def build_k_f1f1(f1_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_pp = theta[15:18] # p-p hyperparams

    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 0), 1, 0))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u1p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 0), 1))(theta_u1p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u1, X, Xp)

    k_f1f1 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f1f1

k_f1f1 = build_k_f1f1(f1_interior, theta_init)

def build_k_f1f2(f1_interior, f2_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u1 hyperparameters
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u2p = theta[12:15] # u1-p hyperparameters
    theta_pp = theta[15:18] # p-p hyperparams
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 1), 1, 0))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u2p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 1), 1))(theta_u1p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u2, X, Xp)

    k_f1f2 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f1f2

def build_k_f2f1(f1_interior, f2_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    theta_u1u2 = theta[3:6] # u1-u1 hyperparameters
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u2p = theta[12:15] # u1-p hyperparameters
    theta_pp = theta[15:18] # p-p hyperparams
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 0), 1, 1))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 1))(theta_u1p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 0), 1))(theta_u2p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u2, X, Xp)

    k_f2f1 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f2f1

def build_k_f2f2(f2_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    theta_u2u2 = theta[6:9] # u1-u1 hyperparameters
    theta_u2p = theta[12:15] # u1-p hyperparameters
    theta_pp = theta[15:18] # p-p hyperparams

    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 1), 1, 1))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 1))(theta_u2p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 1), 1))(theta_u2p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u2u2, X, Xp)

    k_f2f2 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f2f2

k_ff = jnp.block(
    [
        [build_k_f1f1(f1_interior,theta_init),build_k_f1f2(f1_interior,f2_interior,theta_init)],
        [build_k_f2f1(f1_interior,f2_interior,theta_init),build_k_f2f2(f2_interior,theta_init)]
    ]
)
# print(k_ff.shape)
# print(k_ff)

def build_k_f1s(f1_interior, s_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u2p = theta[12:15] # u2-p hyperparameters
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpu  = gram(D(D(rbf, 2, 0), 1, 0))(theta_u1p, X, Xp) + gram(D(D(rbf, 2, 1), 1, 0))(theta_u2p, X, Xp)
    LDp_kuu  = gram(L(D(rbf, 2, 0), 1))(theta_u1u1, X, Xp) + gram(L(D(rbf, 2, 1), 1))(theta_u1u2, X, Xp)

    k_f1s = DDp_kpu - eta * LDp_kuu 
    return k_f1s
def build_k_f2s(f2_interior, s_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    theta_u1p = theta[9:12] # u1-p hyperparameters
    theta_u2p = theta[12:15] # u2-p hyperparameters
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpu  = gram(D(D(rbf, 2, 0), 1, 1))(theta_u1p, X, Xp) + gram(D(D(rbf, 2, 1), 1, 1))(theta_u2p, X, Xp)
    LDp_kuu  = gram(L(D(rbf, 2, 0), 1))(theta_u1u2, X, Xp) + gram(L(D(rbf, 2, 1), 1))(theta_u2u2, X, Xp)

    k_f2s = DDp_kpu - eta * LDp_kuu 
    return k_f2s

k_fs = jnp.block(
    [
        [build_k_f1s(f1_interior, s_interior, theta_init)],
        [build_k_f2s(f2_interior, s_interior, theta_init)]
    ]
)

# print(k_fs.shape)
# print(k_fs)


def build_k_ss(s_interior, theta):
    X = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"]], axis=1)
    theta_u1u1 = theta[0:3] # u1-u1 hyperparameters
    theta_u1u2 = theta[3:6] # u1-u2 hyperparameters
    theta_u2u2 = theta[6:9] # u2-u2 hyperparameters
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kuu  = gram(D(D(rbf, 2, 0), 1, 0))(theta_u1u1, X, Xp) + \
                gram(D(D(rbf, 2, 1), 1, 0))(theta_u1u2, X, Xp) + \
                gram(D(D(rbf, 2, 0), 1, 1))(theta_u1u2, X, Xp) + \
                gram(D(D(rbf, 2, 1), 1, 1))(theta_u2u2, X, Xp)
    k_ss = DDp_kuu 
    return k_ss
k_ss = build_k_ss(s_interior,theta_init)
# print(k_ss.shape)
# print(k_ss)

def _strip(d):
    return {k: v for k, v in d.items() if k != "id"}

@jit
def build_K_jit(u1_wall, u2_wall, u1_inlet, u2_inlet, f1_interior, f2_interior, s_interior, theta):
    k_uu = jnp.block([
    [build_k_u1u1(u1_wall, u1_wall, theta), build_k_u1u2(u1_wall, u2_wall, theta)],
    [build_k_u1u2(u1_wall, u2_wall, theta), build_k_u2u2(u2_wall, u2_wall, theta)],
]) 
    k_uRu = jnp.block([
    [build_k_u1Ru1(u1_wall, u1_inlet, theta),build_k_u1Ru2(u1_wall, u2_inlet, theta)],
    [build_k_u2Ru1(u2_wall, u1_inlet, theta),build_k_u2Ru2(u2_wall, u2_inlet, theta)],
]) 
    k_uRp = jnp.block([
    [build_k_u1Rp(u1_wall, u2_inlet, theta)],
    [build_k_u2Rp(u2_wall, u2_inlet, theta)],
    ])
    k_uf = jnp.block([
    [build_k_u1f1(u1_wall, f1_interior, theta), build_k_u1f2(u1_wall, f2_interior, theta)],
    [build_k_u2f1(u2_wall, f1_interior, theta), build_k_u2f2(u2_wall, f2_interior, theta)],
])
    k_us = jnp.block([
    [build_k_u1s(u1_wall, s_interior, theta)],
    [build_k_u2s(u2_wall, s_interior, theta)],
])
    k_RuRu = jnp.block([
    [build_k_Ru1Ru1(u1_inlet, theta), build_k_Ru1Ru2(u1_inlet, u2_inlet, theta)],
    [build_k_Ru1Ru2(u1_inlet, u2_inlet, theta), build_k_Ru2Ru2(u2_inlet, theta)],
])
    k_RuRp = jnp.block([
    [build_k_Ru1Rp(u1_inlet, theta)], 
    [build_k_Ru2Rp(u2_inlet, theta)],
])
    k_Ruf = jnp.block([
    [build_k_Ru1_f1(u1_inlet, f1_interior, theta), build_k_Ru1_f2(u1_inlet, f2_interior, theta)],
    [build_k_Ru2_f1(u2_inlet, f1_interior, theta), build_k_Ru2_f2(u2_inlet, f2_interior, theta)],
])
    k_Rus = jnp.block([
    [build_k_Ru1s(u1_inlet, s_interior, theta)],
    [build_k_Ru2s(u2_inlet, s_interior, theta)],
    ])
    k_RpRp = build_k_RpRp(u1_inlet, theta)

    k_Rpf = jnp.block(
    [
        [build_k_Rp_f1(u1_inlet, f1_interior, theta), build_k_Rp_f2(u1_inlet, f2_interior, theta)]
    ]
)
    k_Rps = build_k_Rp_s(u1_inlet, s_interior, theta)

    k_ff = jnp.block(
    [
        [build_k_f1f1(f1_interior,theta),build_k_f1f2(f1_interior,f2_interior,theta)],
        [build_k_f2f1(f1_interior,f2_interior,theta),build_k_f2f2(f2_interior,theta)]
    ]
)
    k_fs = jnp.block(
    [
        [build_k_f1s(f1_interior, s_interior, theta)],
        [build_k_f2s(f2_interior, s_interior, theta)]
    ]
)
    k_ss = build_k_ss(s_interior,theta)

    h = [k_uu.shape[0], k_RuRu.shape[0], k_RpRp.shape[0], k_ff.shape[0], k_ss.shape[0]]  # row heights
    w = [k_uu.shape[1], k_RuRu.shape[1], k_RpRp.shape[1], k_ff.shape[1], k_ss.shape[1]]  # column widths

    def Z(i, j):
        return jnp.zeros((h[i], w[j]))
    
    K = jnp.block([
        [k_uu,  k_uRu,   k_uRp,   k_uf,   k_us ],
        [Z(1,0), k_RuRu, k_RuRp,  k_Ruf,  k_Rus],
        [Z(2,0), Z(2,1), k_RpRp,   k_Rpf,   k_Rps ],
        [Z(3,0), Z(3,1), Z(3,2), k_ff,   k_fs ],
        [Z(4,0), Z(4,1), Z(4,2), Z(4,3), k_ss ],
    ])
    return K

def build_K(u1_wall, u2_wall, u1_inlet, u2_inlet,
            f1_interior, f2_interior, s_interior, theta):
    return build_K_jit(*map(_strip, (u1_wall, u2_wall, u1_inlet, u2_inlet,
                                      f1_interior, f2_interior, s_interior)),theta)

jnp.set_printoptions(precision=3, suppress=True, linewidth=320)
# print(K.shape)
# print(K)


### Need to make code that build a K matrix
## The matrix should be a square matrix with the size of every training points combined.

# To know which hyperparams to use, we will tag them with "u1" "u2" "p", then if
# "u1-u1" "u1-u2" "u1-p" "u2-u2" "u2-p" "p-p", we will use the corresponding hyperparams.

# In addition to that, the differential and on which element too will be recognize via a tagging system.
# Firtly, D, Dp, L, Lp
# Secondly, alpha or beta.
# Everything have to be calculated before the numerical calculation started, while in matrix form.
# How do i make a system where u alpha - f beta get recognized immediately?
# Let's make every point a size 3-5 line and then calculate everything and then we can inspect the inside of the K_training matrix
# After that works out, we can train the hyperparameters to get the optimized value.
# Let's finish this by tonight 

# 3.) Optimization

# theta_init = jnp.array([
#     1.2, -1.2, -1.2,   # u1-u1
#    1.2, -1.2, -1.2,   # u1-u2  
#     1.2, -1.2, -1.2,   # u2-u2
#    0.0, -1.2, -1.2,   # u1-p
#    0.0, -1.2, -1.2,   # u2-p
#     1.2, -1.2, -1.2,   # p-p
# ])

theta_init = jnp.array([
    1.4, -0.8, -0.8,   # u1-u1
   1.4, -0.8, -0.8,   # u1-u2  
    1.4, -0.8, -0.8,   # u2-u2
   0.0, -0.8, -0.8,   # u1-p
   0.0, -0.8, -0.8,   # u2-p
    1.4, -0.8, -0.8,   # p-p
])

y = jnp.concatenate([
    u_wall,
    u1_inlet["val"],
    u2_inlet["val"],
    p_inlet["val"],
    f1_interior["val"],
    f2_interior["val"],
    s_interior["val"], 
    ])
# print(y.shape)

ϵ = 1E-5
from jax.scipy.linalg import solve_triangular
@jit
def logGP(theta):
    noise = jnp.ones_like(y)*ϵ
    # K = build_K(u1_wall, u2_wall, u1_inlet, u2_inlet, f1_interior, f2_interior, s_interior, theta = theta)
    K = build_K(u1_wall_sin, u2_wall_sin, u1_inlet_sin, u2_inlet_sin, f1_interior_sin, f2_interior_sin, s_interior_sin, theta = theta)
    K = jnp.triu(K) + jnp.triu(K, 1).T
    L     = jnp.linalg.cholesky(K + jnp.diag(noise))
    v     = solve_triangular(L, y, lower=True)
    n     = len(y)
    nll = 0.5 * jnp.dot(v, v) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * n * jnp.log(2.0 * jnp.pi)
    return jnp.where(jnp.all(jnp.isfinite(L)) & jnp.isfinite(nll), nll, 1e12)

@jit
def logGP_safe(theta):
    K = build_K(u1_wall_sin, u2_wall_sin, u1_inlet_sin, u2_inlet_sin,
                f1_interior_sin, f2_interior_sin, s_interior_sin, theta=theta)
    K = jnp.triu(K) + jnp.triu(K, 1).T + ϵ * jnp.eye(len(y))
    # check PD on a gradient-free copy; if it fails, swap in the identity so the gradient stays finite
    ok = jnp.all(jnp.isfinite(jnp.linalg.cholesky(jax.lax.stop_gradient(K))))
    K = jnp.where(ok, K, jnp.eye(len(y)))
    L = jnp.linalg.cholesky(K)
    v = solve_triangular(L, y, lower=True)
    nll = 0.5 * v @ v + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * len(y) * jnp.log(2 * jnp.pi)
    return jnp.where(ok, nll, jnp.inf)

fun = lambda th: logGP(jax.lax.stop_gradient(th)) 
print(f"This is the initial value of logGP {fun(theta_init)}")

import jaxopt

def run_nelder_mead(init_params, fun, maxiter=500, tol=1e-3):
    iter_count = [0]
    def callback(xk):
        iter_count[0] += 1
        print(f"Nelder-Mead Iteration {iter_count[0]}", flush=True)
    solver = jaxopt.ScipyMinimize(
        fun=fun,
        method="Nelder-Mead",
        tol=tol,
        maxiter=maxiter,
        callback=callback, 
        options={"adaptive": True},
    )
    res = solver.run(init_params)
    return res.params, res.state

def run_lbfgs(init_params, fun, maxiter=200, tol=1e-5):
    solver = jaxopt.LBFGS(
        fun=fun, 
        maxiter=maxiter, 
        tol=tol, 
        stop_if_linesearch_fails=True
    )
    res = solver.run(init_params)
    return res.params, res.state

print(f"Initial value: {float(fun(theta_init)):.4e}")

th, best = theta_init, float(fun(theta_init))

import json

# To run NM on theta_init
# final_params, _ = run_nelder_mead(th, fun, maxiter=500, tol=1e-3)
# print("NM optimization done!")
# with open(f"{OUTPUT_DIR}/hyper_nm.json", "w", newline="") as f:
#     json.dump([float(x) for x in final_params], f)
# # g = jax.grad(logGP)(final_params)    # the params saved to hyper_nm.json
# # print("grad finite:", bool(jnp.all(jnp.isfinite(g))), " max|grad|:", float(jnp.abs(g).max()))

# final_params, _ = run_lbfgs(final_params, logGP_safe, maxiter=200, tol=1e-5)
# print("LBFGS optimization done!")
# with open(f"{OUTPUT_DIR}/hyper_lbfgs.json", "w", newline="") as f:
#     json.dump([float(x) for x in final_params], f)
# with open(f"{OUTPUT_DIR}/hyper.json") as f:
#     final_params = jnp.array(json.load(f))

def grid_search():
    print("grid searching INITIATED!!")
    def theta_grid(alpha, logl):
        return jnp.array([
                alpha, logl, logl,   # u1-u1
                alpha, logl, logl,   # u1-u2  
                alpha, logl, logl,   # u2-u2
                0.0, logl, logl,   # u1-p
                0.0, logl, logl,   # u2-p
                alpha, logl, logl,   # p-p
                ])    
    best = None      # (alpha, logl, nll)
    results = [] 
    for i in range(0, 16, 2):
        print(f"running for alpha = {i*0.1}")
        for j in range(-28,-4,2):
            print(f"running for logl = {j*0.1}")
            alpha, logl = round(i*0.1), round(j*0.1)
            theta_init = theta_grid(alpha, logl)
            nll_before = float(logGP(theta_init))
            theta_nm, _ = run_nelder_mead(theta_init, fun, maxiter=500, tol=1e-3)
            nll_nm = float(logGP(theta_nm))
            theta_l, _ = run_lbfgs(theta_nm, logGP_safe, maxiter=500, tol=1e-3)
            nll_lb = float(logGP(optimized_theta))
            if nll_lb < nll_nm:
                optimized_theta, nll_after = theta_l, nll_lb
            else:                                   # L-BFGS failed or got worse: keep NM
                optimized_theta, nll_after = theta_nm, nll_nm
            run = {
                "alpha": float(alpha),
                "logl": float(logl),
                "nll_before": nll_before,
                "nll_after": nll_after,
                "theta_before": [float(x) for x in theta_init],
                "theta_after": [float(x) for x in optimized_theta],
            }
            results.append(run)
            if best is None or nll_after < best["nll_after"]:
                best = run
            print(f"   nll {nll_before:.2f} -> {nll_after:.2f}   best so far: "
                  f"alpha={best['alpha']:.1f} logl={best['logl']:.1f} nll={best['nll_after']:.2f}")
            with open(f"{OUTPUT_DIR}/grid_search_results.json", "w") as f:
                json.dump({"best": best, "runs": results}, f, indent=2)
    return best, results
best, results = grid_search()

# with open(f"{OUTPUT_DIR}/grid_search_results.json") as f:
#     data = json.load(f)
# final_params = jnp.array(data["best"]["theta_after"])
# theta_init   = jnp.array(data["best"]["theta_before"])

PARAM_BLOCKS = ["u1u1", "u1u2", "u2u2", "u1p", "u2p", "pp"]

# def report_theta(theta):
#     print(f"  {'block':<6}{'gamma':>9}{'lx':>9}{'ly':>9}")
#     for i, name in enumerate(PARAM_BLOCKS):
#         g  = float(theta[3*i])
#         log_lx = float((theta[3*i + 1]))
#         log_ly = float((theta[3*i + 2]))
#         note = ""
#         print(f"  {name:<6}{g:>9.3f}{log_lx:>9.3f}{log_ly:>9.3f}{note}")

# report_theta(final_params)

### POsterior and plotting
## Make Q and K_** matrix

n_test_x, n_test_y = 50, 50
n_test = n_test_x * n_test_y
n_test = 2500

# x_test, y_test = points_grid(N=n_test, n_cols=n_test_x)
x_test, y_test = points_grid_sin(n_test, n_cols=n_test_x)
u1_test = {"id":"u1", 
           "xcoord":x_test, 
           "ycoord":y_test}
u2_test = {"id":"u2", 
            "xcoord":x_test, 
            "ycoord":y_test}

gram = lambda f: jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
pts  = lambda d: jnp.stack([d["xcoord"], d["ycoord"]], axis=1)

def build_Q(theta):
    X1, X2   = pts(u1_test), pts(u2_test)
    # Xw1, Xw2 = pts(u1_wall), pts(u2_wall)
    Xw1, Xw2 = pts(u1_wall_sin), pts(u2_wall_sin)
    k = gram(rbf)
    # k_uu = jnp.block([[k(theta[0:3], X1, Xw1), k(theta[3:6], X1, Xw2)],
    #                   [k(theta[3:6], X2, Xw1), k(theta[6:9], X2, Xw2)]])
    # k_uRu = jnp.block([[build_k_u1Ru1(u1_test, u1_inlet, theta), build_k_u1Ru2(u1_test, u2_inlet, theta)],
    #                    [build_k_u2Ru1(u2_test, u1_inlet, theta), build_k_u2Ru2(u2_test, u2_inlet, theta)]])
    # k_uRp = jnp.block([[build_k_u1Rp(u1_test, p_inlet, theta)],
    #                    [build_k_u2Rp(u2_test, p_inlet, theta)]])
    # k_uf  = jnp.block([[build_k_u1f1(u1_test, f1_interior, theta), build_k_u1f2(u1_test, f2_interior, theta)],
    #                    [build_k_u2f1(u2_test, f1_interior, theta), build_k_u2f2(u2_test, f2_interior, theta)]])
    # k_us  = jnp.block([[build_k_u1s(u1_test, s_interior, theta)],
    #                    [build_k_u2s(u2_test, s_interior, theta)]])
    k_uu = jnp.block([[k(theta[0:3], X1, Xw1), k(theta[3:6], X1, Xw2)],
                      [k(theta[3:6], X2, Xw1), k(theta[6:9], X2, Xw2)]])
    k_uRu = jnp.block([[build_k_u1Ru1(u1_test, u1_inlet_sin, theta), build_k_u1Ru2(u1_test, u2_inlet_sin, theta)],
                       [build_k_u2Ru1(u2_test, u1_inlet_sin, theta), build_k_u2Ru2(u2_test, u2_inlet_sin, theta)]])
    k_uRp = jnp.block([[build_k_u1Rp(u1_test, p_inlet_sin, theta)],
                       [build_k_u2Rp(u2_test, p_inlet_sin, theta)]])
    k_uf  = jnp.block([[build_k_u1f1(u1_test, f1_interior_sin, theta), build_k_u1f2(u1_test, f2_interior_sin, theta)],
                       [build_k_u2f1(u2_test, f1_interior_sin, theta), build_k_u2f2(u2_test, f2_interior_sin, theta)]])
    k_us  = jnp.block([[build_k_u1s(u1_test, s_interior_sin, theta)],
                       [build_k_u2s(u2_test, s_interior_sin, theta)]])
    Q = jnp.block([
            [k_uu,  k_uRu,   k_uRp,   k_uf,   k_us ],
        ])
    return Q

def build_K_startstar(theta):
    X1, X2 = pts(u1_test), pts(u2_test); k = gram(rbf)
    return jnp.block([[k(theta[0:3], X1, X1), k(theta[3:6], X1, X2)],
                      [k(theta[3:6], X2, X1), k(theta[6:9], X2, X2)]])

from jax.scipy.linalg import solve_triangular
def cal_posterior(final_params):
    noise = jnp.ones_like(y)*ϵ
    # K = build_K(u1_wall, u2_wall, u1_inlet, u2_inlet, f1_interior, f2_interior, s_interior, theta = final_params)
    K = build_K(u1_wall_sin, u2_wall_sin, u1_inlet_sin, u2_inlet_sin, f1_interior_sin, f2_interior_sin, s_interior_sin, theta = final_params)
    K = jnp.triu(K) + jnp.triu(K, 1).T
    print("min eig K:", float(jnp.linalg.eigvalsh(K).min()), " ϵ =", ϵ)
    Q = build_Q(theta = final_params)
    L     = jnp.linalg.cholesky(K + jnp.diag(noise))
    assert jnp.all(jnp.isfinite(L)), "Cholesky failed: K + ϵI is not positive definite"
    K_starstar = build_K_startstar(theta = final_params) 
    # α = K \ δ f = L^t \ (L | δ f)
    α = jnp.linalg.solve(L.transpose(), jnp.linalg.solve(L, y))
    
    # μpost = μ(x*) + (K*)^t K \ δy(x) = μ(x*) + (K*)^t . α
    μpost = Q @ α
    # Kpost = K** - (K*)^t K | K* 
    #       = K** - W
    # W_ij  = v_i . v_j 
    # v_i   = (L | c_i) ; c_i the i-th column of K*, i-th row of (K*)^t
    V     = solve_triangular(L, Q.T, lower=True)
    Kpost = K_starstar - V.T @ V
    std  = jnp.sqrt(jnp.clip(jnp.diag(Kpost), 0.0))
    n = x_test.shape[0]
    return (μpost[:n], std[:n]), (μpost[n:], std[n:])

import plotting

(u1_mean, u1_std), (u2_mean, u2_std) = cal_posterior(final_params)
assert u1_mean.shape == (n_test_x * n_test_y,)

from pathlib import Path
import plotting
import fem_stokes
import numpy as np

plotting.FIELDS = plotting.FIELDS[:2]         # u_x and u_y only; p isn't computed yet

R_test = np.stack([np.asarray(x_test), np.asarray(y_test)], axis=1)   # (2500, 2), same order as XX.ravel()

f1, f2, fpres = fem_stokes.get(
    R_test, f"{OUTPUT_DIR}/fem_reference.npz",
    refit=False,                       # set True after changing a, F, eta or the grid
    L=float(L), a=float(a), avg_width=float(W),
    eta=float(eta), body_force_x=float(F),
    nx=240, ny=64)
fem_data = {"u_x": f1, "u_y": f2}

ctx = plotting.PlotCtx(
    XX=jnp.asarray(x_test).reshape(n_test_x, n_test_y), YY=jnp.asarray(y_test).reshape(n_test_x, n_test_y),
    NX=n_test_x, NY=n_test_y, L=L, a=a, avg_width=W,           # a=0: straight channel walls
    # R_wall=jnp.asarray(coord_wall), 
    R_wall=jnp.asarray(coord_wall_sin), 
    outdir=Path(f"{OUTPUT_DIR}"), tag="test")

pigp = {"u_x": (jnp.asarray(u1_mean), jnp.asarray(u1_std)),
        "u_y": (jnp.asarray(u2_mean), jnp.asarray(u2_std))}
plotting.plot_all(ctx, pigp,fem_data)
plt.show()

def field_errors(P, F):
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

def save_summary(path, theta_init, theta_opt, pigp_mean, fem, **extra):
    out = {
        "nll_initial":     float(logGP(theta_init)),
        "nll_optimized":   float(logGP(theta_opt)),
        "theta_initial":   [float(x) for x in theta_init],
        "theta_optimized": [float(x) for x in theta_opt],
        "errors_vs_fem":   {k: field_errors(pigp_mean[k], fem[k]) for k in pigp_mean},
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

save_summary(
    f"{OUTPUT_DIR}/report.json",
    theta_init, final_params,
    {"u_x": u1_mean, "u_y": u2_mean},
    {"u_x": f1,      "u_y": f2},
    epsilon=float(ϵ), maxiter=500,        # optional notes about this run
)