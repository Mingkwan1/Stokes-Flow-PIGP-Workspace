import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
import jax.random as jrd
from pathlib import Path

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt

OUTPUT_DIR = Path("src/workspace/stokes_flow/new_output_3D/sin_")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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
def radius(x):
    return width(x)/2
## 1.1) Wall points
n_wall = 20 # 320
n_theta = 16

x_u_b, boundary_theta = jnp.meshgrid(jnp.linspace(0.0, L, n_wall),
                                     jnp.linspace(0.0, 2*jnp.pi, n_theta, endpoint=False),
                                     indexing="ij")
R_wall = jnp.stack([x_u_b,
                    radius(x_u_b) * jnp.cos(boundary_theta),
                    radius(x_u_b) * jnp.sin(boundary_theta)], axis=-1).reshape(-1, 3)
def make_wall_points(id):
    return {
        "id":id, "val": jnp.zeros(R_wall.shape[0]), 
        "xcoord": R_wall[:,0], 
        "ycoord": R_wall[:,1],
        "zcoord": R_wall[:,2],
    }

u1_wall, u2_wall, u3_wall = make_wall_points("u1"),make_wall_points("u2"),make_wall_points("u3")
u_wall = jnp.concatenate([u1_wall["val"], u2_wall["val"], u3_wall["val"]])

## 1.2) Interior points (f,s)
n_interior = 25
n_ring = 4
n_points_ring = 8

def grid_interior(nx, nr, nt, margin=0.99):
    """Structured points inside the pipe: nx stations along x, nr rings, nt angles per ring."""
    x_c = (jnp.arange(nx) + 0.5) / nx * L                    # cell centres, no duplicate at L
    # rings at equal-AREA radii: r_k = sqrt((k+0.5)/nr), so each ring holds the same area
    s   = jnp.sqrt((jnp.arange(nr) + 0.5) / nr) * margin     # fraction of local radius, in (0, margin)
    th  = jnp.arange(nt) * 2*jnp.pi / nt                     # no endpoint: 0 and 2π are the same
    X, S, T = jnp.meshgrid(x_c, s, th, indexing="ij")
    r = S * radius(X)
    return jnp.stack([X, r*jnp.cos(T), r*jnp.sin(T)], axis=-1).reshape(-1, 3)

R_f = grid_interior(n_interior, n_ring, n_points_ring, 0.98)        # (N, 3)
x_f, y_f, z_f = R_f[:, 0], R_f[:, 1], R_f[:, 2]

coor_interior = jnp.stack([x_f, y_f, z_f], axis=1)

u1_f_interior = jnp.full_like(x_f, F)       # body force along x
u2_f_interior = jnp.zeros_like(x_f)
u3_f_interior = jnp.zeros_like(x_f)

f_interior = jnp.concatenate([u1_f_interior, u2_f_interior, u3_f_interior])   # 3N values
s_interior = jnp.zeros_like(x_f)

f1_interior = {"id": "u1", "val": u1_f_interior,
               "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

f2_interior = {"id": "u2", "val": u2_f_interior,
               "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

f3_interior = {"id": "u3", "val": u3_f_interior,
               "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

s_interior = {"id": "s", "val": s_interior,
              "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

## 1.3) Inlet points (Ru, Rp)

NR_DISK = 6
NT_DISK = 8
R0 = radius(0.0)
DISK_MARGIN = 0.98

radial, theta_around_disk = jnp.meshgrid(jnp.linspace(-DISK_MARGIN*R0, DISK_MARGIN*R0, NR_DISK),
                                         jnp.linspace(0.0, jnp.pi, NT_DISK, endpoint=False),
                                         indexing="ij")
R_disk = jnp.stack([jnp.zeros_like(radial),
                    radial * jnp.cos(theta_around_disk),
                    radial * jnp.sin(theta_around_disk)], axis=-1).reshape(-1, 3)
R_dSu = R_disk
R_sp  = R_disk

# inlet points (x = 0) from the disk grid above
x_coor_inlet = R_disk[:, 0]
y_coor_inlet = R_disk[:, 1]
z_coor_inlet = R_disk[:, 2]
n_inlet = R_disk.shape[0]

coor_inlet = jnp.stack([x_coor_inlet, y_coor_inlet, z_coor_inlet], axis=1)

def make_inlet(id_):
    return {"id": id_, "val": jnp.zeros(n_inlet),
            "xcoord": x_coor_inlet, "ycoord": y_coor_inlet, "zcoord": z_coor_inlet}

u1_inlet, u2_inlet, u3_inlet = make_inlet("u1"), make_inlet("u2"), make_inlet("u3")
p_inlet = make_inlet("p")

Ru_inlet = jnp.concatenate([u1_inlet["val"], u2_inlet["val"], u3_inlet["val"]])   # 3 * n_inlet
Rp_inlet = p_inlet["val"]                                                          # n_inlet

eL = jnp.array([L, 0.0, 0.0])    

# 2.) Creating K Matrix

def rbf(theta, x, y):
    return jnp.exp(
        theta[0]
        - ((x[0] - y[0]) ** 2) / (2.0 * jnp.exp(2.0 * theta[1]))
        - ((x[1] - y[1]) ** 2) / (2.0 * jnp.exp(2.0 * theta[2]))
        - ((x[2] - y[2]) ** 2) / (2.0 * jnp.exp(2.0 * theta[3]))
    )

# Forty hyperparams holyshit
theta_init = jnp.array([
    1.2, -1.2, -1.2, -1.2,   # u1-u1 alpha lx ly lz
   1.2, -1.2, -1.2, -1.2,  # u1-u2  
   1.2, -1.2, -1.2, -1.2,  # u1-u3  
    1.2, -1.2, -1.2, -1.2,   # u2-u2
    1.2, -1.2, -1.2, -1.2,   # u2-u3
    1.2, -1.2, -1.2, -1.2,   # u3-u3
   0.0, -1.2, -1.2,-1.2,   # u1-p
   0.0, -1.2, -1.2, -1.2,  # u2-p
   0.0, -1.2, -1.2, -1.2,  # u3-p
    1.2, -1.2, -1.2, -1.2,   # p-p
])

def build_k_u1u1(u1_wall,u2_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    k_u1u1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u1, X, X)
    return k_u1u1

k_u1u1 = build_k_u1u1(u1_wall,u2_wall,theta_init)

def build_k_u1u2(u1_wall,u2_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    k_u1u2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u2, X, Xp)
    return k_u1u2

def build_k_u1u3(u1_wall,u3_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    theta_u1u2 = theta[8:12] # u1-u3 hyperparameters
    k_u1u3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u2, X, Xp)
    return k_u1u3

k_u1u3 = build_k_u1u3(u1_wall,u3_wall,theta_init)

def build_k_u2u2(u1_wall,u2_wall,theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    k_u2u2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u2u2, X, X)
    return k_u2u2

k_u2u2 = build_k_u2u2(u1_wall,u2_wall,theta_init)

def build_k_u2u3(u2_wall,u3_wall,theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    k_u2u3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u2u3, X, Xp)
    return k_u2u3

def build_k_u3u3(u3_wall,theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    k_u3u3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u3u3, X, Xp)
    return k_u3u3

def build_k_u1Ru1(u1_wall, u1_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    k_u1Ru1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp + eL)
    return k_u1Ru1

def build_k_u1Ru2(u1_wall, u2_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    k_u1Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp + eL)
    return k_u1Ru2

def build_k_u1Ru3(u1_wall, u3_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"],  u3_inlet["zcoord"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    k_u1Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X, Xp + eL)
    return k_u1Ru3

def build_k_u2Ru1(u2_wall, u1_inlet, theta):
    X  = jnp.stack([u2_wall["xcoord"],  u2_wall["ycoord"],  u2_wall["zcoord"]],  axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    th = theta[4:8]   # u2-u1 shares the u1-u2 hyperparameters
    def gram(f):
            return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_u2Ru1 = gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)
    return k_u2Ru1

k_u2Ru1 = build_k_u2Ru1(u2_wall, u1_inlet, theta_init)

def build_k_u2Ru2(u2_wall, u2_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    k_u2Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp + eL)
    return k_u2Ru2

def build_k_u2Ru3(u2_wall, u3_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    k_u2Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X, Xp + eL)
    return k_u2Ru3

def build_k_u3Ru1(u3_wall, u1_inlet, theta):
    X  = jnp.stack([u3_wall["xcoord"],  u3_wall["ycoord"],  u3_wall["zcoord"]],  axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    th = theta[8:12]   # u1-u3
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    return gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)

def build_k_u3Ru2(u3_wall, u2_inlet, theta):
    X  = jnp.stack([u3_wall["xcoord"],  u3_wall["ycoord"],  u3_wall["zcoord"]],  axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    th = theta[16:20]  # u2-u3
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    return gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)

def build_k_u3Ru3(u3_wall, u3_inlet, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    k_u3Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X, Xp + eL)
    return k_u3Ru3

def build_k_u1Rp(u1_wall, u2_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([p_inlet["xcoord"], p_inlet["ycoord"], p_inlet["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    k_u1Rp = jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X, Xp) - \
        jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X, Xp + eL)
    return k_u1Rp


def build_k_u2Rp(u2_wall, u2_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([p_inlet["xcoord"], p_inlet["ycoord"], p_inlet["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    k_u2Rp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp + eL)
    return k_u2Rp

def build_k_u3Rp(u3_wall, p_inlet, theta):
    X  = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([p_inlet["xcoord"], p_inlet["ycoord"], p_inlet["zcoord"]], axis=1)
    th = theta[32:36]  # u3-p
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    return gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)

def build_k_u1f1(u1_wall, f1_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_dy1 = gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 0]          # ∂k_u1p/∂y[0]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u1  -> (N, M)

    k_u1f1 = dp_dy1 -eta*lap_u
    return k_u1f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u1f2(u1_wall, f2_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du1p = gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 1]          # ∂k_u1p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u2  -> (N, M)

    k_u1f2 = dp_du1p -eta*lap_u
    return k_u1f2

def build_k_u1f3(u1_wall, f3_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du1p = gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 2]          # ∂k_u1p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u3, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u2  -> (N, M)

    k_u1f3 = dp_du1p -eta*lap_u
    return k_u1f3

def build_k_u2f1(u2_wall, f1_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u1 = theta[4:8] # u2-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_dy1 = gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 0]          # ∂k_u2p/∂y[0]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f1 = dp_dy1 -eta*lap_u
    return k_u2f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u2f2(u2_wall, f2_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_dy1 = gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 1]          # ∂k_u2p/∂y[0]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f2 = dp_dy1 -eta*lap_u
    return k_u2f2

def build_k_u2f3(u2_wall, f3_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du2p = gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 2]          # ∂k_u2p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f3 = dp_du2p -eta*lap_u
    return k_u2f3

def build_k_u3f1(u3_wall, f1_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u1 = theta[8:12] # u3-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_dy1 = gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 0]          # ∂k_u3p/∂y[0]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u3u3  -> (N, M)

    k_u3f1 = dp_dy1 -eta*lap_u
    return k_u3f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u3f2(u3_wall, f2_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u2 = theta[16:20] # u3-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du3p = gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 1]          # ∂k_u3p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u3u2  -> (N, M)

    k_u3f2 = dp_du3p -eta*lap_u
    return k_u3f2

def build_k_u3f3(u3_wall, f3_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    dp_du3p = gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 2]          # ∂k_u3p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u3, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u3u2  -> (N, M)

    k_u3f3 = dp_du3p -eta*lap_u
    return k_u3f3

# k_uf = jnp.block([
#     [k_u1f1, k_u1f2],
#     [k_u2f1, k_u2f2],
# ])

# print("K matrix for u-f:")
# print(k_uf.shape)  # Should print (20, 20) for 10
# print(k_uf)  # Print the K matrix for inspection

def build_k_u1s(u1_wall, s_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_u1s =gram(jax.grad(rbf, argnums=2))(theta_u1u3, X, Xp)[..., 2]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 1]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u1u1, X, Xp)[..., 0]

    return k_u1s

k_u1s = build_k_u1s(u1_wall, s_interior, theta_init)

def build_k_u2s(u2_wall, s_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    theta_u1u2 = theta[4:8] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_u2s =gram(jax.grad(rbf, argnums=2))(theta_u2u3, X, Xp)[..., 2]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u2u2, X, Xp)[..., 1]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 0]

    return k_u2s

def build_k_u3s(u3_wall, s_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    theta_u3u2 = theta[16:20] # u3-u2 hyperparameters
    theta_u1u3 = theta[8:12] # u3-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_u3s =gram(jax.grad(rbf, argnums=2))(theta_u3u3, X, Xp)[..., 2]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u3u2, X, Xp)[..., 1]  + \
            gram(jax.grad(rbf, argnums=2))(theta_u1u3, X, Xp)[..., 0]

    return k_u3s

# print("K matrix for u-s:")
# print(k_us.shape)  # Should print (20, 20) for 10
# print(k_us)  # Print the K matrix for inspection

def build_k_Ru1Ru1(u1_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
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

def build_k_Ru1Ru3(u1_inlet, u3_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    k_Ru1Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1u3, X+ eL, Xp + eL) 
    return k_Ru1Ru3 

def build_k_Ru2Ru2(u2_inlet, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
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

def build_k_Ru2Ru3(u2_inlet, u3_inlet, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    k_Ru2Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u2u3, X+ eL, Xp + eL) 
    return k_Ru2Ru3 


def build_k_Ru3Ru3(u3_inlet, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    k_Ru3Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u3u3, X+ eL, Xp + eL) 
    return k_Ru3Ru3 


k_RuRu = jnp.block([
    [build_k_Ru1Ru1(u1_inlet, theta_init), build_k_Ru1Ru2(u1_inlet, u2_inlet, theta_init)],
    [build_k_Ru1Ru2(u1_inlet, u2_inlet, theta_init), build_k_Ru2Ru2(u2_inlet, theta_init)],
])

# print("K matrix for Ru-Ru:")
# print(k_RuRu.shape)  # Should print (20, 20) for 10
# print(k_RuRu)  # Print the K matrix for inspection

def build_k_Ru1Rp(u1_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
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
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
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

def build_k_Ru3Rp(u3_inlet, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    k_Ru3Rp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3p, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3p, X + eL, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3p, X, Xp + eL) + \
    jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u3p, X+ eL, Xp + eL) 
    return k_Ru3Rp 

k_RuRp = jnp.block([
    [build_k_Ru1Rp(u1_inlet, theta_init)], 
    [build_k_Ru2Rp(u2_inlet, theta_init)],
])

# print("K matrix for Ru-Rp:")
# print(k_RuRp.shape)  # Should print (20, 10) for 10
# print(k_RuRp)  # Print the K matrix for inspection

def build_k_Ru1_f1(u1_inlet, f1_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"],f1_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru1_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1p, X+eL, Xp)[..., 1] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f2

def build_k_Ru1_f3(u1_inlet, f3_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru1_f3 = (gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 2] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u3, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1p, X+eL, Xp)[..., 2] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f3

def build_k_Ru2_f1(u2_inlet, f1_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u1 = theta[4:8] # u2-u1 hyperparameters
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
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru2_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2p, X+eL, Xp)[..., 1] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f2

def build_k_Ru2_f3(u2_inlet, f3_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru2_f3 = (gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 2] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2p, X+eL, Xp)[..., 2] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f3

def build_k_Ru3_f1(u3_inlet, f1_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u1 = theta[8:12] # u3-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru3_f1 = (gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 0] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u1, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u3p, X+eL, Xp)[..., 0] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u1, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru3_f1

def build_k_Ru3_f2(u3_inlet, f2_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u2 = theta[16:20] # u3-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru3_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u2, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u3p, X+eL, Xp)[..., 1] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru3_f2

def build_k_Ru3_f3(u3_inlet, f3_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Ru3_f3 = (gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 2] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u3, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u3p, X+eL, Xp)[..., 2] - 
                        eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru3_f3

k_Ruf = jnp.block([
    [build_k_Ru1_f1(u1_inlet, f1_interior, theta_init), build_k_Ru1_f2(u1_inlet, f2_interior, theta_init)],
    [build_k_Ru2_f1(u2_inlet, f1_interior, theta_init), build_k_Ru2_f2(u2_inlet, f2_interior, theta_init)],
])

def build_k_Ru1s(u1_inlet, s_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u1u3 = theta[8:12] # u1-u2 hyperparameters

    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Ru1s = (gram(jax.grad(rbf, argnums=2))(theta_u1u3, X, Xp)[..., 2] +
            gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u1, X, Xp)[..., 0]) - \
              (gram(jax.grad(rbf, argnums=2))(theta_u1u3, X+eL, Xp)[..., 2] +
               gram(jax.grad(rbf, argnums=2))(theta_u1u2, X+eL, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u1, X+eL, Xp)[..., 0])
    return k_Ru1s

def build_k_Ru2s(u2_inlet, s_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    theta_u2u3 = theta[16:20] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Ru2s = (gram(jax.grad(rbf, argnums=2))(theta_u2u3, X, Xp)[..., 2] +
              gram(jax.grad(rbf, argnums=2))(theta_u2u2, X, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 0]) - \
              (gram(jax.grad(rbf, argnums=2))(theta_u2u3, X+eL, Xp)[..., 2] +
              gram(jax.grad(rbf, argnums=2))(theta_u2u2, X+eL, Xp)[..., 1] +
               gram(jax.grad(rbf, argnums=2))(theta_u1u2, X+eL, Xp)[..., 0])  
    return k_Ru2s

def build_k_Ru3s(u3_inlet, s_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Ru3s = (gram(jax.grad(rbf, argnums=2))(theta_u3u3, X, Xp)[..., 2] + 
              gram(jax.grad(rbf, argnums=2))(theta_u2u3, X, Xp)[..., 1] + 
              gram(jax.grad(rbf, argnums=2))(theta_u1u3, X, Xp)[..., 0]) - \
              (gram(jax.grad(rbf, argnums=2))(theta_u1u3, X+eL, Xp)[..., 0] + 
              gram(jax.grad(rbf, argnums=2))(theta_u2u3, X+eL, Xp)[..., 1] +
              gram(jax.grad(rbf, argnums=2))(theta_u3u3, X+eL, Xp)[..., 2] )
    return k_Ru3s

def build_k_RpRp(u1_inlet, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    theta_pp = theta[36:40] # p-p hyperparameters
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

def build_k_Rp_f1(u1_inlet, f1_interior,theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparameters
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Rp_f2 = (gram(jax.grad(rbf, argnums=2))(theta_pp, X, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2p, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_pp, X+eL, Xp)[..., 1] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2p, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Rp_f2

def build_k_Rp_f3(u1_inlet, f3_interior,theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_Rp_f3 = (gram(jax.grad(rbf, argnums=2))(theta_pp, X, Xp)[..., 2] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3p, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_pp, X+eL, Xp)[..., 2] - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3p, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Rp_f3

k_Rpf = jnp.block(
    [
        [build_k_Rp_f1(u1_inlet, f1_interior, theta_init), build_k_Rp_f2(u1_inlet, f2_interior, theta_init)]
    ]
)
# print(k_Rpf.shape)
# print(k_Rpf)

def build_k_Rp_s(u1_inlet, s_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u1p = theta[24:28] # u1-up hyperparameters
    theta_u2p = theta[28:32] # u2-up hyperparameters
    theta_u3p = theta[32:36] # u3-up hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    k_Rp_s = (gram(jax.grad(rbf, argnums=2))(theta_u1p, X, Xp)[..., 0] + 
                gram(jax.grad(rbf, argnums=2))(theta_u2p, X, Xp)[..., 1] +
                gram(jax.grad(rbf, argnums=2))(theta_u3p, X, Xp)[..., 2]) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1p, X+eL, Xp)[..., 0] + 
                gram(jax.grad(rbf, argnums=2))(theta_u2p, X+eL, Xp)[..., 1] +
                gram(jax.grad(rbf, argnums=2))(theta_u3p, X+eL, Xp)[..., 2])
    return k_Rp_s

k_Rps = build_k_Rp_s(u1_inlet, s_interior, theta_init)
# print(k_Rp_s.shape)
# print(k_Rp_s)

def build_k_f1f1(f1_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams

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
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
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

def build_k_f1f3(f1_interior, f3_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u2 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u3p = theta[32:36] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 2), 1, 0))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u3p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 2), 1))(theta_u1p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u3, X, Xp)

    k_f1f3 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f1f3

def build_k_f2f1(f1_interior, f2_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u1 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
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
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u2u2 = theta[12:16] # u1-u1 hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams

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

def build_k_f2f3(f2_interior, f3_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u3u2 = theta[16:20] # u3-u3 hyperparameters
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 2), 1, 1))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 1))(theta_u3p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 2), 1))(theta_u2p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u3u2, X, Xp)

    k_f2f3 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f2f3

def build_k_f3f1(f1_interior, f3_interior, theta):
    X = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u1 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u3p = theta[32:36] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 0), 1, 2))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 2))(theta_u1p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 0), 1))(theta_u3p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u3, X, Xp)

    k_f3f1 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f3f1

def build_k_f3f2(f2_interior,f3_interior, theta):
    X = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u3p = theta[32:36] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams

    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 1), 1, 2))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 2))(theta_u2p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 1), 1))(theta_u3p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u2u3, X, Xp)

    k_f3f2 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f3f2

def build_k_f3f3(f3_interior, theta):
    X = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpp  = gram(D(D(rbf, 2, 2), 1, 2))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 2))(theta_u3p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 2), 1))(theta_u3p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u3u3, X, Xp)

    k_f3f3 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f3f3

def build_k_f1s(f1_interior, s_interior, theta):
    X  = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"],  s_interior["ycoord"],  s_interior["zcoord"]],  axis=1)
    theta_u1u1, theta_u1u2, theta_u1u3 = theta[0:4], theta[4:8], theta[8:12]
    theta_u1p,  theta_u2p,  theta_u3p  = theta[24:28], theta[28:32], theta[32:36]
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpu = (gram(D(D(rbf, 2, 0), 1, 0))(theta_u1p, X, Xp)
             + gram(D(D(rbf, 2, 1), 1, 0))(theta_u2p, X, Xp)
             + gram(D(D(rbf, 2, 2), 1, 0))(theta_u3p, X, Xp))
    LDp_kuu = (gram(L(D(rbf, 2, 0), 1))(theta_u1u1, X, Xp)
             + gram(L(D(rbf, 2, 1), 1))(theta_u1u2, X, Xp)
             + gram(L(D(rbf, 2, 2), 1))(theta_u1u3, X, Xp))
    return DDp_kpu - eta * LDp_kuu

def build_k_f2s(f2_interior, s_interior, theta):
    X  = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"],  s_interior["ycoord"],  s_interior["zcoord"]],  axis=1)
    theta_u1u2, theta_u2u2, theta_u2u3 = theta[4:8], theta[12:16], theta[16:20]
    theta_u1p,  theta_u2p,  theta_u3p  = theta[24:28], theta[28:32], theta[32:36]
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpu = (gram(D(D(rbf, 2, 0), 1, 1))(theta_u1p, X, Xp)
             + gram(D(D(rbf, 2, 1), 1, 1))(theta_u2p, X, Xp)
             + gram(D(D(rbf, 2, 2), 1, 1))(theta_u3p, X, Xp))
    LDp_kuu = (gram(L(D(rbf, 2, 0), 1))(theta_u1u2, X, Xp)
             + gram(L(D(rbf, 2, 1), 1))(theta_u2u2, X, Xp)
             + gram(L(D(rbf, 2, 2), 1))(theta_u2u3, X, Xp))
    return DDp_kpu - eta * LDp_kuu

def build_k_f3s(f3_interior, s_interior, theta):
    X  = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"],  s_interior["ycoord"],  s_interior["zcoord"]],  axis=1)
    theta_u1u3, theta_u2u3, theta_u3u3 = theta[8:12], theta[16:20], theta[20:24]
    theta_u1p,  theta_u2p,  theta_u3p  = theta[24:28], theta[28:32], theta[32:36]
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def L(f, arg):
        return lambda th, x, y: jnp.trace(jax.hessian(f, argnums=arg)(th, x, y))
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    DDp_kpu = (gram(D(D(rbf, 2, 0), 1, 2))(theta_u1p, X, Xp)
             + gram(D(D(rbf, 2, 1), 1, 2))(theta_u2p, X, Xp)
             + gram(D(D(rbf, 2, 2), 1, 2))(theta_u3p, X, Xp))
    LDp_kuu = (gram(L(D(rbf, 2, 0), 1))(theta_u1u3, X, Xp)
             + gram(L(D(rbf, 2, 1), 1))(theta_u2u3, X, Xp)
             + gram(L(D(rbf, 2, 2), 1))(theta_u3u3, X, Xp))
    return DDp_kpu - eta * LDp_kuu

def build_k_ss(s_interior, theta):
    X = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["zcoord"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    def D(f, arg, i):
        return lambda th, x, y: jax.grad(f, argnums=arg)(th, x, y)[i]
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_ss = gram(D(D(rbf, 2, 0), 1, 0))(theta_u1u1, X, Xp) + gram(D(D(rbf, 2, 1), 1, 1))(theta_u2u2, X, Xp) + gram(D(D(rbf, 2, 2), 1, 2))(theta_u3u3, X, Xp) + \
                gram(D(D(rbf, 2, 1), 1, 0))(theta_u1u2, X, Xp) + gram(D(D(rbf, 2, 0), 1, 1))(theta_u1u2, X, Xp) + \
                gram(D(D(rbf, 2, 2), 1, 0))(theta_u1u3, X, Xp) + gram(D(D(rbf, 2, 0), 1, 2))(theta_u1u3, X, Xp) + \
                gram(D(D(rbf, 2, 2), 1, 1))(theta_u2u3, X, Xp) + gram(D(D(rbf, 2, 1), 1, 2))(theta_u2u3, X, Xp) 
    return k_ss

# print(k_ss.shape)
# print(k_ss)

def build_K(u1_wall, u2_wall, u3_wall, u1_inlet, u2_inlet, u3_inlet, p_inlet,
            f1_interior, f2_interior, f3_interior, s_interior, theta):
    k_uu = jnp.block([
        [build_k_u1u1(u1_wall, u1_wall, theta),   build_k_u1u2(u1_wall, u2_wall, theta),   build_k_u1u3(u1_wall, u3_wall, theta)],
        [build_k_u1u2(u1_wall, u2_wall, theta).T, build_k_u2u2(u2_wall, u2_wall, theta),   build_k_u2u3(u2_wall, u3_wall, theta)],
        [build_k_u1u3(u1_wall, u3_wall, theta).T, build_k_u2u3(u2_wall, u3_wall, theta).T, build_k_u3u3(u3_wall, theta)],
    ])
    k_uRu = jnp.block([
        [build_k_u1Ru1(u1_wall, u1_inlet, theta), build_k_u1Ru2(u1_wall, u2_inlet, theta), build_k_u1Ru3(u1_wall, u3_inlet, theta)],
        [build_k_u2Ru1(u2_wall, u1_inlet, theta), build_k_u2Ru2(u2_wall, u2_inlet, theta), build_k_u2Ru3(u2_wall, u3_inlet, theta)],
        [build_k_u3Ru1(u3_wall, u1_inlet, theta), build_k_u3Ru2(u3_wall, u2_inlet, theta), build_k_u3Ru3(u3_wall, u3_inlet, theta)],
    ])
    k_uRp = jnp.block([
        [build_k_u1Rp(u1_wall, p_inlet, theta)],
        [build_k_u2Rp(u2_wall, p_inlet, theta)],
        [build_k_u3Rp(u3_wall, p_inlet, theta)],
    ])
    k_uf = jnp.block([
        [build_k_u1f1(u1_wall, f1_interior, theta), build_k_u1f2(u1_wall, f2_interior, theta), build_k_u1f3(u1_wall, f3_interior, theta)],
        [build_k_u2f1(u2_wall, f1_interior, theta), build_k_u2f2(u2_wall, f2_interior, theta), build_k_u2f3(u2_wall, f3_interior, theta)],
        [build_k_u3f1(u3_wall, f1_interior, theta), build_k_u3f2(u3_wall, f2_interior, theta), build_k_u3f3(u3_wall, f3_interior, theta)],
    ])
    k_us = jnp.block([
        [build_k_u1s(u1_wall, s_interior, theta)],
        [build_k_u2s(u2_wall, s_interior, theta)],
        [build_k_u3s(u3_wall, s_interior, theta)],
    ])
    k_RuRu = jnp.block([
        [build_k_Ru1Ru1(u1_inlet, theta),             build_k_Ru1Ru2(u1_inlet, u2_inlet, theta),   build_k_Ru1Ru3(u1_inlet, u3_inlet, theta)],
        [build_k_Ru1Ru2(u1_inlet, u2_inlet, theta).T, build_k_Ru2Ru2(u2_inlet, theta),             build_k_Ru2Ru3(u2_inlet, u3_inlet, theta)],
        [build_k_Ru1Ru3(u1_inlet, u3_inlet, theta).T, build_k_Ru2Ru3(u2_inlet, u3_inlet, theta).T, build_k_Ru3Ru3(u3_inlet, theta)],
    ])
    k_RuRp = jnp.block([
        [build_k_Ru1Rp(u1_inlet, theta)],
        [build_k_Ru2Rp(u2_inlet, theta)],
        [build_k_Ru3Rp(u3_inlet, theta)],
    ])
    k_Ruf = jnp.block([
        [build_k_Ru1_f1(u1_inlet, f1_interior, theta), build_k_Ru1_f2(u1_inlet, f2_interior, theta), build_k_Ru1_f3(u1_inlet, f3_interior, theta)],
        [build_k_Ru2_f1(u2_inlet, f1_interior, theta), build_k_Ru2_f2(u2_inlet, f2_interior, theta), build_k_Ru2_f3(u2_inlet, f3_interior, theta)],
        [build_k_Ru3_f1(u3_inlet, f1_interior, theta), build_k_Ru3_f2(u3_inlet, f2_interior, theta), build_k_Ru3_f3(u3_inlet, f3_interior, theta)],
    ])
    k_Rus = jnp.block([
        [build_k_Ru1s(u1_inlet, s_interior, theta)],
        [build_k_Ru2s(u2_inlet, s_interior, theta)],
        [build_k_Ru3s(u3_inlet, s_interior, theta)],
    ])
    k_RpRp = build_k_RpRp(p_inlet, theta)
    k_Rpf = jnp.block([
        [build_k_Rp_f1(p_inlet, f1_interior, theta), build_k_Rp_f2(p_inlet, f2_interior, theta), build_k_Rp_f3(p_inlet, f3_interior, theta)],
    ])
    k_Rps = build_k_Rp_s(p_inlet, s_interior, theta)
    k_ff = jnp.block([
        [build_k_f1f1(f1_interior, theta),              build_k_f1f2(f1_interior, f2_interior, theta), build_k_f1f3(f1_interior, f3_interior, theta)],
        [build_k_f2f1(f1_interior, f2_interior, theta), build_k_f2f2(f2_interior, theta),              build_k_f2f3(f2_interior, f3_interior, theta)],
        [build_k_f3f1(f1_interior, f3_interior, theta), build_k_f3f2(f2_interior, f3_interior, theta), build_k_f3f3(f3_interior, theta)],
    ])
    k_fs = jnp.block([
        [build_k_f1s(f1_interior, s_interior, theta)],
        [build_k_f2s(f2_interior, s_interior, theta)],
        [build_k_f3s(f3_interior, s_interior, theta)],
    ])
    k_ss = build_k_ss(s_interior, theta)

    h = [k_uu.shape[0], k_RuRu.shape[0], k_RpRp.shape[0], k_ff.shape[0], k_ss.shape[0]]
    w = h
    def Z(i, j):
        return jnp.zeros((h[i], w[j]))

    K = jnp.block([
        [k_uu,   k_uRu,  k_uRp,  k_uf,   k_us ],
        [Z(1,0), k_RuRu, k_RuRp, k_Ruf,  k_Rus],
        [Z(2,0), Z(2,1), k_RpRp, k_Rpf,  k_Rps],
        [Z(3,0), Z(3,1), Z(3,2), k_ff,   k_fs ],
        [Z(4,0), Z(4,1), Z(4,2), Z(4,3), k_ss ],
    ])
    return K

K = build_K(u1_wall, u2_wall, u3_wall, u1_inlet, u2_inlet, u3_inlet, p_inlet,
            f1_interior, f2_interior, f3_interior, s_interior, theta_init)
K = jnp.triu(K) + jnp.triu(K, 1).T
ϵ = 1E-5
import numpy as np
import matplotlib.pyplot as plt

groups = [("u1 wall",   u1_wall),   ("u2 wall",   u2_wall),   ("u3 wall",   u3_wall),
          ("Ru1 inlet", u1_inlet),  ("Ru2 inlet", u2_inlet),  ("Ru3 inlet", u3_inlet),
          ("Rp inlet",  p_inlet),
          ("f1",        f1_interior), ("f2",      f2_interior), ("f3",       f3_interior),
          ("s",         s_interior)]

start = 0
print(f"{'group':<10}{'points':>8}{'rows in K':>16}")
for name, d in groups:
    n = d["xcoord"].size
    print(f"{name:<10}{n:>8}   {start:>5} – {start + n - 1:<5}")
    start += n
print(f"{'total':<10}{start:>8}")
assert start == K.shape[0], f"groups give {start} rows but K has {K.shape[0]}"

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
nw = u1_wall["xcoord"].size
ni = p_inlet["xcoord"].size
nf = f1_interior["xcoord"].size
groups = [("u1", nw), ("u2", nw), ("u3", nw),
          ("Ru1", ni), ("Ru2", ni), ("Ru3", ni), ("Rp", ni),
          ("f1", nf), ("f2", nf), ("f3", nf), ("s", nf)]
ev = inspect_K(K, groups, outfile="K_check.png")
# plt.show()
# jnp.set_printoptions(precision=3, suppress=True, linewidth=320)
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

theta_init = jnp.array([
    1.2, -1.2, -1.2, -1.2,   # u1-u1 alpha lx ly lz
   1.2, -1.2, -1.2, -1.2,  # u1-u2  
   1.2, -1.2, -1.2, -1.2,  # u1-u3  
    1.2, -1.2, -1.2, -1.2,   # u2-u2
    1.2, -1.2, -1.2, -1.2,   # u2-u3
    1.2, -1.2, -1.2, -1.2,   # u3-u3
   0.0, -1.2, -1.2,-1.2,   # u1-p
   0.0, -1.2, -1.2, -1.2,  # u2-p
   0.0, -1.2, -1.2, -1.2,  # u3-p
    1.2, -1.2, -1.2, -1.2,   # p-p
])

# theta_init = jnp.array([
#     1.4, -0.8, -0.8,   # u1-u1
#    1.4, -0.8, -0.8,   # u1-u2  
#     1.4, -0.8, -0.8,   # u2-u2
#    0.0, -0.8, -0.8,   # u1-p
#    0.0, -0.8, -0.8,   # u2-p
#     1.4, -0.8, -0.8,   # p-p
# ])

y = jnp.concatenate([
    u1_wall["val"], u2_wall["val"], u3_wall["val"],
    u1_inlet["val"], u2_inlet["val"], u3_inlet["val"],
    p_inlet["val"],
    f1_interior["val"], f2_interior["val"], f3_interior["val"],
    s_interior["val"],
])
# print(y.shape)

ϵ = 1E-5
from jax.scipy.linalg import solve_triangular
@jit
def logGP(theta):
    noise = jnp.ones_like(y)*ϵ
    # K = build_K(u1_wall, u2_wall, u1_inlet, u2_inlet, f1_interior, f2_interior, s_interior, theta = theta)
    K = build_K(u1_wall, u2_wall, u3_wall, u1_inlet, u2_inlet, u3_inlet, p_inlet,
            f1_interior, f2_interior, f3_interior, s_interior, theta)
    K = jnp.triu(K) + jnp.triu(K, 1).T
    L     = jnp.linalg.cholesky(K + jnp.diag(noise))
    v     = solve_triangular(L, y, lower=True)
    n     = len(y)
    nll = 0.5 * jnp.dot(v, v) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * n * jnp.log(2.0 * jnp.pi)
    return jnp.where(jnp.all(jnp.isfinite(L)) & jnp.isfinite(nll), nll, 1e12)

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

def run_lbfgs(init_params, maxiter=200, tol=1e-5):
    iter_count = [0]
    def callback(xk):
        iter_count[0] += 1
        print(f"Nelder-Mead Iteration {iter_count[0]}", flush=True)
    solver = jaxopt.LBFGS(
        fun=logGP, 
        maxiter=maxiter, 
        tol=tol,
        callback = callback,
        options={"adaptive": True}
    )
    res = solver.run(init_params)
    return res.params, res.state

print(f"Initial value: {float(fun(theta_init)):.4e}")

th, best = theta_init, float(fun(theta_init))

import json

# To run NM on theta_init
final_params, _ = run_nelder_mead(th, fun, maxiter=500, tol=1e-3)
with open(f"{OUTPUT_DIR}/hyper_nm.json", "w", newline="") as f:
    json.dump([float(x) for x in final_params], f)
 
final_params, _ = run_lbfgs(final_params)
with open(f"{OUTPUT_DIR}/hyper_lbfgs.json", "w", newline="") as f:
    json.dump([float(x) for x in final_params], f)

# with open(f"{OUTPUT_DIR}/hyper.json") as f:
#     final_params = jnp.array(json.load(f))
import time
print(jax.devices())                       # should list a GPU, not "cpu"
float(fun(theta_init))                     # compile
t = time.time()
for k in range(10):
    float(fun(theta_init + 0.01 * k))
per_eval = (time.time() - t) / 10
print(f"{per_eval:.3f} s/eval  ->  grid ≈ {96 * 850 * per_eval / 3600:.1f} h")

def grid_search():
    print("grid searching INITIATED!!")
    def theta_grid(alpha, logl):
        return jnp.array([
                alpha, logl, logl, logl,  # u1-u1
                alpha, logl, logl, logl,  # u1-u2  
                alpha, logl, logl, logl,  # u1-u3  
                alpha, logl, logl, logl,  # u2-u2
                alpha, logl, logl, logl,  # u2-u3
                alpha, logl, logl, logl,  # u3-u3
                0.0, logl, logl, logl,  # u1-p
                0.0, logl, logl, logl,  # u2-p
                0.0, logl, logl, logl,  # u3-p
                alpha, logl, logl, logl,  # p-p
                ])    
    best = None      # (alpha, logl, nll)
    results = [] 
    for i in range(0, 16, 2):
        print(f"running for alpha = {i*0.1}")
        for j in range(-28,-4,2):
            print(f"running for logl = {j*0.1}")
            alpha, logl = i*0.1, j*0.1
            theta_init = theta_grid(alpha, logl)
            nll_before = float(logGP(theta_init))
            optimized_theta, _ = run_nelder_mead(theta_init, fun, maxiter=500, tol=1e-3)
            nll_after = float(logGP(optimized_theta))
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
            with open(f"{OUTPUT_DIR}/grid_search_results_20261218.json", "w") as f:
                json.dump({"best": best, "runs": results}, f, indent=2)
    return best, results
best, results = grid_search()

# with open(f"{OUTPUT_DIR}/grid_search_results.json") as f:
#     data = json.load(f)
# final_params = jnp.array(data["best"]["theta_after"])
# theta_init   = jnp.array(data["best"]["theta_before"])

PARAM_BLOCKS = ["u1u1", "u1u2","u1u3","u2u1", "u2u2","u2u3","u3u1", "u3u2","u3u3", "u1p", "u2p","u3p", "pp"]

# # def report_theta(theta):
# #     print(f"  {'block':<6}{'gamma':>9}{'lx':>9}{'ly':>9}")
# #     for i, name in enumerate(PARAM_BLOCKS):
# #         g  = float(theta[3*i])
# #         log_lx = float((theta[3*i + 1]))
# #         log_ly = float((theta[3*i + 2]))
# #         note = ""
# #         print(f"  {name:<6}{g:>9.3f}{log_lx:>9.3f}{log_ly:>9.3f}{note}")

# # report_theta(final_params)

# ### POsterior and plotting
# ## Make Q and K_** matrix

# n_test_x, n_test_y = 50, 50
# n_test = n_test_x * n_test_y
# n_test = 2500

# # x_test, y_test = points_grid(N=n_test, n_cols=n_test_x)
# x_test, y_test = points_grid_sin(n_test, n_cols=n_test_x)
# u1_test = {"id":"u1", 
#            "xcoord":x_test, 
#            "ycoord":y_test}
# u2_test = {"id":"u2", 
#             "xcoord":x_test, 
#             "ycoord":y_test}

# gram = lambda f: jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
# pts  = lambda d: jnp.stack([d["xcoord"], d["ycoord"]], axis=1)

# def build_Q(theta):
#     X1, X2   = pts(u1_test), pts(u2_test)
#     # Xw1, Xw2 = pts(u1_wall), pts(u2_wall)
#     Xw1, Xw2 = pts(u1_wall_sin), pts(u2_wall_sin)
#     k = gram(rbf)
#     # k_uu = jnp.block([[k(theta[0:3], X1, Xw1), k(theta[3:6], X1, Xw2)],
#     #                   [k(theta[3:6], X2, Xw1), k(theta[6:9], X2, Xw2)]])
#     # k_uRu = jnp.block([[build_k_u1Ru1(u1_test, u1_inlet, theta), build_k_u1Ru2(u1_test, u2_inlet, theta)],
#     #                    [build_k_u2Ru1(u2_test, u1_inlet, theta), build_k_u2Ru2(u2_test, u2_inlet, theta)]])
#     # k_uRp = jnp.block([[build_k_u1Rp(u1_test, p_inlet, theta)],
#     #                    [build_k_u2Rp(u2_test, p_inlet, theta)]])
#     # k_uf  = jnp.block([[build_k_u1f1(u1_test, f1_interior, theta), build_k_u1f2(u1_test, f2_interior, theta)],
#     #                    [build_k_u2f1(u2_test, f1_interior, theta), build_k_u2f2(u2_test, f2_interior, theta)]])
#     # k_us  = jnp.block([[build_k_u1s(u1_test, s_interior, theta)],
#     #                    [build_k_u2s(u2_test, s_interior, theta)]])
#     k_uu = jnp.block([[k(theta[0:3], X1, Xw1), k(theta[3:6], X1, Xw2)],
#                       [k(theta[3:6], X2, Xw1), k(theta[6:9], X2, Xw2)]])
#     k_uRu = jnp.block([[build_k_u1Ru1(u1_test, u1_inlet_sin, theta), build_k_u1Ru2(u1_test, u2_inlet_sin, theta)],
#                        [build_k_u2Ru1(u2_test, u1_inlet_sin, theta), build_k_u2Ru2(u2_test, u2_inlet_sin, theta)]])
#     k_uRp = jnp.block([[build_k_u1Rp(u1_test, p_inlet_sin, theta)],
#                        [build_k_u2Rp(u2_test, p_inlet_sin, theta)]])
#     k_uf  = jnp.block([[build_k_u1f1(u1_test, f1_interior_sin, theta), build_k_u1f2(u1_test, f2_interior_sin, theta)],
#                        [build_k_u2f1(u2_test, f1_interior_sin, theta), build_k_u2f2(u2_test, f2_interior_sin, theta)]])
#     k_us  = jnp.block([[build_k_u1s(u1_test, s_interior_sin, theta)],
#                        [build_k_u2s(u2_test, s_interior_sin, theta)]])
#     Q = jnp.block([
#             [k_uu,  k_uRu,   k_uRp,   k_uf,   k_us ],
#         ])
#     return Q

# def build_K_startstar(theta):
#     X1, X2 = pts(u1_test), pts(u2_test); k = gram(rbf)
#     return jnp.block([[k(theta[0:3], X1, X1), k(theta[3:6], X1, X2)],
#                       [k(theta[3:6], X2, X1), k(theta[6:9], X2, X2)]])

# from jax.scipy.linalg import solve_triangular
# def cal_posterior(final_params):
#     noise = jnp.ones_like(y)*ϵ
#     # K = build_K(u1_wall, u2_wall, u1_inlet, u2_inlet, f1_interior, f2_interior, s_interior, theta = final_params)
#     K = build_K(u1_wall_sin, u2_wall_sin, u1_inlet_sin, u2_inlet_sin, f1_interior_sin, f2_interior_sin, s_interior_sin, theta = final_params)
#     K = jnp.triu(K) + jnp.triu(K, 1).T
#     print("min eig K:", float(jnp.linalg.eigvalsh(K).min()), " ϵ =", ϵ)
#     Q = build_Q(theta = final_params)
#     L     = jnp.linalg.cholesky(K + jnp.diag(noise))
#     assert jnp.all(jnp.isfinite(L)), "Cholesky failed: K + ϵI is not positive definite"
#     K_starstar = build_K_startstar(theta = final_params) 
#     # α = K \ δ f = L^t \ (L | δ f)
#     α = jnp.linalg.solve(L.transpose(), jnp.linalg.solve(L, y))
    
#     # μpost = μ(x*) + (K*)^t K \ δy(x) = μ(x*) + (K*)^t . α
#     μpost = Q @ α
#     # Kpost = K** - (K*)^t K | K* 
#     #       = K** - W
#     # W_ij  = v_i . v_j 
#     # v_i   = (L | c_i) ; c_i the i-th column of K*, i-th row of (K*)^t
#     V     = solve_triangular(L, Q.T, lower=True)
#     Kpost = K_starstar - V.T @ V
#     std  = jnp.sqrt(jnp.clip(jnp.diag(Kpost), 0.0))
#     n = x_test.shape[0]
#     return (μpost[:n], std[:n]), (μpost[n:], std[n:])

# import plotting

# (u1_mean, u1_std), (u2_mean, u2_std) = cal_posterior(final_params)
# assert u1_mean.shape == (n_test_x * n_test_y,)

# from pathlib import Path
# import plotting
# import fem_stokes
# import numpy as np

# plotting.FIELDS = plotting.FIELDS[:2]         # u_x and u_y only; p isn't computed yet

# R_test = np.stack([np.asarray(x_test), np.asarray(y_test)], axis=1)   # (2500, 2), same order as XX.ravel()

# f1, f2, fpres = fem_stokes.get(
#     R_test, f"{OUTPUT_DIR}/fem_reference.npz",
#     refit=False,                       # set True after changing a, F, eta or the grid
#     L=float(L), a=float(a), avg_width=float(W),
#     eta=float(eta), body_force_x=float(F),
#     nx=240, ny=64)
# fem_data = {"u_x": f1, "u_y": f2}

# ctx = plotting.PlotCtx(
#     XX=jnp.asarray(x_test).reshape(n_test_x, n_test_y), YY=jnp.asarray(y_test).reshape(n_test_x, n_test_y),
#     NX=n_test_x, NY=n_test_y, L=L, a=a, avg_width=W,           # a=0: straight channel walls
#     # R_wall=jnp.asarray(coord_wall), 
#     R_wall=jnp.asarray(coord_wall_sin), 
#     outdir=Path(f"{OUTPUT_DIR}"), tag="test")

# pigp = {"u_x": (jnp.asarray(u1_mean), jnp.asarray(u1_std)),
#         "u_y": (jnp.asarray(u2_mean), jnp.asarray(u2_std))}
# plotting.plot_all(ctx, pigp,fem_data)
# plt.show()

# def field_errors(P, F):
#     """Same metrics the plotting file prints: l2_rel, rms, max_abs, med_rel."""
#     P = np.asarray(P, dtype=np.float64)
#     F = np.asarray(F, dtype=np.float64)
#     ok = np.isfinite(P) & np.isfinite(F)
#     P, F = P[ok], F[ok]
#     d = P - F
#     with np.errstate(divide="ignore", invalid="ignore"):
#         rel = np.abs(d) / np.abs(F)
#     return {
#         "l1_rel":  float(np.sum(np.abs(d)) / np.sum(np.abs(F))),
#         "l2_rel":  float(np.linalg.norm(d) / np.linalg.norm(F)),
#         "rms":     float(np.sqrt(np.mean(d ** 2))),
#         "max_abs": float(np.max(np.abs(d))),
#         "min_abs": float(np.min(np.abs(d))),
#         "med_rel": float(np.median(rel[np.isfinite(rel)])),
#     }

# def save_summary(path, theta_init, theta_opt, pigp_mean, fem, **extra):
#     out = {
#         "nll_initial":     float(logGP(theta_init)),
#         "nll_optimized":   float(logGP(theta_opt)),
#         "theta_initial":   [float(x) for x in theta_init],
#         "theta_optimized": [float(x) for x in theta_opt],
#         "errors_vs_fem":   {k: field_errors(pigp_mean[k], fem[k]) for k in pigp_mean},
#         **extra,
#     }
#     path = Path(path)
#     path.parent.mkdir(parents=True, exist_ok=True)
#     with open(path, "w") as f:
#         json.dump(out, f, indent=2)
#     for k, e in out["errors_vs_fem"].items():
#         print(f"{k}: " + "  ".join(f"{m}={v:.4g}" for m, v in e.items()))
#     print(f"NLL initial = {out['nll_initial']:.2f}   optimized = {out['nll_optimized']:.2f}")
#     print(f"[summary] wrote {path}")
#     return out

# save_summary(
#     f"{OUTPUT_DIR}/report.json",
#     theta_init, final_params,
#     {"u_x": u1_mean, "u_y": u2_mean},
#     {"u_x": f1,      "u_y": f2},
#     epsilon=float(ϵ), maxiter=500,        # optional notes about this run
# )