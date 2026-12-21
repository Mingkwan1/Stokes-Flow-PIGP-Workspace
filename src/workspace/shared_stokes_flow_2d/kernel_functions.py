import jax
import jax.numpy as jnp

from data_prep import *

# 2.) Creating K Matrix

def rbf(theta, x, y):
    return jnp.exp(
        theta[0]
        - ((x[0] - y[0]) ** 2) / (2.0 * jnp.exp(2.0 * theta[1]))
        - ((x[1] - y[1]) ** 2) / (2.0 * jnp.exp(2.0 * theta[2]))
    )

theta = lambda t, i: jax.lax.dynamic_slice(t, (2*i,), (2,))

# Closed-form derivatives of rbf, used by the f-f, f-s and s-s blocks.
# rbf is a product of 1D Gaussians, so any mix of D and L applied to it is a sum of terms
#   exp(theta0) * prod_d [ d^a/dx_d^a  d^b/dy_d^b  g_d(x_d - y_d) ],   g_d(r) = exp(-r^2 / (2 l_d^2)),
# and each 1D factor is a Hermite polynomial times g_d. Evaluating that directly is ~20x faster
# than nesting jax.grad / jax.hessian up to 4th order, and gives the same K to ~1e-15.

def _herm(n, t):
    """Probabilists' Hermite polynomial He_n(t), n = 0..4.
    Why: the n-th derivative of exp(-t^2/2) is (-1)^n He_n(t) exp(-t^2/2), so He_n carries
    the whole derivative of one Gaussian factor (4th order is the highest we need, from L L')."""
    return (1.0, t, t*t - 1, t**3 - 3*t, t**4 - 6*t*t + 3)[n]

def _orders(f):
    """Derivative 'recipe' of a kernel: {(ax0, ax1, ay0, ay1): coefficient}, where ax_d / ay_d
    are how many times we differentiate w.r.t. x_d (1st point) / y_d (2nd point).
    Why: lets D and L work on symbols instead of building nested autodiff graphs.
    Plain rbf is the recipe with no derivatives: {(0, 0, 0, 0): 1}."""
    return f if isinstance(f, dict) else {(0, 0, 0, 0): 1.0}

def _D(f, arg, i):
    """Replacement for the local D(f, arg, i) = d/d(arg)_i: adds one derivative to the recipe.
    arg = 1 -> x (first point), arg = 2 -> y (second point), i = component (0 = x, 1 = y),
    same convention as jax.grad(f, argnums=arg)(th, x, y)[i] in the old helper."""
    j = 2*(arg - 1) + i
    return {k[:j] + (k[j] + 1,) + k[j+1:]: c for k, c in _orders(f).items()}

def _L(f, arg):
    """Replacement for the local L(f, arg) = Laplacian w.r.t. arg: sum of the two second
    derivatives, D_0 D_0 + D_1 D_1 (same as the old trace of jax.hessian)."""
    out = {}
    for i in range(2):
        for k, c in _D(_D(f, arg, i), arg, i).items():
            out[k] = out.get(k, 0.0) + c
    return out

def _gram(f):
    """Replacement for gram(f): returns G(th, X, Xp) -> (N, M) matrix of the recipe f evaluated
    for every pair (X[n], Xp[m]), like the old double vmap.
    Uses d^a/dx^a d^b/dy^b g(x - y) = (-1)^a l^-(a+b) He_(a+b)(t) g, with t = (x - y)/l, so each
    block needs one exp and a few polynomials instead of a 4th-order autodiff graph.
    The two coordinates are kept as separate (N, M) arrays so XLA fuses the block into one loop."""
    def G(th, X, Xp):
        l0, l1 = jnp.exp(th[1]), jnp.exp(th[2])
        t0 = (X[:, 0][:, None] - Xp[:, 0][None, :]) / l0
        t1 = (X[:, 1][:, None] - Xp[:, 1][None, :]) / l1
        out = 0.0
        for (ax0, ax1, ay0, ay1), c in _orders(f).items():
            n0, n1 = ax0 + ay0, ax1 + ay1
            out = out + (c * (-1)**(ax0 + ax1) / (l0**n0 * l1**n1)) * _herm(n0, t0) * _herm(n1, t1)
        return out * jnp.exp(th[0] - 0.5 * (t0*t0 + t1*t1))
    return G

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

    D, L, gram = _D, _L, _gram   # closed-form versions, see _gram above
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
    D, L, gram = _D, _L, _gram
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
    D, L, gram = _D, _L, _gram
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

    D, L, gram = _D, _L, _gram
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
    D, L, gram = _D, _L, _gram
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
    D, L, gram = _D, _L, _gram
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
    D, gram = _D, _gram
    DDp_kuu  = gram(D(D(rbf, 2, 0), 1, 0))(theta_u1u1, X, Xp) + \
                gram(D(D(rbf, 2, 1), 1, 0))(theta_u1u2, X, Xp) + \
                gram(D(D(rbf, 2, 0), 1, 1))(theta_u1u2, X, Xp) + \
                gram(D(D(rbf, 2, 1), 1, 1))(theta_u2u2, X, Xp)
    k_ss = DDp_kuu 
    return k_ss
k_ss = build_k_ss(s_interior,theta_init)
# print(k_ss.shape)
# print(k_ss)