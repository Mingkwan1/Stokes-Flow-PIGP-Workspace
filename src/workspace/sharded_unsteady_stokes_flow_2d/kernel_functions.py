import jax
import jax.numpy as jnp

from data_prep import *

# 2.) Creating K Matrix

def rbf(theta, x, y):
    return jnp.exp(
        theta[0]
        - ((x[0] - y[0]) ** 2) / (2.0 * jnp.exp(2.0 * theta[1]))
        - ((x[1] - y[1]) ** 2) / (2.0 * jnp.exp(2.0 * theta[2]))
        - ((x[2] - y[2]) ** 2) / (2.0 * jnp.exp(2.0 * theta[3]))
    )

# Closed-form derivatives of rbf, used by the f-f, f-s and s-s blocks.
# rbf is a product of 1D Gaussians, so any mix of D and L applied to it is a sum of terms
#   exp(theta0) * prod_d [ d^a/dx_d^a  d^b/dy_d^b  g_d(x_d - y_d) ],   g_d(r) = exp(-r^2 / (2 l_d^2)),
# and each 1D factor is a Hermite polynomial times g_d. Evaluating that directly is much faster
# than nesting jax.grad / jax.hessian up to 4th order, and gives the same K to ~1e-15.

def _herm(n, t):
    """Probabilists' Hermite polynomial He_n(t), n = 0..4.
    Why: the n-th derivative of exp(-t^2/2) is (-1)^n He_n(t) exp(-t^2/2), so He_n carries
    the whole derivative of one Gaussian factor (4th order is the highest we need, from L L')."""
    return (1.0, t, t*t - 1, t**3 - 3*t, t**4 - 6*t*t + 3)[n]

def _orders(f):
    """Derivative 'recipe' of a kernel: {(ax0, ax1, ax2, ay0, ay1, ay2): coefficient}, where ax_d / ay_d
    are how many times we differentiate w.r.t. x_d (1st point) / y_d (2nd point).
    Why: lets D and L work on symbols instead of building nested autodiff graphs.
    Plain rbf is the recipe with no derivatives: {(0, 0, 0, 0, 0, 0): 1}."""
    return f if isinstance(f, dict) else {(0, 0, 0, 0, 0, 0): 1.0}

def _D(f, arg, i):
    """Replacement for the local D(f, arg, i) = d/d(arg)_i: adds one derivative to the recipe.
    arg = 1 -> x (first point), arg = 2 -> y (second point), i = component (0 = x, 1 = y, 2 = z),
    same convention as jax.grad(f, argnums=arg)(th, x, y)[i] in the old helper."""
    j = 3*(arg - 1) + i
    return {k[:j] + (k[j] + 1,) + k[j+1:]: c for k, c in _orders(f).items()}

def _L(f, arg):
    """Replacement for the local L(f, arg) = Laplacian w.r.t. arg: sum of the three second
    derivatives, D_0 D_0 + D_1 D_1 + D_2 D_2 (same as the old trace of jax.hessian)."""
    out = {}
    for i in range(3):
        for k, c in _D(_D(f, arg, i), arg, i).items():
            out[k] = out.get(k, 0.0) + c
    return out

def _gram(f):
    """Replacement for gram(f): returns G(th, X, Xp) -> (N, M) matrix of the recipe f evaluated
    for every pair (X[n], Xp[m]), like the old double vmap.
    Uses d^a/dx^a d^b/dy^b g(x - y) = (-1)^a l^-(a+b) He_(a+b)(t) g, with t = (x - y)/l, so each
    block needs one exp and a few polynomials instead of a 4th-order autodiff graph.
    The three coordinates are kept as separate (N, M) arrays so XLA fuses the block into one loop."""
    def G(th, X, Xp):
        l = [jnp.exp(th[1 + d]) for d in range(3)]
        t = [(X[:, d][:, None] - Xp[:, d][None, :]) / l[d] for d in range(3)]
        out = 0.0
        for k, c in _orders(f).items():
            n = [k[d] + k[3 + d] for d in range(3)]
            coef = c * (-1)**(k[0] + k[1] + k[2]) / (l[0]**n[0] * l[1]**n[1] * l[2]**n[2])
            out = out + coef * _herm(n[0], t[0]) * _herm(n[1], t[1]) * _herm(n[2], t[2])
        return out * jnp.exp(th[0] - 0.5 * (t[0]*t[0] + t[1]*t[1] + t[2]*t[2]))
    return G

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
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    k_u1u1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u1, X, X)
    return k_u1u1

k_u1u1 = build_k_u1u1(u1_wall,u2_wall,theta_init)

def build_k_u1u2(u1_wall,u2_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    k_u1u2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u2, X, Xp)
    return k_u1u2

def build_k_u1u3(u1_wall,u3_wall,theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    theta_u1u2 = theta[8:12] # u1-u3 hyperparameters
    k_u1u3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u1u2, X, Xp)
    return k_u1u3

k_u1u3 = build_k_u1u3(u1_wall,u3_wall,theta_init)

def build_k_u2u2(u1_wall,u2_wall,theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    k_u2u2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u2u2, X, X)
    return k_u2u2

k_u2u2 = build_k_u2u2(u1_wall,u2_wall,theta_init)

def build_k_u2u3(u2_wall,u3_wall,theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    k_u2u3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u2u3, X, Xp)
    return k_u2u3

def build_k_u3u3(u3_wall,theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    k_u3u3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   # inner: loop over y (columns)
        in_axes=(None, 0, None),                   # outer: loop over x (rows)
        )(theta_u3u3, X, Xp)
    return k_u3u3

def build_k_u1Ru1(u1_wall, u1_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    k_u1Ru1 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u1, X, Xp + eL)
    return k_u1Ru1

def build_k_u1Ru2(u1_wall, u2_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    k_u1Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u2, X, Xp + eL)
    return k_u1Ru2

def build_k_u1Ru3(u1_wall, u3_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"],  u3_inlet["time"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    k_u1Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u1u3, X, Xp + eL)
    return k_u1Ru3

def build_k_u2Ru1(u2_wall, u1_inlet, theta):
    X  = jnp.stack([u2_wall["xcoord"],  u2_wall["ycoord"],  u2_wall["time"]],  axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    th = theta[4:8]   # u2-u1 shares the u1-u2 hyperparameters
    def gram(f):
            return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    k_u2Ru1 = gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)
    return k_u2Ru1

k_u2Ru1 = build_k_u2Ru1(u2_wall, u1_inlet, theta_init)

def build_k_u2Ru2(u2_wall, u2_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    k_u2Ru2 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u2, X, Xp + eL)
    return k_u2Ru2

def build_k_u2Ru3(u2_wall, u3_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    k_u2Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2u3, X, Xp + eL)
    return k_u2Ru3

def build_k_u3Ru1(u3_wall, u1_inlet, theta):
    X  = jnp.stack([u3_wall["xcoord"],  u3_wall["ycoord"],  u3_wall["time"]],  axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    th = theta[8:12]   # u1-u3
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    return gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)

def build_k_u3Ru2(u3_wall, u2_inlet, theta):
    X  = jnp.stack([u3_wall["xcoord"],  u3_wall["ycoord"],  u3_wall["time"]],  axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    th = theta[16:20]  # u2-u3
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    return gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)

def build_k_u3Ru3(u3_wall, u3_inlet, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    k_u3Ru3 = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u3u3, X, Xp + eL)
    return k_u3Ru3

def build_k_u1Rp(u1_wall, p_inlet, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([p_inlet["xcoord"], p_inlet["ycoord"], p_inlet["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    k_u1Rp = jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X, Xp) - \
        jax.vmap(
            jax.vmap(rbf, in_axes=(None, None, 0)),   
            in_axes=(None, 0, None),)(theta_u1p, X, Xp + eL)
    return k_u1Rp


def build_k_u2Rp(u2_wall, p_inlet, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([p_inlet["xcoord"], p_inlet["ycoord"], p_inlet["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    k_u2Rp = jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp) - \
    jax.vmap(
        jax.vmap(rbf, in_axes=(None, None, 0)),   
        in_axes=(None, 0, None),)(theta_u2p, X, Xp + eL)
    return k_u2Rp

def build_k_u3Rp(u3_wall, p_inlet, theta):
    X  = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([p_inlet["xcoord"], p_inlet["ycoord"], p_inlet["time"]], axis=1)
    th = theta[32:36]  # u3-p
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    return gram(rbf)(th, X, Xp) - gram(rbf)(th, X, Xp + eL)

def build_k_u1f1(u1_wall, f1_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters

    # DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u1p, X, Xp)
        
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 0), 1, 2))(theta_u1p, X, Xp)
    dp_dy1 = gram(jax.grad(rbf, argnums=2))(theta_u1u1, X, Xp)[..., 2]          
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X, Xp),
                       axis1=-2, axis2=-1)                                     

    k_u1f1 = dp_dy1+DDp_kup -eta*lap_u
    return k_u1f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u1f2(u1_wall, f2_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 1), 1, 2))(theta_u1p, X, Xp)
    dp_ku1u2 = gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 2]          # ∂k_u1p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u2  -> (N, M)

    k_u1f2 = dp_ku1u2 +DDp_kup-eta*lap_u
    return k_u1f2

def build_k_u1f3(u1_wall, f3_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 2), 1, 2))(theta_u1p, X, Xp)
    dp_ku1u3 = gram(jax.grad(rbf, argnums=2))(theta_u1u3, X, Xp)[..., 2]          # ∂k_u1p/∂y[1]  -> (N, M)
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u3, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u1u2  -> (N, M)

    k_u1f3 = dp_ku1u3+DDp_kup -eta*lap_u
    return k_u1f3

def build_k_u2f1(u2_wall, f1_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u1 = theta[4:8] # u2-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 0), 1, 2))(theta_u2p, X, Xp)
    dp_ku2u1 = gram(jax.grad(rbf, argnums=2))(theta_u2u1, X, Xp)[..., 2]        
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f1 = dp_ku2u1+DDp_kup -eta*lap_u
    return k_u2f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u2f2(u2_wall, f2_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))

    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 1), 1, 2))(theta_u2p, X, Xp)
    dp_ku2u2 = gram(jax.grad(rbf, argnums=2))(theta_u2u2, X, Xp)[..., 2]        
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f2 = dp_ku2u2+DDp_kup -eta*lap_u
    return k_u2f2

def build_k_u2f3(u2_wall, f3_interior, theta):
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 2), 1, 2))(theta_u2p, X, Xp)
    dp_ku2u3 = gram(jax.grad(rbf, argnums=2))(theta_u2u3, X, Xp)[..., 2]        
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u2u2  -> (N, M)

    k_u2f3 = dp_ku2u3+DDp_kup -eta*lap_u
    return k_u2f3

def build_k_u3f1(u3_wall, f1_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u1 = theta[8:12] # u3-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 0), 1, 2))(theta_u3p, X, Xp)
    dp_ku3u1 = gram(jax.grad(rbf, argnums=2))(theta_u3u1, X, Xp)[..., 2]        
    
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u1, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u3u3  -> (N, M)

    k_u3f1 = dp_ku3u1+DDp_kup -eta*lap_u
    return k_u3f1

k_u1f1 = build_k_u1f1(u1_wall, f1_interior, theta_init)

def build_k_u3f2(u3_wall, f2_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u2 = theta[16:20] # u3-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 1), 1, 2))(theta_u3p, X, Xp)
    dp_ku3u2 = gram(jax.grad(rbf, argnums=2))(theta_u3u2, X, Xp)[..., 2]        
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u2, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u3u2  -> (N, M)

    k_u3f2 = dp_ku3u2+DDp_kup -eta*lap_u
    return k_u3f2

def build_k_u3f3(u3_wall, f3_interior, theta):
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    DDp_kup  = gram(D(D(rbf, 2, 2), 1, 2))(theta_u3p, X, Xp)
    dp_ku3u3 = gram(jax.grad(rbf, argnums=2))(theta_u3u3, X, Xp)[..., 2]        
    lap_u  = jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u3, X, Xp),
                       axis1=-2, axis2=-1)                                      # ∇²_y k_u3u2  -> (N, M)

    k_u3f3 = dp_ku3u3+DDp_kup -eta*lap_u
    return k_u3f3

# k_uf = jnp.block([
#     [k_u1f1, k_u1f2],
#     [k_u2f1, k_u2f2],
# ])

# print("K matrix for u-f:")
# print(k_uf.shape)  # Should print (20, 20) for 10
# print(k_uf)  # Print the K matrix for inspection

def build_k_u1s(u1_wall, s_interior, theta):
    X = jnp.stack([u1_wall["xcoord"], u1_wall["ycoord"], u1_wall["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([u2_wall["xcoord"], u2_wall["ycoord"], u2_wall["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([u3_wall["xcoord"], u3_wall["ycoord"], u3_wall["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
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
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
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
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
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
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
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
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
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
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    Xp = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"],f1_interior["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru1_f1 = (gram(jax.grad(rbf, argnums=2))(theta_u1u1, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 0), 1, 2))(theta_u1p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X, Xp),
                       axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1u1, X+eL, Xp)[..., 2] +
                 gram(D(D(rbf, 2, 0), 1, 2))(theta_u1p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u1, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f1

def build_k_Ru1_f2(u1_inlet, f2_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru1_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u1u2, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 1), 1, 2))(theta_u1p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1u2, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 1), 1, 2))(theta_u1p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f2

def build_k_Ru1_f3(u1_inlet, f3_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru1_f3 = (gram(jax.grad(rbf, argnums=2))(theta_u1u3, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 2))(theta_u1p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u3, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u1u3, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 2))(theta_u1p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u1u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru1_f3

def build_k_Ru2_f1(u2_inlet, f1_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u1 = theta[4:8] # u2-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru2_f1 = (gram(jax.grad(rbf, argnums=2))(theta_u2u1, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 0))(theta_u2p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2u1, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 0))(theta_u2p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u1, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f1

def build_k_Ru2_f2(u2_inlet, f2_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru2_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u2u2, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 1))(theta_u2p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2u2, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 1))(theta_u2p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f2

def build_k_Ru2_f3(u2_inlet, f3_interior, theta):
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru2_f3 = (gram(jax.grad(rbf, argnums=2))(theta_u2u3, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 2))(theta_u2p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2u3, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 2))(theta_u2p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru2_f3

def build_k_Ru3_f1(u3_inlet, f1_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u1 = theta[8:12] # u3-u1 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru3_f1 = (gram(jax.grad(rbf, argnums=2))(theta_u2u3, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 0))(theta_u3p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u2u3, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 0))(theta_u3p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u2u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru3_f1

def build_k_Ru3_f2(u3_inlet, f2_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u2 = theta[16:20] # u3-u2 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru3_f2 = (gram(jax.grad(rbf, argnums=2))(theta_u3u2, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 1))(theta_u3p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u2, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u3u2, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 1))(theta_u3p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u2, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru3_f2

def build_k_Ru3_f3(u3_inlet, f3_interior, theta):
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    def gram(f):
        return jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
    D, L, gram = _D, _L, _gram
    k_Ru3_f3 = (gram(jax.grad(rbf, argnums=2))(theta_u3u3, X, Xp)[..., 2] +
                gram(D(D(rbf, 2, 2), 1, 2))(theta_u3p, X, Xp) - 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u3, X, Xp),
                        axis1=-2, axis2=-1)) - \
                (gram(jax.grad(rbf, argnums=2))(theta_u3u3, X+eL, Xp)[..., 2] +
                    gram(D(D(rbf, 2, 2), 1, 2))(theta_u3p, X+eL, Xp)- 
                eta * jnp.trace(gram(jax.hessian(rbf, argnums=2))(theta_u3u3, X+eL, Xp),
                            axis1=-2, axis2=-1))
    return k_Ru3_f3

k_Ruf = jnp.block([
    [build_k_Ru1_f1(u1_inlet, f1_interior, theta_init), build_k_Ru1_f2(u1_inlet, f2_interior, theta_init)],
    [build_k_Ru2_f1(u2_inlet, f1_interior, theta_init), build_k_Ru2_f2(u2_inlet, f2_interior, theta_init)],
])

def build_k_Ru1s(u1_inlet, s_interior, theta):
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([u2_inlet["xcoord"], u2_inlet["ycoord"], u2_inlet["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([u3_inlet["xcoord"], u3_inlet["ycoord"], u3_inlet["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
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
    X = jnp.stack([u1_inlet["xcoord"], u1_inlet["ycoord"], u1_inlet["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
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
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams

    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 0), 1, 0))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u1p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 0), 1))(theta_u1p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u1, X, Xp)

    k_f1f1 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f1f1

k_f1f1 = build_k_f1f1(f1_interior, theta_init)

def build_k_f1f2(f1_interior, f2_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 1), 1, 0))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u2p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 1), 1))(theta_u1p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u2, X, Xp)

    k_f1f2 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f1f2

def build_k_f1f3(f1_interior, f3_interior, theta):
    X = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u2 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u3p = theta[32:36] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 2), 1, 0))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 0))(theta_u3p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 2), 1))(theta_u1p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u3, X, Xp)

    k_f1f3 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f1f3

def build_k_f2f1(f1_interior, f2_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u1u2 = theta[4:8] # u1-u1 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 0), 1, 1))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 1))(theta_u1p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 0), 1))(theta_u2p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u2, X, Xp)

    k_f2f1 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f2f1

def build_k_f2f2(f2_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u2u2 = theta[12:16] # u1-u1 hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams

    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 1), 1, 1))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 1))(theta_u2p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 1), 1))(theta_u2p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u2u2, X, Xp)

    k_f2f2 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f2f2

def build_k_f2f3(f2_interior, f3_interior, theta):
    X = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u3u2 = theta[16:20] # u3-u3 hyperparameters
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 2), 1, 1))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 1))(theta_u3p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 2), 1))(theta_u2p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u3u2, X, Xp)

    k_f2f3 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f2f3

def build_k_f3f1(f1_interior, f3_interior, theta):
    X = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    Xp = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    theta_u1u3 = theta[8:12] # u1-u1 hyperparameters
    theta_u1p = theta[24:28] # u1-p hyperparameters
    theta_u3p = theta[32:36] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 0), 1, 2))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 2))(theta_u1p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 0), 1))(theta_u3p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u1u3, X, Xp)

    k_f3f1 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f3f1

def build_k_f3f2(f2_interior,f3_interior, theta):
    X = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    Xp = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    theta_u2p = theta[28:32] # u2-p hyperparameters
    theta_u3p = theta[32:36] # u2-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams

    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 1), 1, 2))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 2))(theta_u2p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 1), 1))(theta_u3p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u2u3, X, Xp)

    k_f3f2 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f3f2

def build_k_f3f3(f3_interior, theta):
    X = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    Xp = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    theta_u3p = theta[32:36] # u3-p hyperparameters
    theta_pp = theta[36:40] # p-p hyperparams
    D, L, gram = _D, _L, _gram
    DDp_kpp  = gram(D(D(rbf, 2, 2), 1, 2))(theta_pp, X, Xp)
    DLp_kpu  = gram(D(L(rbf, 2), 1, 2))(theta_u3p, X, Xp)
    LDp_kup  = gram(L(D(rbf, 2, 2), 1))(theta_u3p, X, Xp)
    LLp_kuu  = gram(L(L(rbf, 2), 1))(theta_u3u3, X, Xp)

    k_f3f3 = DDp_kpp - eta*DLp_kpu - eta * LDp_kup + eta**2 * LLp_kuu
    return k_f3f3

def build_k_f1s(f1_interior, s_interior, theta):
    X  = jnp.stack([f1_interior["xcoord"], f1_interior["ycoord"], f1_interior["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"],  s_interior["ycoord"],  s_interior["time"]],  axis=1)
    theta_u1u1, theta_u1u2, theta_u1u3 = theta[0:4], theta[4:8], theta[8:12]
    theta_u1p,  theta_u2p,  theta_u3p  = theta[24:28], theta[28:32], theta[32:36]
    D, L, gram = _D, _L, _gram
    DDp_kpu = (gram(D(D(rbf, 2, 0), 1, 0))(theta_u1p, X, Xp)
             + gram(D(D(rbf, 2, 1), 1, 0))(theta_u2p, X, Xp)
             + gram(D(D(rbf, 2, 2), 1, 0))(theta_u3p, X, Xp))
    LDp_kuu = (gram(L(D(rbf, 2, 0), 1))(theta_u1u1, X, Xp)
             + gram(L(D(rbf, 2, 1), 1))(theta_u1u2, X, Xp)
             + gram(L(D(rbf, 2, 2), 1))(theta_u1u3, X, Xp))
    return DDp_kpu - eta * LDp_kuu

def build_k_f2s(f2_interior, s_interior, theta):
    X  = jnp.stack([f2_interior["xcoord"], f2_interior["ycoord"], f2_interior["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"],  s_interior["ycoord"],  s_interior["time"]],  axis=1)
    theta_u1u2, theta_u2u2, theta_u2u3 = theta[4:8], theta[12:16], theta[16:20]
    theta_u1p,  theta_u2p,  theta_u3p  = theta[24:28], theta[28:32], theta[32:36]
    D, L, gram = _D, _L, _gram
    DDp_kpu = (gram(D(D(rbf, 2, 0), 1, 1))(theta_u1p, X, Xp)
             + gram(D(D(rbf, 2, 1), 1, 1))(theta_u2p, X, Xp)
             + gram(D(D(rbf, 2, 2), 1, 1))(theta_u3p, X, Xp))
    LDp_kuu = (gram(L(D(rbf, 2, 0), 1))(theta_u1u2, X, Xp)
             + gram(L(D(rbf, 2, 1), 1))(theta_u2u2, X, Xp)
             + gram(L(D(rbf, 2, 2), 1))(theta_u2u3, X, Xp))
    return DDp_kpu - eta * LDp_kuu

def build_k_f3s(f3_interior, s_interior, theta):
    X  = jnp.stack([f3_interior["xcoord"], f3_interior["ycoord"], f3_interior["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"],  s_interior["ycoord"],  s_interior["time"]],  axis=1)
    theta_u1u3, theta_u2u3, theta_u3u3 = theta[8:12], theta[16:20], theta[20:24]
    theta_u1p,  theta_u2p,  theta_u3p  = theta[24:28], theta[28:32], theta[32:36]
    D, L, gram = _D, _L, _gram
    DDp_kpu = (gram(D(D(rbf, 2, 0), 1, 2))(theta_u1p, X, Xp)
             + gram(D(D(rbf, 2, 1), 1, 2))(theta_u2p, X, Xp)
             + gram(D(D(rbf, 2, 2), 1, 2))(theta_u3p, X, Xp))
    LDp_kuu = (gram(L(D(rbf, 2, 0), 1))(theta_u1u3, X, Xp)
             + gram(L(D(rbf, 2, 1), 1))(theta_u2u3, X, Xp)
             + gram(L(D(rbf, 2, 2), 1))(theta_u3u3, X, Xp))
    return DDp_kpu - eta * LDp_kuu

def build_k_ss(s_interior, theta):
    X = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
    Xp = jnp.stack([s_interior["xcoord"], s_interior["ycoord"], s_interior["time"]], axis=1)
    theta_u1u1 = theta[0:4] # u1-u1 hyperparameters
    theta_u1u2 = theta[4:8] # u1-u2 hyperparameters
    theta_u1u3 = theta[8:12] # u1-u3 hyperparameters
    theta_u2u2 = theta[12:16] # u2-u2 hyperparameters
    theta_u2u3 = theta[16:20] # u2-u3 hyperparameters
    theta_u3u3 = theta[20:24] # u3-u3 hyperparameters
    D, gram = _D, _gram
    k_ss = gram(D(D(rbf, 2, 0), 1, 0))(theta_u1u1, X, Xp) + gram(D(D(rbf, 2, 1), 1, 1))(theta_u2u2, X, Xp) + gram(D(D(rbf, 2, 2), 1, 2))(theta_u3u3, X, Xp) + \
                gram(D(D(rbf, 2, 1), 1, 0))(theta_u1u2, X, Xp) + gram(D(D(rbf, 2, 0), 1, 1))(theta_u1u2, X, Xp) + \
                gram(D(D(rbf, 2, 2), 1, 0))(theta_u1u3, X, Xp) + gram(D(D(rbf, 2, 0), 1, 2))(theta_u1u3, X, Xp) + \
                gram(D(D(rbf, 2, 2), 1, 1))(theta_u2u3, X, Xp) + gram(D(D(rbf, 2, 1), 1, 2))(theta_u2u3, X, Xp) 
    return k_ss

# print(k_ss.shape)
# print(k_ss)