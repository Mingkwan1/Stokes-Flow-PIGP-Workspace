"""
kernel_functions.py — basic covariance (kernel) functions for the PIGP pipeline.

Convention
----------
Every kernel is a pure function of ONE pair of points:

    k(x, y, params) -> scalar          x, y : (d,),  d = 2 or 3

Most kernels work in any dimension; rbf2d / rbf3d are for d = 2 / d = 3 only.

params is a dict (a JAX pytree, so the optimizer can differentiate w.r.t. it):
    sigma : output scale, k(x, x) = sigma**2
    ell   : length scale, scalar or (d,) for one length scale per axis (ARD)
    + kernel-specific keys, see default_params(name)

Standalone:
    python kernel_functions.py [--verbose]
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

DIMS = (2, 3)


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _sqdist(x, y, ell):
    """Squared distance scaled by the length scale(s): sum(((x - y) / ell)**2)."""
    d = (x - y) / ell
    return jnp.sum(d * d)


def _sqrt_safe(u):
    """sqrt(u) with gradient 0 at u = 0 instead of inf -> NaN (double-where trick)."""
    pos = u > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, u, 1.0)), 0.0)

@jax.custom_jvp
def _m32(u):                                   # (1 + s) e^-s,  s = sqrt(u),  u = 3 r²
    s = _sqrt_safe(u)
    return (1.0 + s) * jnp.exp(-s)


@_m32.defjvp
def _m32_jvp(primals, tangents):
    (u,), (du,) = primals, tangents
    return _m32(u), -0.5 * jnp.exp(-_sqrt_safe(u)) * du          # d/du = -e^-s / 2


@jax.custom_jvp
def _m52(u):                                   # (1 + s + s²/3) e^-s,  s = sqrt(u),  u = 5 r²
    s = _sqrt_safe(u)
    return (1.0 + s + u / 3.0) * jnp.exp(-s)


@_m52.defjvp
def _m52_jvp(primals, tangents):
    (u,), (du,) = primals, tangents
    return _m52(u), _m52_d1(u) * du


@jax.custom_jvp
def _m52_d1(u):                                # d/du = -(1 + s) e^-s / 6
    s = _sqrt_safe(u)
    return -(1.0 + s) * jnp.exp(-s) / 6.0


@_m52_d1.defjvp
def _m52_d1_jvp(primals, tangents):
    (u,), (du,) = primals, tangents
    return _m52_d1(u), jnp.exp(-_sqrt_safe(u)) / 12.0 * du       # d²/du² = e^-s / 12


# ---------------------------------------------------------------------- #
# Kernels: k(x, y, params) -> scalar,  x, y : (d,)
# ---------------------------------------------------------------------- #
def rbf(x, y, params):
    """Squared exponential. Infinitely differentiable -> safe with any operator."""
    return params["sigma"] * jnp.exp(-0.5 * _sqdist(x, y, params["ell"]))

def rbf2d(x, y, params):
    """2D version of rbf3d: product of 1D squared exponentials in x and y.
    x, y are (2,) arrays: index 0, 1 = x, y. Infinitely differentiable."""
    return (params["sigma"]
            * jnp.exp(-0.5 * _sqdist(x[0], y[0], params["ellx"]))
            * jnp.exp(-0.5 * _sqdist(x[1], y[1], params["elly"])))

def rbf3d(x, y, params):
    """Product of 1D squared exponentials, one length scale per axis (Molina et al. 2023, eq. 6).
    x, y are (3,) arrays: index 0, 1, 2 = x, y, z. Infinitely differentiable."""
    return (params["sigma"]
            * jnp.exp(-0.5 * _sqdist(x[0], y[0], params["ellx"]))
            * jnp.exp(-0.5 * _sqdist(x[1], y[1], params["elly"]))
            * jnp.exp(-0.5 * _sqdist(x[2], y[2], params["ellz"])))

def matern12(x, y, params):
    """Matérn ν=1/2 (exponential). Not differentiable at x = y -> plain GP only."""
    r = _sqrt_safe(_sqdist(x, y, params["ell"]))
    return params["sigma"] ** 2 * jnp.exp(-r)


def matern32(x, y, params):
    """Matérn ν=3/2. Up to a 1st-order operator per argument (∇, ∇·), not ∇²."""
    return params["sigma"] ** 2 * _m32(3.0 * _sqdist(x, y, params["ell"]))


def matern52(x, y, params):
    """Matérn ν=5/2. Up to a 2nd-order operator per argument (∇² on both x and y)."""
    return params["sigma"] ** 2 * _m52(5.0 * _sqdist(x, y, params["ell"]))


def rational_quadratic(x, y, params):
    """(1 + r²/(2α))^-α. Infinitely differentiable. α -> ∞ recovers rbf."""
    a = params["alpha"]
    return params["sigma"] ** 2 * (1.0 + _sqdist(x, y, params["ell"]) / (2.0 * a)) ** (-a)


def periodic(x, y, params):
    """Product of 1D periodic kernels: exp(-2 Σ_d sin²(π (x_d - y_d) / p_d) / ell_d²)."""
    s = jnp.sin(jnp.pi * (x - y) / params["period"]) / params["ell"]
    return params["sigma"] ** 2 * jnp.exp(-2.0 * jnp.sum(s * s))


def linear(x, y, params):
    """bias² + sigma² x·y. Non-stationary."""
    return params["bias"] ** 2 + params["sigma"] ** 2 * jnp.dot(x, y)


def polynomial(x, y, params, degree: int = 2):
    """(sigma² x·y + bias²)^degree. Fix another degree with functools.partial."""
    return (params["sigma"] ** 2 * jnp.dot(x, y) + params["bias"] ** 2) ** degree


# ---------------------------------------------------------------------- #
# Registry
# ---------------------------------------------------------------------- #
KERNELS = {
    "rbf": rbf,
    "rbf2d": rbf2d,
    "rbf3d": rbf3d,
    "matern12": matern12,
    "matern32": matern32,
    "matern52": matern52,
    "rq": rational_quadratic,
    "periodic": periodic,
    "linear": linear,
    "polynomial": polynomial,
}

_DEFAULT_PARAMS = {
    "rbf":        {"sigma": 1.0, "ell": 1.0},
    "rbf2d":      {"sigma": 1.0, "ellx": 1.0, "elly": 1.0},
    "rbf3d":      {"sigma": 1.0, "ellx": 1.0, "elly": 1.0, "ellz": 1.0},
    "matern12":   {"sigma": 1.0, "ell": 1.0},
    "matern32":   {"sigma": 1.0, "ell": 1.0},
    "matern52":   {"sigma": 1.0, "ell": 1.0},
    "rq":         {"sigma": 1.0, "ell": 1.0, "alpha": 1.0},
    "periodic":   {"sigma": 1.0, "ell": 1.0, "period": 1.0},
    "linear":     {"sigma": 1.0, "bias": 1.0},
    "polynomial": {"sigma": 1.0, "bias": 1.0},
}

_INF = float("inf")
# Highest derivative order allowed on EACH argument (∇² on x and on y needs >= 2).
MAX_DERIV_PER_ARG = {
    "rbf": _INF, "rbf2d": _INF, "rbf3d": _INF, "rq": _INF, "periodic": _INF, "linear": _INF, "polynomial": _INF,
    "matern52": 2, "matern32": 1, "matern12": 0,
}


def get_kernel(name: str):
    if name not in KERNELS:
        raise ValueError(f"Unknown kernel {name!r}. Choose from {tuple(KERNELS)}.")
    return KERNELS[name]


def default_params(name: str) -> dict[str, jnp.ndarray]:
    """Fresh copy of starting hyperparameters (also shows which keys a kernel needs)."""
    get_kernel(name)
    return {k: jnp.asarray(v) for k, v in _DEFAULT_PARAMS[name].items()}


# ---------------------------------------------------------------------- #
# Point sets -> matrix
# ---------------------------------------------------------------------- #
def gram(kernel, X, Y, params):
    """Evaluate a pointwise kernel on two point sets.

    X : (N, d) or (d,),  Y : (M, d) or (d,),  d = 2 or 3  ->  (N, M, *out_shape)

    `kernel` can be any f(x, y, params), including operator-applied kernels
    (scalar output -> (N, M); d x d output -> (N, M, d, d)).
    """
    X, Y = jnp.atleast_2d(X), jnp.atleast_2d(Y)
    if X.shape[-1] != Y.shape[-1] or X.shape[-1] not in DIMS:
        raise ValueError(f"Expected points of shape (N, d), d in {DIMS}, same d for X and Y; "
                         f"got X {X.shape}, Y {Y.shape}.")
    k_row = jax.vmap(kernel, in_axes=(None, 0, None))              # one x vs all Y -> (M,)
    return jax.vmap(k_row, in_axes=(0, None, None))(X, Y, params)  # all X        -> (N, M)


# ---------------------------------------------------------------------- #
# Verbose / standalone
# ---------------------------------------------------------------------- #
def run(verbose: bool = False) -> dict:
    # Verbose output belongs here, never inside the kernels: they are traced by
    if verbose:
        pass  # TODO: e.g. list kernels, plot k(r), check a Gram matrix is positive definite
    return KERNELS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Basic kernel functions for PIGP.")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    return run(verbose=args.verbose)


if __name__ == "__main__":
    main()