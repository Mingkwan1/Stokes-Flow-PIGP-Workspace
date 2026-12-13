"""
posterior.py — objective and GP posterior for the PIGP pipeline.

    post = Posterior(km)
    post.loss(theta)                                        # nlp / N_train, the optimizer's objective
    Lc, alpha = post.factorize(theta)                       # K = Lc Lc^T,  alpha = K^-1 y
    mean, std = post.predict(theta, Lc, alpha, R, "u1")     # any training kind
    mean      = post.predict_mean(theta, alpha, R, "f1")
    pred      = post.predict_u(theta, Lc, alpha, R)         # {"u1": (mean, std), ...}
    preds     = post.predict_sets(theta, Lc, alpha, T)      # every test set of DataPrep.test_sets()

The jitted functions are built once per Posterior, so repeated calls do not recompile.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

jax.config.update("jax_enable_x64", True)


class Posterior:
    def __init__(self, km, batch: int | None = 256, verbose: bool = False):
        self.km = km
        self.batch = batch          # test points per prediction call (memory ~ batch * n_train); None = all at once
        self.verbose = verbose
        self.comps = tuple(f"u{a+1}" for a in range(km.dim))
        self.neg_log_posterior = jax.jit(self._neg_log_posterior)
        self.factorize = jax.jit(self._factorize)
        self._predict = jax.jit(self._predict_impl, static_argnames=("star",))
        self._predict_mean = jax.jit(self._predict_mean_impl, static_argnames=("star",))

    # ------------------------------------------------------------------ #
    # Objective
    # ------------------------------------------------------------------ #
    def _neg_log_posterior(self, theta):
        """-log p(theta | data): GP negative log likelihood + Jeffreys prior term sum(theta)."""
        km = self.km
        Lc = jnp.linalg.cholesky(km.build_K(theta))
        v = solve_triangular(Lc, km.y, lower=True)
        # jeffreys_nlp = jnp.sum(theta)
        return (0.5 * jnp.dot(v, v) + jnp.sum(jnp.log(jnp.diag(Lc)))
                + 0.5 * km.n_train * jnp.log(2.0 * jnp.pi))
            # + jeffreys_nlp

    def loss(self, theta):
        """L = nlp / N_train."""
        return self.neg_log_posterior(theta) / self.km.n_train

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _factorize(self, theta):
        Lc = jnp.linalg.cholesky(self.km.build_K(theta))
        alpha = solve_triangular(Lc.T, solve_triangular(Lc, self.km.y, lower=True), lower=False)
        return Lc, alpha

    def _predict_impl(self, theta, Lc, alpha, R_star, star):
        Q = self.km.build_K_star(theta, star, R_star)
        mean = Q @ alpha
        V = solve_triangular(Lc, Q.T, lower=True)
        prior = self.km.prior_var(theta, star, R_star)
        std = jnp.sqrt(jnp.clip(prior - jnp.sum(V ** 2, axis=0), 0.0))
        return mean, std

    def _predict_mean_impl(self, theta, alpha, R_star, star):
        return self.km.build_K_star(theta, star, R_star) @ alpha

    def _batched(self, fn, R_star):
        """Apply fn to R_star in batches of self.batch rows (last batch padded -> one compiled shape)."""
        R_star = jnp.asarray(R_star)
        n, b = R_star.shape[0], self.batch
        if b is None or n <= b:
            return fn(R_star)
        pad = (-n) % b
        Rp = jnp.concatenate([R_star, jnp.repeat(R_star[-1:], pad, axis=0)])
        outs = [fn(Rp[i:i + b]) for i in range(0, n + pad, b)]
        if isinstance(outs[0], tuple):
            return tuple(jnp.concatenate(o)[:n] for o in zip(*outs))
        return jnp.concatenate(outs)[:n]

    def predict(self, theta, Lc, alpha, R_star, star: str):
        """Posterior mean and standard deviation of `star` at R_star."""
        return self._batched(lambda R: self._predict(theta, Lc, alpha, R, star=star), R_star)

    def predict_mean(self, theta, alpha, R_star, star: str):
        """Posterior mean of any training kind (u_a, f_a, s, ...) at R_star."""
        return self._batched(lambda R: self._predict_mean(theta, alpha, R, star=star), R_star)

    def predict_u(self, theta, Lc, alpha, R_star) -> dict:
        """{"u1": (mean, std), ...} as numpy arrays."""
        return {c: tuple(np.asarray(v) for v in self.predict(theta, Lc, alpha, R_star, c))
                for c in self.comps}

    def predict_sets(self, theta, Lc, alpha, T: dict) -> dict:
        """Velocity predictions on every test set from DataPrep.test_sets():
        {"vol": {u..}, "grids": {tag: {u..}}, "lines": {tag: {"u1": (mean, std)}}}."""
        return {
            "vol": self.predict_u(theta, Lc, alpha, T["R_vol"]),
            "grids": {tag: self.predict_u(theta, Lc, alpha, g[2]) for tag, g in T["grids"].items()},
            "lines": {tag: {"u1": tuple(np.asarray(v) for v in self.predict(theta, Lc, alpha, R, "u1"))}
                      for tag, (_, R) in T["lines"].items()},
        }

    def save_results(self, path, theta_init, theta_opt, T: dict, preds: dict, ref: dict) -> None:
        """theta and the plane predictions (mean, std, reference) to an .npz file."""
        results = {}
        for tag, (XX, HH, _) in T["grids"].items():
            results.update({f"{tag}_X": XX, f"{tag}_H": HH})
            for c, (m, s) in preds["grids"][tag].items():
                results.update({f"{tag}_{c}_mean": m, f"{tag}_{c}_std": s, f"{tag}_{c}_ref": ref[tag][c]})
        np.savez(path, theta_init=np.asarray(theta_init), theta_opt=np.asarray(theta_opt), **results)
        print(f"[save] {path}", flush=True)