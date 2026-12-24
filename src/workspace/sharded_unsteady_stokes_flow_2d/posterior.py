import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve_triangular

from data_prep import L, T_MAX, width
from k_matrix import ϵ, no_cross
from kernel_functions import (rbf, build_k_u1Ru1, build_k_u1Ru2, build_k_u2Ru1, build_k_u2Ru2,
                              build_k_u1Rp, build_k_u2Rp, build_k_u1f1, build_k_u1f2,
                              build_k_u2f1, build_k_u2f2, build_k_u1s, build_k_u2s)

# Test times: 0, DT_TEST, 2*DT_TEST, ..., T_END_TEST
T_END_TEST = T_MAX     # keep <= T_MAX, there is no training data after T_MAX
DT_TEST = 0.016        # keep a multiple of DT (0.0008), so the reference has the same times

gram = lambda f: jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
pts  = lambda d: jnp.stack([d["xcoord"], d["ycoord"], d["time"]], axis=1)


class Posterior:
    def __init__(self, kmat, data, verbose=False, test_points=None, test_times=None):
        self.kmat, self.y, self.t, self.verbose = kmat, data.y, data.train, verbose
        self.n_test_x, self.n_test_y = 50, 50
        X, E = jnp.meshgrid(jnp.linspace(0.0, L, self.n_test_x), jnp.linspace(-0.5, 0.5, self.n_test_y), indexing="ij")
        Y = E * width(X, self.t.a)      # E = +-0.5 is the wall, X = 0 and L the inlet and outlet
        self.x_test, self.y_test = test_points if test_points is not None else (X.ravel(), Y.ravel())
        self.t_test = jnp.arange(round(T_END_TEST / DT_TEST) + 1) * DT_TEST if test_times is None else jnp.asarray(test_times)

    def build_Q(self, theta, time):
        """Covariance between (u1, u2) at the test points at one time and all the training data."""
        t = self.t
        u1_test = u2_test = {"xcoord": self.x_test, "ycoord": self.y_test, "time": jnp.full_like(self.x_test, time)}
        X, Xw1, Xw2 = pts(u1_test), pts(t.u1_wall), pts(t.u2_wall)
        k = gram(rbf)
        k_uu = jnp.block([[k(theta[0:4], X, Xw1), k(theta[4:8], X, Xw2)],
                          [k(theta[4:8], X, Xw1), k(theta[12:16], X, Xw2)]])
        k_uRu = jnp.block([[build_k_u1Ru1(u1_test, t.u1_inlet, theta), build_k_u1Ru2(u1_test, t.u2_inlet, theta)],
                           [build_k_u2Ru1(u2_test, t.u1_inlet, theta), build_k_u2Ru2(u2_test, t.u2_inlet, theta)]])
        k_uRp = jnp.block([[build_k_u1Rp(u1_test, t.p_inlet, theta)],
                           [build_k_u2Rp(u2_test, t.p_inlet, theta)]])
        k_uf  = jnp.block([[build_k_u1f1(u1_test, t.f1_interior, theta), build_k_u1f2(u1_test, t.f2_interior, theta)],
                           [build_k_u2f1(u2_test, t.f1_interior, theta), build_k_u2f2(u2_test, t.f2_interior, theta)]])
        k_us  = jnp.block([[build_k_u1s(u1_test, t.s_interior, theta)],
                           [build_k_u2s(u2_test, t.s_interior, theta)]])
        return jnp.block([[k_uu, k_uRu, k_uRp, k_uf, k_us]])

    def cal_posterior(self, final_params):
        """Returns (u1_mean, u1_std), (u2_mean, u2_std), each of shape (number of test times, number of test points)."""
        final_params = no_cross(final_params)
        y = self.y
        K = self.kmat.build(final_params)
        K = jnp.triu(K) + jnp.triu(K, 1).T
        if self.verbose:
            print("min eig K:", float(jnp.linalg.eigvalsh(K).min()), " ϵ =", ϵ)
        # K and its Cholesky factor are the same for every test time, so they are computed once
        Lc = jnp.linalg.cholesky(K + ϵ * jnp.eye(len(y)))
        del K
        assert jnp.all(jnp.isfinite(Lc)), "Cholesky failed: K + ϵI is not positive definite"
        # α = K \ δ f = L^t \ (L | δ f)
        α = cho_solve((Lc, True), y)

        n = self.x_test.shape[0]
        # diagonal of K**: rbf(x, x) = exp(theta0) for each velocity
        K_starstar_diag = jnp.concatenate([jnp.full(n, jnp.exp(final_params[i])) for i in (0, 12)])

        @jax.jit
        def at_time(time, Lc, α):
            Q = self.build_Q(final_params, time)
            # μpost = (K*)^t . α
            # Kpost = K** - V^t V,  V = L | K*
            V = solve_triangular(Lc, Q.T, lower=True)
            return Q @ α, jnp.sqrt(jnp.clip(K_starstar_diag - jnp.sum(V * V, axis=0), 0.0))

        res = [at_time(time, Lc, α) for time in self.t_test]
        μpost, std = jnp.stack([m for m, _ in res]), jnp.stack([s for _, s in res])
        return (μpost[:, :n], std[:, :n]), (μpost[:, n:], std[:, n:])