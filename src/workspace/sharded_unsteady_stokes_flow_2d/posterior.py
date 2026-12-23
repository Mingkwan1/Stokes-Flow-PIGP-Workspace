import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular, cho_solve

from k_matrix import ϵ, no_cross
from kernel_functions import (rbf,
                              build_k_u1Ru1, build_k_u1Ru2, build_k_u1Ru3,
                              build_k_u2Ru1, build_k_u2Ru2, build_k_u2Ru3,
                              build_k_u3Ru1, build_k_u3Ru2, build_k_u3Ru3,
                              build_k_u1Rp, build_k_u2Rp, build_k_u3Rp,
                              build_k_u1f1, build_k_u1f2, build_k_u1f3,
                              build_k_u2f1, build_k_u2f2, build_k_u2f3,
                              build_k_u3f1, build_k_u3f2, build_k_u3f3,
                              build_k_u1s, build_k_u2s, build_k_u3s)

gram = lambda f: jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
pts  = lambda d: jnp.stack([d["xcoord"], d["ycoord"], d["zcoord"]], axis=1)


class Posterior:
    """plane "xy": test points (x_test, y_test, 0) on z = 0. plane "xz": (x_test, 0, y_test) on y = 0."""
    def __init__(self, kmat, data, verbose=False, test_points=None, plane="xy"):
        self.kmat, self.y, self.t, self.verbose = kmat, data.y, data.train, verbose
        self.n_test_x, self.n_test_y = 50, 50
        n_test = self.n_test_x * self.n_test_y
        self.x_test, self.y_test = test_points if test_points is not None else self.t.points_grid(n_test, n_cols=self.n_test_x)
        self.x_test, self.y_test = jnp.asarray(self.x_test), jnp.asarray(self.y_test)
        self.plane = plane
        zero = jnp.zeros_like(self.x_test)
        Y, Z = (self.y_test, zero) if plane == "xy" else (zero, self.y_test)
        self.u1_test, self.u2_test, self.u3_test = ({"id": i, "xcoord": self.x_test, "ycoord": Y,
                                                     "zcoord": Z} for i in ("u1", "u2", "u3"))

    def build_Q(self, theta):
        t, u1_test, u2_test, u3_test = self.t, self.u1_test, self.u2_test, self.u3_test
        X1, X2, X3      = pts(u1_test), pts(u2_test), pts(u3_test)
        Xw1, Xw2, Xw3   = pts(t.u1_wall), pts(t.u2_wall), pts(t.u3_wall)
        k = gram(rbf)
        t11, t12, t13, t22, t23, t33 = theta[0:4], theta[4:8], theta[8:12], theta[12:16], theta[16:20], theta[20:24]
        k_uu = jnp.block([[k(t11, X1, Xw1), k(t12, X1, Xw2), k(t13, X1, Xw3)],
                          [k(t12, X2, Xw1), k(t22, X2, Xw2), k(t23, X2, Xw3)],
                          [k(t13, X3, Xw1), k(t23, X3, Xw2), k(t33, X3, Xw3)]])
        k_uRu = jnp.block([[build_k_u1Ru1(u1_test, t.u1_inlet, theta), build_k_u1Ru2(u1_test, t.u2_inlet, theta), build_k_u1Ru3(u1_test, t.u3_inlet, theta)],
                           [build_k_u2Ru1(u2_test, t.u1_inlet, theta), build_k_u2Ru2(u2_test, t.u2_inlet, theta), build_k_u2Ru3(u2_test, t.u3_inlet, theta)],
                           [build_k_u3Ru1(u3_test, t.u1_inlet, theta), build_k_u3Ru2(u3_test, t.u2_inlet, theta), build_k_u3Ru3(u3_test, t.u3_inlet, theta)]])
        k_uRp = jnp.block([[build_k_u1Rp(u1_test, t.p_inlet, theta)],
                           [build_k_u2Rp(u2_test, t.p_inlet, theta)],
                           [build_k_u3Rp(u3_test, t.p_inlet, theta)]])
        k_uf  = jnp.block([[build_k_u1f1(u1_test, t.f1_interior, theta), build_k_u1f2(u1_test, t.f2_interior, theta), build_k_u1f3(u1_test, t.f3_interior, theta)],
                           [build_k_u2f1(u2_test, t.f1_interior, theta), build_k_u2f2(u2_test, t.f2_interior, theta), build_k_u2f3(u2_test, t.f3_interior, theta)],
                           [build_k_u3f1(u3_test, t.f1_interior, theta), build_k_u3f2(u3_test, t.f2_interior, theta), build_k_u3f3(u3_test, t.f3_interior, theta)]])
        k_us  = jnp.block([[build_k_u1s(u1_test, t.s_interior, theta)],
                           [build_k_u2s(u2_test, t.s_interior, theta)],
                           [build_k_u3s(u3_test, t.s_interior, theta)]])
        Q = jnp.block([
                [k_uu,  k_uRu,   k_uRp,   k_uf,   k_us ],
            ])
        return Q

    def build_K_startstar(self, theta):
        X1, X2, X3 = pts(self.u1_test), pts(self.u2_test), pts(self.u3_test); k = gram(rbf)
        t11, t12, t13, t22, t23, t33 = theta[0:4], theta[4:8], theta[8:12], theta[12:16], theta[16:20], theta[20:24]
        return jnp.block([[k(t11, X1, X1), k(t12, X1, X2), k(t13, X1, X3)],
                          [k(t12, X2, X1), k(t22, X2, X2), k(t23, X2, X3)],
                          [k(t13, X3, X1), k(t23, X3, X2), k(t33, X3, X3)]])

    def cal_posterior(self, final_params):
        final_params = no_cross(final_params) # turn off to turn back to original
        y = self.y
        noise = jnp.ones_like(y)*ϵ
        K = self.kmat.build(final_params)
        K = jnp.triu(K) + jnp.triu(K, 1).T
        if self.verbose:
            print("min eig K:", float(jnp.linalg.eigvalsh(K).min()), " ϵ =", ϵ)
        Q = self.build_Q(theta = final_params)
        L     = jnp.linalg.cholesky(K + jnp.diag(noise))
        assert jnp.all(jnp.isfinite(L)), "Cholesky failed: K + ϵI is not positive definite"
        # only the diagonal of K** is needed for the std: rbf(x, x) = exp(theta0) for each velocity block
        # (build_K_startstar gives the full matrix, 3n x 3n)
        n = self.x_test.shape[0]
        K_starstar_diag = jnp.concatenate([jnp.full(n, jnp.exp(final_params[i])) for i in (0, 12, 20)])
        # α = K \ δ f = L^t \ (L | δ f)
        α = cho_solve((L, True), y)

        # μpost = μ(x*) + (K*)^t K \ δy(x) = μ(x*) + (K*)^t . α
        μpost = Q @ α
        # Kpost = K** - (K*)^t K | K*
        #       = K** - W
        # W_ij  = v_i . v_j
        # v_i   = (L | c_i) ; c_i the i-th column of K*, i-th row of (K*)^t
        V     = solve_triangular(L, Q.T, lower=True)
        Kpost_diag = K_starstar_diag - jnp.sum(V * V, axis=0)       # = diag(K** - V.T @ V)
        std  = jnp.sqrt(jnp.clip(Kpost_diag, 0.0))
        return (μpost[:n], std[:n]), (μpost[n:2*n], std[n:2*n]), (μpost[2*n:], std[2*n:])