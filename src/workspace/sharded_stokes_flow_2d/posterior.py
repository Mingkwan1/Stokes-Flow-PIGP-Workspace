import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from data_prep import L, W
from k_matrix import ϵ, no_cross  
from kernel_functions import (rbf, build_k_u1Ru1, build_k_u1Ru2, build_k_u2Ru1, build_k_u2Ru2,
                              build_k_u1Rp, build_k_u2Rp, build_k_u1f1, build_k_u1f2,
                              build_k_u2f1, build_k_u2f2, build_k_u1s, build_k_u2s)

gram = lambda f: jax.vmap(jax.vmap(f, in_axes=(None, None, 0)), in_axes=(None, 0, None))
pts  = lambda d: jnp.stack([d["xcoord"], d["ycoord"]], axis=1)


class Posterior:
    def __init__(self, kmat, data, verbose=False, test_points=None):
        self.kmat, self.y, self.t, self.verbose = kmat, data.y, data.train, verbose
        self.n_test_x, self.n_test_y = 50, 50
        # X, E = jnp.meshgrid(jnp.linspace(0.0, L, self.n_test_x), jnp.linspace(-0.5, 0.5, self.n_test_y), indexing="ij")
        # Y = E * (W + 2*self.t.a*jnp.sin(2*jnp.pi*X/L))      # E = +-0.5 is the wall, X = 0 and L the inlet and outlet
        # self.x_test, self.y_test = test_points if test_points is not None else (X.ravel(), Y.ravel())
        # n_test = self.n_test_x * self.n_test_y
        n_test = 2500
        self.x_test, self.y_test = test_points if test_points is not None else self.t.points_grid(n_test, n_cols=self.n_test_x)
        self.u1_test = {"id":"u1",
                   "xcoord":self.x_test,
                   "ycoord":self.y_test}
        self.u2_test = {"id":"u2",
                    "xcoord":self.x_test,
                    "ycoord":self.y_test}

    def build_Q(self, theta):
        t, u1_test, u2_test = self.t, self.u1_test, self.u2_test
        X1, X2   = pts(u1_test), pts(u2_test)
        Xw1, Xw2 = pts(t.u1_wall), pts(t.u2_wall)
        k = gram(rbf)
        k_uu = jnp.block([[k(theta[0:3], X1, Xw1), k(theta[3:6], X1, Xw2)],
                          [k(theta[3:6], X2, Xw1), k(theta[6:9], X2, Xw2)]])
        k_uRu = jnp.block([[build_k_u1Ru1(u1_test, t.u1_inlet, theta), build_k_u1Ru2(u1_test, t.u2_inlet, theta)],
                           [build_k_u2Ru1(u2_test, t.u1_inlet, theta), build_k_u2Ru2(u2_test, t.u2_inlet, theta)]])
        k_uRp = jnp.block([[build_k_u1Rp(u1_test, t.p_inlet, theta)],
                           [build_k_u2Rp(u2_test, t.p_inlet, theta)]])
        k_uf  = jnp.block([[build_k_u1f1(u1_test, t.f1_interior, theta), build_k_u1f2(u1_test, t.f2_interior, theta)],
                           [build_k_u2f1(u2_test, t.f1_interior, theta), build_k_u2f2(u2_test, t.f2_interior, theta)]])
        k_us  = jnp.block([[build_k_u1s(u1_test, t.s_interior, theta)],
                           [build_k_u2s(u2_test, t.s_interior, theta)]])
        Q = jnp.block([
                [k_uu,  k_uRu,   k_uRp,   k_uf,   k_us ],
            ])
        return Q

    def build_K_startstar(self, theta):
        X1, X2 = pts(self.u1_test), pts(self.u2_test); k = gram(rbf)
        return jnp.block([[k(theta[0:3], X1, X1), k(theta[3:6], X1, X2)],
                          [k(theta[3:6], X2, X1), k(theta[6:9], X2, X2)]])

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
        K_starstar = self.build_K_startstar(theta = final_params)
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
        n = self.x_test.shape[0]
        return (μpost[:n], std[:n]), (μpost[n:], std[n:])