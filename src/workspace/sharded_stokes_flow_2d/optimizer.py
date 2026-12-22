import json
import time

import jax
import jax.numpy as jnp
import jaxopt
from jax import jit
from jax.scipy.linalg import solve_triangular

from k_matrix import ϵ

# theta_ini
theta_init = jnp.array([
    1.4, -1.2, -1.2,   # u1-u1
   1.4, -1.2, -1.2,   # u1-u2
    1.4, -1.2, -1.2,   # u2-u2
   0.0, -1.2, -1.2,   # u1-p
   0.0, -1.2, -1.2,   # u2-p
    1.4, -1.2, -1.2,   # p-p
])

PARAM_BLOCKS = ["u1u1", "u1u2", "u2u2", "u1p", "u2p", "pp"]

def report_theta(theta):
    print(f"  {'block':<6}{'gamma':>9}{'lx':>9}{'ly':>9}")
    for i, name in enumerate(PARAM_BLOCKS):
        g  = float(theta[3*i])
        log_lx = float((theta[3*i + 1]))
        log_ly = float((theta[3*i + 2]))
        note = ""
        print(f"  {name:<6}{g:>9.3f}{log_lx:>9.3f}{log_ly:>9.3f}{note}")

# report_theta(final_params)


class Optimizer:
    def __init__(self, kmat, data, outdir, verbose=False, theta_init=theta_init, nm_iter=500):
        self.kmat, self.y, self.outdir, self.verbose, self.theta_init = kmat, data.y, outdir, verbose, theta_init
        self.logGP, self.logGP_safe = jit(self._logGP), jit(self._logGP_safe)
        self.nm_iter = nm_iter
        self.fun = lambda th: self.logGP(jax.lax.stop_gradient(th))
        print(f"This is the initial value of logGP {self.fun(theta_init)}")
        print(f"Initial value: {float(self.fun(theta_init)):.4e}")

    def _logGP(self, theta):
        y = self.y
        noise = jnp.ones_like(y)*ϵ
        K = self.kmat.build(theta)
        K = jnp.triu(K) + jnp.triu(K, 1).T
        L     = jnp.linalg.cholesky(K + jnp.diag(noise))
        v     = solve_triangular(L, y, lower=True)
        n     = len(y)
        nll = 0.5 * jnp.dot(v, v) + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * n * jnp.log(2.0 * jnp.pi)
        return jnp.where(jnp.all(jnp.isfinite(L)) & jnp.isfinite(nll), nll, 1e12)

    def _logGP_safe(self, theta):
        y = self.y
        K = self.kmat.build(theta)
        K = jnp.triu(K) + jnp.triu(K, 1).T + ϵ * jnp.eye(len(y))
        # check PD on a gradient-free copy; if it fails, swap in the identity so the gradient stays finite
        ok = jnp.all(jnp.isfinite(jnp.linalg.cholesky(jax.lax.stop_gradient(K))))
        K = jnp.where(ok, K, jnp.eye(len(y)))
        L = jnp.linalg.cholesky(K)
        v = solve_triangular(L, y, lower=True)
        nll = 0.5 * v @ v + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * len(y) * jnp.log(2 * jnp.pi)
        return jnp.where(ok, nll, jnp.inf)

    def run_nelder_mead(self, init_params, fun, maxiter=500, tol=1e-5):
        iter_count, evals, self.history = [0], [], []
        def fun_rec(th):
            v = fun(th)
            jax.debug.callback(lambda x: evals.append(float(x)), v)
            return v
        def callback(xk):
            iter_count[0] += 1
            self.history.append(min(evals))      # best NLL so far
            msg = f"Nelder-Mead Iteration {iter_count[0]}"
            if self.verbose and iter_count[0] % 10 == 0:
                msg += f"   value {float(fun(xk)):.4f}"
            print(msg, flush=True)
        solver = jaxopt.ScipyMinimize(
            fun=fun_rec,
            method="Nelder-Mead",
            tol=tol,
            maxiter=maxiter,
            callback=callback,
            options={"adaptive": True},
        )
        res = solver.run(init_params)
        if self.verbose:
            s = res.state
            print(f"[NM] success {bool(s.success)}  iters {int(s.iter_num)}  f evals {int(s.num_fun_eval)}  value {float(s.fun_val):.4f}")
        return res.params, res.state

    def run_lbfgs(self, init_params, fun, maxiter=200, tol=1e-5):
        solver = jaxopt.LBFGS(
            fun=fun,
            maxiter=maxiter,
            tol=tol,
            stop_if_linesearch_fails=True
        )
        res = solver.run(init_params)
        if self.verbose:
            s = res.state
            print(f"[L-BFGS] iters {int(s.iter_num)}  value {float(s.value):.4f}  |grad| {float(s.error):.3e}  line search failed {bool(s.failed_linesearch)}")
        return res.params, res.state

    def check(self, theta, label):
        if not self.verbose:
            return
        g = jax.grad(self.logGP)(theta)
        print("grad finite:", bool(jnp.all(jnp.isfinite(g))), " max|grad|:", float(jnp.abs(g).max()))
        report_theta(theta)
        self.kmat.check(theta, label)

    def run(self):
        th, best = self.theta_init, float(self.fun(self.theta_init))
        final_params, _ = self.run_nelder_mead(th, self.fun, maxiter=self.nm_iter, tol=1e-3)
        print("NM optimization done!")
        with open(f"{self.outdir}/hyper_nm.json", "w", newline="") as f:
            json.dump([float(x) for x in final_params], f)
        self.check(final_params, "after NM")

        # final_params, _ = self.run_lbfgs(final_params, self.logGP_safe, maxiter=200, tol=1e-5)
        # print("LBFGS optimization done!")
        # with open(f"{self.outdir}/hyper_lbfgs.json", "w", newline="") as f:
        #     json.dump([float(x) for x in final_params], f)
        # self.check(final_params, "after L-BFGS")
        return final_params

    def grid_search(self, screen_iter=50, max_step=3.0):
        logGP, fun = self.logGP, self.fun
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
        results, candidates = [], []
        alphas, logls = range(0, 16, 2), range(-28, -4, 2)
        total_entries = len(alphas) * len(logls)
        done_marker = 0
        for i in alphas:
            print(f"running for alpha = {i*0.1}")
            for j in logls:
                print(f"running for logl = {j*0.1}")
                t0 = time.perf_counter()
                alpha, logl = round(i*0.1, 1), round(j*0.1, 1)
                theta_init = theta_grid(alpha, logl)
                nll_before = float(logGP(theta_init))
                theta_nm, _ = self.run_nelder_mead(theta_init, fun, maxiter=screen_iter, tol=1e-3)
                nll_nm = float(logGP(theta_nm))
                optimized_theta, nll_after = theta_nm, nll_nm

                step = float(jnp.max(jnp.abs(optimized_theta - theta_init)))
                if not jnp.isfinite(nll_after) or nll_after >= 1e11:
                    reason = "K not positive definite"
                elif nll_after >= nll_before:
                    reason = "did not move"
                elif step > max_step:
                    reason = f"theta moved {step:.1f} (> {max_step})"
                else:
                    reason = None
                exploded = reason is not None

                run = {
                    "alpha": float(alpha),
                    "logl": float(logl),
                    "nll_before": nll_before,
                    "nll_after": nll_after,
                    "exploded": exploded,
                    "reason": reason,
                    "theta_before": [float(x) for x in theta_init],
                    "theta_after": [float(x) for x in optimized_theta],
                }
                results.append(run)
                if not exploded:
                    candidates.append(run)
                    candidates.sort(key=lambda r: r["nll_after"])
                    if best is None or nll_after < best["nll_after"]:
                        best = run
                status = f"EXPLODED ({reason})" if exploded else "candidate"
                print(f"   nll {nll_before:.2f} -> {nll_after:.2f}   {status}   [{time.perf_counter() - t0:.0f} s]")
                with open(f"{self.outdir}/grid_search_results.json", "w") as f:
                    json.dump({"best": best, "candidates": candidates, "runs": results}, f, indent=2)
                done_marker += 1
                print(f"grid search is {done_marker}/{total_entries} done!  ({len(candidates)} candidates so far)")
        return best, results