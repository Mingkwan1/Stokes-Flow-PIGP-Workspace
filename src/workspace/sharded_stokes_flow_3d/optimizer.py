import json
import time

import jax
import jax.numpy as jnp
import jaxopt
from jax import jit
from jax.scipy.linalg import solve_triangular

from k_matrix import ϵ

# Which optimizer run() uses. Change it here or with --optimizer on the command line.
#   "nm"        Nelder-Mead only
#   "lbfgs"     L-BFGS only (on logGP_safe)
#   "nm+lbfgs"  Nelder-Mead, then L-BFGS from its result
OPTIMIZERS = ("nm", "lbfgs", "nm+lbfgs")
OPTIMIZER = "nm"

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

PARAM_BLOCKS = ["u1u1", "u1u2", "u1u3", "u2u2", "u2u3", "u3u3", "u1p", "u2p", "u3p", "pp"]

def report_theta(theta):
    print(f"  {'block':<6}{'gamma':>9}{'lx':>9}{'ly':>9}{'lz':>9}")
    for i, name in enumerate(PARAM_BLOCKS):
        g  = float(theta[4*i])
        log_lx = float((theta[4*i + 1]))
        log_ly = float((theta[4*i + 2]))
        log_lz = float((theta[4*i + 3]))
        note = ""
        print(f"  {name:<6}{g:>9.3f}{log_lx:>9.3f}{log_ly:>9.3f}{log_lz:>9.3f}{note}")

# report_theta(final_params)


class Optimizer:
    def __init__(self, kmat, data, outdir, verbose=False, theta_init=theta_init, nm_iter=500, method=OPTIMIZER):
        self.kmat, self.y, self.outdir, self.verbose, self.theta_init = kmat, data.y, outdir, verbose, theta_init
        self.nm_iter, self.method = nm_iter, method
        self.history, self.last_history = [], []      # NLL per iteration, for the loss plot
        self.logGP, self.logGP_safe = jit(self._logGP), jit(self._logGP_safe)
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

    def run_nelder_mead(self, init_params, fun, maxiter=500, tol=1e-3):
        iter_count, evals, hist = [0], [], []
        def fun_rec(th):
            # records every NLL evaluation (works under jaxopt's jit); NM's best value at an iteration
            # is the lowest NLL evaluated so far, so the loss history needs no extra evaluations
            v = fun(th)
            jax.debug.callback(lambda x: evals.append(float(x)), v)
            return v
        def callback(xk):
            iter_count[0] += 1
            hist.append(min(evals))
            msg = f"Nelder-Mead Iteration {iter_count[0]}"
            if self.verbose and iter_count[0] % 10 == 0:
                msg += f"   value {hist[-1]:.4f}"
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
        self.last_history = evals[:1] + hist          # iteration 0 = the start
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
        # same as solver.run, but one update at a time so the NLL of every iteration is kept
        params, state = init_params, solver.init_state(init_params)
        update = jax.jit(solver.update)
        self.last_history = [float(state.value)]
        for _ in range(maxiter):
            params, state = update(params, state)
            self.last_history.append(float(state.value))
            if float(state.error) <= tol or bool(state.failed_linesearch):
                break
        res = jaxopt.OptStep(params=params, state=state)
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

    def save_history(self):
        with open(f"{self.outdir}/loss_history.json", "w") as f:
            json.dump(self.history, f)

    def benchmark(self, n_evals):
        self.fun(self.theta_init)                     # compile
        t = time.time()
        for k in range(10):
            float(self.fun(self.theta_init + 0.01 * k))
        per_eval = (time.time() - t) / 10
        print(f"{per_eval:.3f} s/eval  ->  grid ≥ {n_evals * per_eval / 3600:.1f} h (more if NM keeps hitting non-PD K)")

    def run(self):
        final_params = self.theta_init
        if self.method in ("nm", "nm+lbfgs"):
            final_params, _ = self.run_nelder_mead(final_params, self.fun, maxiter=self.nm_iter, tol=1e-3)
            self.history.append({"label": "Nelder-Mead", "start": 0, "values": self.last_history})
            print("NM optimization done!")
            with open(f"{self.outdir}/hyper_nm.json", "w", newline="") as f:
                json.dump([float(x) for x in final_params], f)
            self.check(final_params, "after NM")

        if self.method in ("lbfgs", "nm+lbfgs"):
            final_params, _ = self.run_lbfgs(final_params, self.logGP_safe, maxiter=200, tol=1e-5)
            start = len(self.history[-1]["values"]) - 1 if self.history else 0
            self.history.append({"label": "L-BFGS", "start": start, "values": self.last_history})
            print("LBFGS optimization done!")
            with open(f"{self.outdir}/hyper_lbfgs.json", "w", newline="") as f:
                json.dump([float(x) for x in final_params], f)
            self.check(final_params, "after L-BFGS")
        self.save_history()
        return final_params

    def grid_search(self, screen_iter=50, max_step=3.0):
        logGP, fun = self.logGP, self.fun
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
        results, candidates = [], []
        alphas, logls = range(0, 16, 2), range(-28, -4, 2)
        total_entries = len(alphas) * len(logls)
        self.benchmark(total_entries * (len(self.theta_init) + 1 + 2 * screen_iter))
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
                    "nll_history": self.last_history,
                }
                results.append(run)
                self.history.append({"label": "exploded" if exploded else "candidate", "start": 0,
                                     "values": self.last_history, "alpha": float(alpha), "logl": float(logl)})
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
                self.save_history()
        if best is not None:
            self.history.append({"label": "best", "start": 0, "values": best["nll_history"]})
            self.save_history()
        return best, results