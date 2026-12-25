import json
import time

import jax
import jax.numpy as jnp
import jaxopt
import numpy as np
import optax
from jax import jit
from jax.scipy.linalg import solve_triangular

from k_matrix import ϵ

ADAM_LR = 1e-3        # Fujita's value

# Which hyperparameters the optimizer moves. Change it here or with --params on the command line.
#   "full"    all 40 entries of theta (6 u-u blocks, 3 u-p blocks, p-p)
#   "indep"   16: (gamma, lx, ly, lz) of u1u1, u2u2, u3u3, pp. The 6 cross blocks get amplitude e^CROSS_OFF,
#             i.e. independent priors (Fujita's thesis; suggested in Molina et al. Sec. 2)
#   "axisym"  9: (gamma, lx, lr) of u1u1, u2u2 = u3u3, pp with ly = lz = lr, cross blocks off.
#             The pipe is round, so u_y / u_z and the y / z directions are interchangeable
# theta stays 40 numbers everywhere else (kernel, K, posterior, hyper_*.json): z -> theta_from_z(z) -> logGP
PARAMS = ("full", "indep", "axisym")
PARAM_MODE = "indep"       # not "axisym": it ties ly = lz, and lz is now the time scale
CROSS_OFF = -20.0

def theta_from_z(z, mode):
    if mode == "full":
        return z
    off = jnp.array([CROSS_OFF, 0.0, 0.0, 0.0])
    if mode == "indep":
        u1, u2, u3, p = z[0:4], z[4:8], z[8:12], z[12:16]
    else:
        r = lambda i: jnp.stack([z[i], z[i + 1], z[i + 2], z[i + 2]])
        u1, u2, p = r(0), r(3), r(6)
        u3 = u2
    return jnp.concatenate([u1, off, off, u2, off, u3, off, off, off, p])

def z_from_theta(theta, mode):
    if mode == "full":
        return theta
    if mode == "indep":
        return jnp.concatenate([theta[0:4], theta[12:16], theta[20:24], theta[36:40]])
    return jnp.array([theta[0], theta[1], theta[2], theta[12], theta[13], theta[14], theta[36], theta[37], theta[38]])

# Fujita's start
theta_init = jnp.array([
    0.0, -0.5, -0.5, -0.5,   # u1-u1 alpha lx ly lt
    0.0, -0.5, -0.5, -0.5,   # u1-u2
    0.0, -0.5, -0.5, -0.5,   # u1-u3
    0.0, -0.5, -0.5, -0.5,   # u2-u2
    0.0, -0.5, -0.5, -0.5,   # u2-u3
    0.0, -0.5, -0.5, -0.5,   # u3-u3
    0.0, -0.5, -0.5, -0.5,   # u1-p
    0.0, -0.5, -0.5, -0.5,   # u2-p
    0.0, -0.5, -0.5, -0.5,   # u3-p
    0.0, -0.5, -0.5, -0.5,   # p-p
])

# theta_init = jnp.array([
#     1.2, -1.2, -1.2, -1.2,   # u1-u1 alpha lx ly lz
#    1.2, -1.2, -1.2, -1.2,  # u1-u2
#    1.2, -1.2, -1.2, -1.2,  # u1-u3
#     1.2, -1.2, -1.2, -1.2,   # u2-u2
#     1.2, -1.2, -1.2, -1.2,   # u2-u3
#     1.2, -1.2, -1.2, -1.2,   # u3-u3
#    0.0, -1.2, -1.2,-1.2,   # u1-p
#    0.0, -1.2, -1.2, -1.2,  # u2-p
#    0.0, -1.2, -1.2, -1.2,  # u3-p
#     1.2, -1.2, -1.2, -1.2,   # p-p
# ])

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
    print(f"  {'block':<6}{'gamma':>9}{'lx':>9}{'ly':>9}{'lt':>9}")
    for i, name in enumerate(PARAM_BLOCKS):
        g  = float(theta[4*i])
        log_lx = float((theta[4*i + 1]))
        log_ly = float((theta[4*i + 2]))
        log_lz = float((theta[4*i + 3]))
        note = ""
        print(f"  {name:<6}{g:>9.3f}{log_lx:>9.3f}{log_ly:>9.3f}{log_lz:>9.3f}{note}")

# report_theta(final_params)


class Optimizer:
    def __init__(self, kmat, data, outdir, verbose=False, theta_init=theta_init, n_iter=500,
                 params=PARAM_MODE):
        self.kmat, self.y, self.outdir, self.verbose, self.theta_init = kmat, data.y, outdir, verbose, theta_init
        self.n_iter, self.params = n_iter, params
        self.history, self.last_history = [], []      # NLL per iteration, for the loss plot
        self.logGP, self.logGP_safe = jit(self._logGP), jit(self._logGP_safe)
        self.fun = lambda th: self.logGP(jax.lax.stop_gradient(th))
        self.to_theta = lambda z: theta_from_z(z, params)
        self.fun_z = lambda z: self.logGP_safe(self.to_theta(z))
        self.z_init = z_from_theta(theta_init, params)
        self.theta_start = self.to_theta(self.z_init)        # = theta_init with the cross blocks off unless "full"
        print(f"[params] {params}: optimizing {len(self.z_init)} hyperparameters")
        print(f"This is the initial value of logGP {self.fun(self.theta_start)}")
        print(f"Initial value: {float(self.fun(self.theta_start)):.4e}")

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

    def run_adam(self, init_params, fun, maxiter=200):
        solver = jaxopt.OptaxSolver(fun=fun, opt=optax.adam(ADAM_LR), maxiter=maxiter)
        params, state = init_params, solver.init_state(init_params)
        update = jax.jit(solver.update)
        self.last_history, best = [], (float("inf"), init_params)
        for i in range(maxiter):
            new_params, state = update(params, state)
            value = float(state.value)                # NLL at params, before this step
            print(f"Adam Iteration {i + 1}   value {value:.4f}", flush=True)
            if not (np.isfinite(value) and bool(jnp.all(jnp.isfinite(new_params)))):
                print("Adam stopped: K is not positive definite")
                break
            self.last_history.append(value)
            if value < best[0]:
                best = (value, params)
            params = new_params
        return best[1], state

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
        self.fun(self.theta_start)                     # compile
        t = time.time()
        for k in range(10):
            float(self.fun(self.theta_start + 0.01 * k))
        per_eval = (time.time() - t) / 10
        print(f"{per_eval:.3f} s/eval  ->  grid ~ {n_evals * per_eval / 3600:.1f} h")

    def run(self):
        z, _ = self.run_adam(self.z_init, self.fun_z, maxiter=self.n_iter)
        final_params = self.to_theta(z)
        self.history.append({"label": "Adam", "start": 0, "values": self.last_history})
        print("Adam optimization done!")
        with open(f"{self.outdir}/hyper_adam.json", "w", newline="") as f:
            json.dump([float(x) for x in final_params], f)
        self.check(final_params, "after Adam")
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
        self.benchmark(total_entries * 4 * screen_iter)
        done_marker = 0
        for i in alphas:
            print(f"running for alpha = {i*0.1}")
            for j in logls:
                print(f"running for logl = {j*0.1}")
                t0 = time.perf_counter()
                alpha, logl = round(i*0.1, 1), round(j*0.1, 1)
                z0 = z_from_theta(theta_grid(alpha, logl), self.params)     # unless "full": cross blocks off
                theta_init = self.to_theta(z0)
                nll_before = float(logGP(theta_init))
                z_adam, _ = self.run_adam(z0, self.fun_z, maxiter=screen_iter)
                theta_adam = self.to_theta(z_adam)
                nll_adam = float(logGP(theta_adam))
                optimized_theta, nll_after = theta_adam, nll_adam

                step = float(jnp.max(jnp.abs(z_adam - z0)))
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