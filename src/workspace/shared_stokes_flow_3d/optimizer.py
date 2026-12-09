"""
optimizer.py — hyperparameter optimization for the PIGP pipeline.

Methods
    "adam"      optax.adam from theta0 (your reference loop):
                prints L and |grad L| every print_every iterations, the diagnose line every
                diag_every iterations, stops when |grad L| < grad_tol twice in a row,
                raises if L is not finite, returns the LAST theta.
    "nm_lbfgs"  Nelder–Mead (scipy, gradient-free, as in Molina et al. 2023) to get close,
                then L-BFGS (optax.lbfgs with zoom line search), same printing/stopping rules.

fun      : theta (1D array) -> scalar L. Must be JAX-traceable (jit + grad).
           In the pipeline: Posterior.loss (negative log posterior / N).
diagnose : optional, theta -> tuple whose element [2] is a printable line (or just a str).
verbose  : adds a settings summary, per-iteration time and step size, theta at every
           printed iteration, and theta* at the end.

Standalone (checks the optimizers on the Rosenbrock function, minimum at theta = 1):
    python optimizer.py --method adam -v
    python optimizer.py --method nm_lbfgs -v

From main.py (the command-line options are defined here, in add_args):
    Optimizer.add_args(parser)
    opt = Optimizer.from_args(args, dim, verbose=args.verbose)    # 2D: nm_lbfgs only
    res = opt.run(post.loss, theta0, diagnose=..., cache_dir=out, meta={...})

Cache (cache_dir given):
    no saved result in cache_dir           -> fresh run, result saved there
    saved result, same settings            -> loaded, no optimization (res.from_cache = True)
    saved result, different settings       -> error listing the differences
                                              (use a new run name, or overwrite=True)
    "Settings" = optimizer settings + theta0 + meta (e.g. dim, shape, local mode, n_train).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import scipy.optimize

jax.config.update("jax_enable_x64", True)

DEFAULTS = dict(adam_lr=1e-3, adam_iter=10000, grad_tol=0.1, print_every=25, diag_every=100,
                nm_maxiter=500, nm_xatol=1e-4, nm_fatol=1e-4, nm_step=0.5,
                lbfgs_maxiter=100, lbfgs_memory=10)
CLI_KEYS = ("adam_iter", "adam_lr", "grad_tol", "print_every", "diag_every",
            "nm_maxiter", "lbfgs_maxiter")


@dataclass
class OptResult:
    theta: jnp.ndarray        # last theta
    value: float              # L = fun(theta)
    method: str
    n_iter: int               # iterations run in total
    message: str              # why it stopped
    time: float               # seconds
    history: dict = field(default_factory=dict)   # per iteration: stage, iter, L, grad_norm
    from_cache: bool = False


class Optimizer:
    METHODS = ("adam", "nm_lbfgs")
    CACHE_NPZ, CACHE_JSON = "optimization.npz", "optimization.json"

    def __init__(self, method: str = "adam", verbose: bool = False,
                 adam_lr: float = DEFAULTS["adam_lr"], adam_iter: int = DEFAULTS["adam_iter"],
                 print_every: int = DEFAULTS["print_every"], diag_every: int = DEFAULTS["diag_every"],
                 grad_tol: float = DEFAULTS["grad_tol"],
                 nm_maxiter: int = DEFAULTS["nm_maxiter"], nm_xatol: float = DEFAULTS["nm_xatol"],
                 nm_fatol: float = DEFAULTS["nm_fatol"], nm_step: float = DEFAULTS["nm_step"],
                 lbfgs_maxiter: int = DEFAULTS["lbfgs_maxiter"], lbfgs_memory: int = DEFAULTS["lbfgs_memory"]):
        if method not in self.METHODS:
            raise ValueError(f"Unknown method {method!r}. Choose from {self.METHODS}.")
        self.method = method
        self.verbose = verbose
        self.adam_lr, self.adam_iter = adam_lr, adam_iter
        self.print_every = max(1, int(print_every))
        self.diag_every = int(diag_every)          # 0 = never
        self.grad_tol = grad_tol
        self.nm_maxiter, self.nm_xatol, self.nm_fatol = nm_maxiter, nm_xatol, nm_fatol
        self.nm_step = nm_step      # initial simplex size (scipy's default is 0.00025 for zero entries)
        self.lbfgs_maxiter, self.lbfgs_memory = lbfgs_maxiter, lbfgs_memory

    # ------------------------------------------------------------------ #
    # Command line
    # ------------------------------------------------------------------ #
    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        """Add the optimizer options to a parser (main.py calls this)."""
        g = parser.add_argument_group("optimizer")
        g.add_argument("--method", choices=Optimizer.METHODS, default=None,
                       help="Default: adam for 3D, nm_lbfgs for 2D (2D runs nm_lbfgs only).")
        for k in CLI_KEYS:
            g.add_argument("--" + k.replace("_", "-"), type=type(DEFAULTS[k]), default=DEFAULTS[k])

    @classmethod
    def from_args(cls, args, dim: int, verbose: bool = False) -> "Optimizer":
        method = args.method or ("nm_lbfgs" if dim == 2 else "adam")
        if dim == 2 and method != "nm_lbfgs":
            raise ValueError("2D runs use Nelder-Mead + L-BFGS only: drop --method or use --method nm_lbfgs.")
        return cls(method=method, verbose=verbose, **{k: getattr(args, k) for k in CLI_KEYS})

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def run(self, fun, theta0, diagnose=None, cache_dir: str | Path | None = None,
            meta: dict | None = None, overwrite: bool = False) -> OptResult:
        """Minimize fun from theta0. With cache_dir, reuse a saved result whose settings
        match, otherwise run fresh and save the result there."""
        theta0 = jnp.asarray(theta0, dtype=jnp.float64)
        config = self._config(theta0, meta)

        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            if (cache_dir / self.CACHE_JSON).exists() and not overwrite:
                return self._load(cache_dir, config)

        res = self._optimize(fun, theta0, diagnose)
        if cache_dir is not None:
            self._save(res, cache_dir, config)
        return res

    def _optimize(self, fun, theta0, diagnose) -> OptResult:
        self._hist = {"stage": [], "iter": [], "L": [], "grad_norm": []}
        if self.verbose:
            self._print_setup(theta0)
        t0 = time.time()
        if self.method == "adam":
            theta, n_iter, L, message = self.adam(fun, theta0, diagnose)
        else:
            theta, n1, L, m1 = self.nelder_mead(fun, theta0, diagnose)
            n2, m2 = 0, "skipped (lbfgs_maxiter = 0)"
            if self.lbfgs_maxiter > 0:
                theta, n2, L, m2 = self.lbfgs(fun, theta, diagnose)
            n_iter, message = n1 + n2, f"NM: {m1} | L-BFGS: {m2}"
        res = OptResult(theta=theta, value=L, method=self.method, n_iter=n_iter,
                        message=message, time=time.time() - t0, history=self._hist)
        if self.verbose:
            self._print(f"[Optimizer] theta* {self._fmt(theta, 6)}")
        return res

    # ------------------------------------------------------------------ #
    # Adam
    # ------------------------------------------------------------------ #
    def adam(self, fun, theta0, diagnose=None):
        """Adam from theta0. Prints L and |grad L| every print_every iterations and the line
        diagnose(theta)[2] every diag_every iterations. Returns (last theta, iterations, L, message)."""
        adam = optax.adam(self.adam_lr)

        @jax.jit
        def step(theta, state):
            L, g = jax.value_and_grad(fun)(theta)
            updates, state = adam.update(g, state, theta)
            return (optax.apply_updates(theta, updates), state, L, jnp.linalg.norm(g),
                    optax.global_norm(updates))

        theta, state = theta0, adam.init(theta0)
        n_below, t0 = 0, time.time()
        message = f"reached adam_iter = {self.adam_iter}"
        for it in range(1, self.adam_iter + 1):
            t_it, theta_before = time.time(), theta
            theta, state, L, gnorm, step_norm = step(theta, state)   # L, |grad L| before this update
            L, gnorm = float(L), float(gnorm)
            if not np.isfinite(L):
                raise RuntimeError(f"[Adam] L is not finite at iteration {it}")
            self._record("adam", it, L, gnorm)
            if it % self.print_every == 0:
                self._print_iter("Adam", it, L, gnorm, t0, t_it, theta_before, step_norm)
            if diagnose is not None and self.diag_every and it % self.diag_every == 0:
                self._print_diag("Adam", diagnose, theta)
            n_below = n_below + 1 if gnorm < self.grad_tol else 0
            if n_below == 2:
                message = f"stop: |grad L| < {self.grad_tol:g} twice in a row"
                self._print(f"[Adam] {message}")
                break
        L = float(fun(theta))
        self._print(f"[Adam] done: {it} iterations, L = {L:.6e}   ({time.time() - t0:.0f} s)")
        return theta, it, L, message

    # ------------------------------------------------------------------ #
    # Nelder–Mead
    # ------------------------------------------------------------------ #
    def nelder_mead(self, fun, theta0, diagnose=None):
        """Nelder–Mead from theta0 (no gradients). Prints L every print_every iterations.
        Returns (best simplex vertex, iterations, L, message)."""
        f_jit = jax.jit(fun)

        def f_np(x):
            v = float(f_jit(jnp.asarray(x)))
            return v if np.isfinite(v) else np.inf    # NaN/Inf -> worst vertex, NM moves away

        st = {"it": 0, "t0": time.time(), "last": time.time(), "prev": None}

        def callback(intermediate_result):            # scipy >= 1.11 passes OptimizeResult
            st["it"] += 1
            it, now = st["it"], time.time()
            L, x = float(intermediate_result.fun), jnp.asarray(intermediate_result.x)
            self._record("NM", it, L, float("nan"))
            if it % self.print_every == 0:
                line = f"[NM] iter {it:5d}   L = {L:.6e}   ({now - st['t0']:.0f} s)"
                if self.verbose:
                    dL = abs(st["prev"] - L) if st["prev"] is not None else float("nan")
                    line += f"   |dL| {dL:.2e}   iter {now - st['last']:.2f} s"
                self._print(line)
                if self.verbose:
                    self._print(f"[NM]   theta {self._fmt(x)}")
            if diagnose is not None and self.diag_every and it % self.diag_every == 0:
                self._print_diag("NM", diagnose, x)
            st["last"], st["prev"] = now, L

        # scipy's default simplex moves zero entries by only 0.00025
        x0 = np.asarray(theta0, dtype=float)
        simplex = np.vstack([x0, x0 + self.nm_step * np.eye(x0.size)])
        res = scipy.optimize.minimize(
            f_np, x0, method="Nelder-Mead", callback=callback,
            options={"maxiter": self.nm_maxiter, "xatol": self.nm_xatol,
                     "fatol": self.nm_fatol, "adaptive": True, "initial_simplex": simplex})
        if not np.isfinite(res.fun):
            raise RuntimeError("[NM] L is not finite at every point it tried")
        message = f"{res.message} ({res.nit} it, {res.nfev} evals)"
        self._print(f"[NM] done: {res.nit} iterations, {res.nfev} evaluations, L = {res.fun:.6e}   "
                    f"({time.time() - st['t0']:.0f} s)")
        return jnp.asarray(res.x), int(res.nit), float(res.fun), message

    # ------------------------------------------------------------------ #
    # L-BFGS
    # ------------------------------------------------------------------ #
    def lbfgs(self, fun, theta0, diagnose=None):
        """L-BFGS from theta0, same printing and stopping rules as adam.
        Returns (last theta, iterations, L, message)."""
        solver = optax.lbfgs(memory_size=self.lbfgs_memory)
        value_and_grad = optax.value_and_grad_from_state(fun)   # reuses line-search evaluations

        @jax.jit
        def step(theta, state):
            L, g = value_and_grad(theta, state=state)
            updates, state = solver.update(g, state, theta, value=L, grad=g, value_fn=fun)
            return (optax.apply_updates(theta, updates), state, L, jnp.linalg.norm(g),
                    optax.global_norm(updates))

        theta, state = theta0, solver.init(theta0)
        n_below, t0 = 0, time.time()
        message = f"reached lbfgs_maxiter = {self.lbfgs_maxiter}"
        for it in range(1, self.lbfgs_maxiter + 1):
            t_it, theta_before = time.time(), theta
            theta, state, L, gnorm, step_norm = step(theta, state)   # L, |grad L| before this update
            L, gnorm = float(L), float(gnorm)
            if not np.isfinite(L):
                raise RuntimeError(f"[L-BFGS] L is not finite at iteration {it}")
            self._record("L-BFGS", it, L, gnorm)
            if it % self.print_every == 0:
                n_ls = optax.tree_utils.tree_get(state, "num_linesearch_steps")
                extra = f"   line-search steps {int(n_ls)}" if n_ls is not None else ""
                self._print_iter("L-BFGS", it, L, gnorm, t0, t_it, theta_before, step_norm, extra)
            if diagnose is not None and self.diag_every and it % self.diag_every == 0:
                self._print_diag("L-BFGS", diagnose, theta)
            n_below = n_below + 1 if gnorm < self.grad_tol else 0
            if n_below == 2:
                message = f"stop: |grad L| < {self.grad_tol:g} twice in a row"
                self._print(f"[L-BFGS] {message}")
                break
        L = float(fun(theta))
        self._print(f"[L-BFGS] done: {it} iterations, L = {L:.6e}   ({time.time() - t0:.0f} s)")
        return theta, it, L, message

    # ------------------------------------------------------------------ #
    # Cache
    # ------------------------------------------------------------------ #
    def _config(self, theta0, meta) -> dict:
        """Everything that changes the result. verbose / print_every / diag_every are left out."""
        cfg = {"method": self.method, "theta0": np.asarray(theta0).tolist(), "grad_tol": self.grad_tol}
        if self.method == "adam":
            cfg.update(adam_lr=self.adam_lr, adam_iter=self.adam_iter)
        else:
            cfg.update(nm_maxiter=self.nm_maxiter, nm_xatol=self.nm_xatol, nm_fatol=self.nm_fatol,
                       nm_step=self.nm_step, lbfgs_maxiter=self.lbfgs_maxiter,
                       lbfgs_memory=self.lbfgs_memory)
        cfg["meta"] = meta or {}
        return json.loads(json.dumps(cfg))          # normalise types (tuples -> lists, etc.)

    def _save(self, res: OptResult, cache_dir: Path, config: dict) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = res.history
        npz_tmp = cache_dir / (self.CACHE_NPZ + ".tmp.npz")
        np.savez(npz_tmp, theta=np.asarray(res.theta),
                 h_stage=np.asarray(h["stage"], dtype=str), h_iter=np.asarray(h["iter"], dtype=int),
                 h_L=np.asarray(h["L"], dtype=float), h_grad_norm=np.asarray(h["grad_norm"], dtype=float))
        info = {"config": config, "value": res.value, "method": res.method,
                "n_iter": res.n_iter, "message": res.message, "time": res.time}
        json_tmp = cache_dir / (self.CACHE_JSON + ".tmp")
        json_tmp.write_text(json.dumps(info, indent=2))
        # write-then-rename: a killed job never leaves a half-written cache
        os.replace(npz_tmp, cache_dir / self.CACHE_NPZ)
        os.replace(json_tmp, cache_dir / self.CACHE_JSON)
        self._print(f"[Optimizer] saved result to {cache_dir}/")

    def _load(self, cache_dir: Path, config: dict) -> OptResult:
        info = json.loads((cache_dir / self.CACHE_JSON).read_text())
        saved = info["config"]
        if saved != config:
            diff = self._diff(saved, config)
            raise ValueError(
                f"Run cache {cache_dir}/ was made with different settings:\n  " + "\n  ".join(diff)
                + "\nUse a new run name, or overwrite=True (main.py: --overwrite) to redo it.")
        d = np.load(cache_dir / self.CACHE_NPZ)
        history = {"stage": d["h_stage"].tolist(), "iter": d["h_iter"].tolist(),
                   "L": d["h_L"].tolist(), "grad_norm": d["h_grad_norm"].tolist()}
        res = OptResult(theta=jnp.asarray(d["theta"]), value=info["value"], method=info["method"],
                        n_iter=info["n_iter"], message=info["message"], time=info["time"],
                        history=history, from_cache=True)
        self._print(f"[Optimizer] using cached result from {cache_dir}/ "
                    f"(L = {res.value:.6e}, {res.n_iter} iterations, {res.time:.0f} s originally)")
        if self.verbose:
            self._print(f"[Optimizer] cached run: {res.message}")
            self._print(f"[Optimizer] theta* {self._fmt(res.theta, 6)}")
        return res

    @staticmethod
    def _diff(saved: dict, now: dict, prefix: str = "") -> list[str]:
        out = []
        for k in sorted(set(saved) | set(now)):
            a, b = saved.get(k, "<missing>"), now.get(k, "<missing>")
            if isinstance(a, dict) and isinstance(b, dict):
                out += Optimizer._diff(a, b, prefix + k + ".")
            elif a != b:
                out.append(f"{prefix}{k}: cached {a!r} -> now {b!r}")
        return out

    # ------------------------------------------------------------------ #
    # Bookkeeping and printing (flush=True: shows up immediately in cluster job logs)
    # ------------------------------------------------------------------ #
    def _record(self, stage, it, L, gnorm):
        for k, v in zip(("stage", "iter", "L", "grad_norm"), (stage, it, L, gnorm)):
            self._hist[k].append(v)

    @staticmethod
    def _print(line: str) -> None:
        print(line, flush=True)

    @staticmethod
    def _fmt(theta, precision: int = 4) -> str:
        return np.array2string(np.asarray(theta), precision=precision, max_line_width=200)

    def _print_iter(self, tag, it, L, gnorm, t0, t_it, theta, step_norm, extra=""):
        line = f"[{tag}] iter {it:5d}   L = {L:.6e}   |grad L| = {gnorm:.3e}   ({time.time() - t0:.0f} s)"
        if self.verbose:
            first = " (incl. compile)" if it == 1 else ""
            line += f"   step {float(step_norm):.2e}   iter {time.time() - t_it:.2f} s{first}{extra}"
        self._print(line)
        if self.verbose:
            self._print(f"[{tag}]   theta {self._fmt(theta)}")

    def _print_diag(self, tag, diagnose, theta):
        out = diagnose(theta)
        self._print(f"[{tag}]   {out if isinstance(out, str) else out[2]}")

    def _print_setup(self, theta0) -> None:
        P = "[Optimizer]"
        self._print(f"{P} method = {self.method}   n_params = {theta0.size}   "
                    f"print_every = {self.print_every}   diag_every = {self.diag_every}   "
                    f"grad_tol = {self.grad_tol:g}")
        if self.method == "adam":
            self._print(f"{P} adam: lr = {self.adam_lr:g}, iterations = {self.adam_iter}")
        else:
            self._print(f"{P} NM: maxiter = {self.nm_maxiter}, step = {self.nm_step:g}, "
                        f"xatol = {self.nm_xatol:g}, fatol = {self.nm_fatol:g} (adaptive)")
            self._print(f"{P} L-BFGS: maxiter = {self.lbfgs_maxiter}, memory = {self.lbfgs_memory}")
        self._print(f"{P} theta0 {self._fmt(theta0)}")


# ---------------------------------------------------------------------- #
# CLI (standalone check on the Rosenbrock function)
# ---------------------------------------------------------------------- #
def rosenbrock(theta):
    """Test function: minimum 0 at theta = (1, ..., 1)."""
    return jnp.sum(100.0 * (theta[1:] - theta[:-1] ** 2) ** 2 + (1.0 - theta[:-1]) ** 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check the optimizers on the Rosenbrock function.")
    parser.add_argument("--method", choices=Optimizer.METHODS, default="adam")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--n-params", type=int, default=4)
    parser.add_argument("--print-every", type=int, default=500)
    return parser


def main(argv: list[str] | None = None) -> OptResult:
    args = build_parser().parse_args(argv)
    opt = Optimizer(method=args.method, verbose=args.verbose, print_every=args.print_every,
                    adam_lr=2e-2, adam_iter=3000, grad_tol=1e-6)
    return opt.run(rosenbrock, -jnp.ones(args.n_params))


if __name__ == "__main__":
    main()