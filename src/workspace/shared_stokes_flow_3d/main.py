"""
main.py — run the PIGP pipeline.

    python main.py --shape cylinder --run-name test1 -v                    # 3D, full run (supercomputer)
    python main.py --shape cylinder --run-name test1 -v --local            # 3D, small run to check on a PC
    python main.py --shape sinusoidal --dim 2 --run-name test2d -v         # 2D

Run name: results go to runs/<run-name>/. Same name again -> the cached optimization is
reused (if the settings match); new name -> fresh optimization. No name -> a timestamp,
i.e. always a fresh run.
"""

import argparse
import re
from datetime import datetime
from pathlib import Path

import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve

from data_prep import DIMS, SHAPES, DataPrep
from k_matrix import KMatrix
from optimizer import Optimizer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PIGP pipeline.")
    p.add_argument("--shape", choices=SHAPES, required=True)
    p.add_argument("--dim", type=int, choices=DIMS, default=3, help="2D channel or 3D pipe.")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--local", "--shiity_pc", action="store_true",
                   help="Small run to check the pipeline on a local PC.")
    # run / cache
    p.add_argument("--run-name", default=None,
                   help="Same name -> reuse cached optimization; new name -> fresh run. "
                        "Default: timestamp (always fresh).")
    p.add_argument("--runs-dir", default="runs", help="Folder that holds one subfolder per run.")
    p.add_argument("--overwrite", action="store_true",
                   help="Redo the optimization even if this run name already has a result.")
    # optimizer
    p.add_argument("--method", choices=Optimizer.METHODS, default="adam")
    p.add_argument("--adam-iter", type=int, default=1000)
    p.add_argument("--adam-lr", type=float, default=1e-2)
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--diag-every", type=int, default=0, help="0 = no diagnose line.")
    p.add_argument("--grad-tol", type=float, default=1e-3)
    p.add_argument("--nm-maxiter", type=int, default=500)
    p.add_argument("--lbfgs-maxiter", type=int, default=100)
    return p


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_name):
        raise ValueError(f"Run name {run_name!r}: use only letters, digits, '.', '_' and '-'.")
    run_dir = Path(args.runs_dir) / run_name
    print(f"[main] run name: {run_name}   ({run_dir}/)   {args.dim}D {args.shape}", flush=True)

    # 1) Data preparation
    dp = DataPrep(args.shape, dim=args.dim, verbose=args.verbose)
    points = dp.run()

    # 2) K matrix (dimension is read from the points)
    km = KMatrix(points, eta=dp.η, L=dp.L, FBODY=dp.FBODY,
                 local=args.local, verbose=args.verbose)

    # 3) Optimization
    def neg_log_posterior(theta):
        # TODO: replace with the full negative log posterior (add the log prior,
        # Molina et al. 2023 eq. 28-29). For now: negative log marginal likelihood.
        c, low = cho_factor(km.build_K(theta), lower=True)
        alpha = cho_solve((c, low), km.y)
        return (0.5 * km.y @ alpha + jnp.sum(jnp.log(jnp.diag(c)))
                + 0.5 * km.n_train * jnp.log(2 * jnp.pi))

    diagnose = None   # TODO: theta -> (..., ..., "line to print"), e.g. error vs the analytic solution

    meta = {"dim": args.dim, "shape": args.shape, "local": args.local, "n_train": km.n_train,
            "kernel": km.kernel_name, "eps": km.eps}
    opt = Optimizer(method=args.method, verbose=args.verbose,
                    adam_lr=args.adam_lr, adam_iter=args.adam_iter,
                    print_every=args.print_every, diag_every=args.diag_every, grad_tol=args.grad_tol,
                    nm_maxiter=args.nm_maxiter, lbfgs_maxiter=args.lbfgs_maxiter)
    res = opt.run(neg_log_posterior, km.default_theta(), diagnose=diagnose,
                  cache_dir=run_dir, meta=meta, overwrite=args.overwrite)

    # 4) K at the optimized theta (inspected when verbose)
    K = km.run(res.theta)

    return dp, km, res, K


if __name__ == "__main__":
    main()