"""
main.py — run the PIGP pipeline: points -> K -> optimization -> posterior -> errors -> plots.

    uv run python src/workspace/shared_stokes_flow_3d/main.py --shape cylinder --run-name test3d                 # 3D (Adam)
    uv run python src/workspace/shared_stokes_flow_3d/main.py --shape sinusoidal --dim 2 --run-name test2d       # 2D (Nelder-Mead + L-BFGS)
    uv run python src/workspace/shared_stokes_flow_3d/main.py --shape cylinder --run-name quick --shitty_pc -v   # small check on a PC
    uv run python src/workspace/shared_stokes_flow_3d/main.py --help                                             # all options, by module

Run name: everything goes to runs/<run-name>/. Same name again -> the cached optimization is
reused (if the settings match); new name -> fresh optimization. No name -> timestamp.
Optimizer options live in optimizer.py, FEM options in diagnostics.py.
"""

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import jax
import numpy as np

from data_prep import DIMS, SHAPES, DataPrep
from diagnostic import Diagnostics
from k_matrix import KMatrix
from optimizer import Optimizer
from plotting import Plotter
from posterior import Posterior


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PIGP pipeline.")
    p.add_argument("--shape", choices=SHAPES, required=True)
    p.add_argument("--dim", type=int, choices=DIMS, default=3)
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--shitty_pc", action="store_true", help="Thin the training points (quick check on a PC).")
    p.add_argument("--coupled", action="store_true",
                   help="Add u_a-u_b and u-p cross kernels (default: cross-correlations zero).")
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--overwrite", action="store_true", help="Redo the optimization for this run name.")
    Optimizer.add_args(p)
    Diagnostics.add_args(p)
    return p


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_name):
        raise ValueError(f"Run name {run_name!r}: use only letters, digits, '.', '_' and '-'.")
    out = Path(args.runs_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)

    # 1. Data preparation
    dp = DataPrep(args.shape, dim=args.dim, verbose=args.verbose)
    # 2. Big K kernel mattrix is created
    km = KMatrix(dp.run(), eta=dp.η, L=dp.L, FBODY=dp.FBODY, coupled=args.coupled,
                 local=args.shitty_pc, verbose=args.verbose)
    # 3. Posterior is calculated and the FEM actual solution is loaded or created (if not already cached). The FEM solution is used for error diagnostics.
    post = Posterior(km, verbose=args.verbose)
    diag = Diagnostics.from_args(args, dp, km, post, fem_cache_dir=args.runs_dir, verbose=args.verbose)
    # 4.1 Optimizer is defined
    opt = Optimizer.from_args(args, args.dim, verbose=args.verbose)
    # 5. Plotter is defined
    plotter = Plotter(dim=args.dim, verbose=args.verbose)

    n = {k: R.shape[0] for k, R, _ in km.blocks}
    print(f"[setup] JAX device: {jax.devices()[0]}   (backend: {jax.default_backend()})")
    if jax.default_backend() == "cpu":
        print("[setup] WARNING: running on the CPU. For the GPU: uv add \"jax[cuda12]\" "
              "and submit the job to a GPU node (see run_gpu.sh).")
    print(f"[setup] run: {run_name}   output: {out}/")
    print(f"[setup] {args.dim}D {args.shape}   a = {dp.a}   R0 = {dp.R0:.3f}   F = {float(dp.FBODY[0]):.3f}"
          + ("   LOCAL mode" if args.shitty_pc else ""))
    print(f"[setup] reference: {diag.ref_name}")
    print(f"[setup] wall {n['u1']} pts, periodic {n['Sp']} pts, interior {n['s']} pts ->  ntrain = {km.n_train}")
    print(f"[setup] kernels: {km.kernel_names}  ->  theta ({km.n_theta},)   optimizer: {opt.method}")

    theta_init = km.default_theta()
    t0 = time.time()
    L0 = float(post.loss(theta_init))
    print(f"[init] L = nlp / N = {L0:.6e}   (compile + 1 eval: {time.time() - t0:.1f} s)")
    if not np.isfinite(L0):
        raise RuntimeError("Initial K is not positive definite: increase eps.")

    # 6. Test points created 
    T = dp.test_sets()
    ref = diag.reference_for(T)
    diagnose = diag.diagnose_fn(T, ref)
    print(f"[init] {diagnose(theta_init)[2]}")

    meta = {"dim": args.dim, "shape": args.shape, "local": args.shitty_pc, "n_train": km.n_train,
            "kernel": km.kernel_name, "coupled": km.coupled, "eps": km.eps}

    # 4.2 Optimizer is run
    res = opt.run(post.loss, theta_init, diagnose=diagnose, cache_dir=out, meta=meta, overwrite=args.overwrite)
    theta_opt = res.theta
    L_opt = float(post.loss(theta_opt))
    print(f"[opt] {res.n_iter} iterations in {res.time:.1f} s   L = {L_opt:.6e}"
          + ("   (cached)" if res.from_cache else ""))
    print(km.theta_table(theta_opt))
    if args.verbose:
        km.run(theta_opt)

    # 7. Prediction made and results saved
    Lc, alpha = post.factorize(theta_opt)
    preds = post.predict_sets(theta_opt, Lc, alpha, T)
    diag.report(out / "error_stats.txt", [
        f"run = {run_name}   {args.dim}D {args.shape}   a = {dp.a}   L = {dp.L}   R0 = {dp.R0}   "
        f"F = {float(dp.FBODY[0])}" + ("   LOCAL mode" if args.shitty_pc else ""),
        f"ntrain = {km.n_train}   L = nlp / N = {L_opt:.6e}   {opt.method} iterations = {res.n_iter}",
    ], theta_opt, alpha, T, preds, ref)
    plotter.plot_all(out, dp, T, preds, ref, res.history, ref_label=diag.ref_label)
    post.save_results(out / "results.npz", theta_init, theta_opt, T, preds, ref)
    return dp, km, res


if __name__ == "__main__":
    main()