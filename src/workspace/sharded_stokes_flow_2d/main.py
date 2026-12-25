"""
example run code
uv run python src/workspace/shared_stokes_flow_2d/main.py
"""

import argparse
import json
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_t_import = time.perf_counter()
from data_prep import DIMS, SHAPES, DataPrep
from diagnostic import Diagnostics
from k_matrix import KMatrix, ϵ
from optimizer import Optimizer, theta_init
from plotting import Plotter
from posterior import Posterior

IMPORT_TIME = time.perf_counter() - _t_import

HERE = Path(__file__).resolve().parent
timings = {}

@contextmanager
def step(name):
    print(f"\n=== {name} ===", flush=True)
    t0 = time.perf_counter()
    yield
    timings[name] = round(time.perf_counter() - t0, 2)
    print(f"[time] {name}: {timings[name]:.2f} s", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("single", "grid", "load"), default="single")
    p.add_argument("--shape", choices=SHAPES, default="sinusoidal")
    p.add_argument("--dim", type=int, choices=(DIMS,), default=DIMS)
    p.add_argument("--hyper_path", type=Path)
    p.add_argument("--nm_iter", type=int, default=500)
    p.add_argument("--sparse", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.mode == "load" and args.hyper_path is None:
        p.error("--mode load needs --hyper_path")
    print("devices:", jax.devices())
    timings["Imports"] = round(IMPORT_TIME, 2)
    print(f"[time] Imports: {IMPORT_TIME:.2f} s")
 
    with step("Data"):
        data = DataPrep(args.shape, args.dim, args.verbose, n_sparse=50 if args.sparse else 0,
                        fem_cache=HERE / "output" / f"fem_sparse_{args.shape}.npz")
    OUTPUT_DIR = HERE / "output" / (f"{datetime.now():%Y%m%d}_N_train{len(data.y)}_{args.shape}_{args.mode}_{args.nm_iter}_off"
                                + ("_sparse50" if args.sparse else ""))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    diag = Diagnostics(data.groups, data.y, args.verbose)

    with step("K matrix (compile + build)"):
        # if args.sparse == True:
        #     pass
            # data.t["u1_wall"], data.t["u2_wall"] = 1 # the newly generated data from FEM
        # else:
        kmat = KMatrix(data, args.verbose, diag)
        kmat.build(theta_init).block_until_ready()
        kmat.check(theta_init, "theta_init")

    with step(f"Optimization ({args.mode})"):
        opt = Optimizer(kmat, data, OUTPUT_DIR, args.verbose, nm_iter=args.nm_iter)
        th0 = theta_init
        if args.mode == "single":
            final_params = opt.run()
        elif args.mode == "grid":
            best, results = opt.grid_search()
            final_params, th0 = jnp.array(best["theta_after"]), jnp.array(best["theta_before"])
        else:
            final_params = jnp.array(json.loads(args.hyper_path.read_text()))

    with step("Posterior"):
        post = Posterior(kmat, data, args.verbose)
        (u1_mean, u1_std), (u2_mean, u2_std) = post.cal_posterior(final_params)
        u1_mean.block_until_ready()
    plot = Plotter(data, OUTPUT_DIR, args.verbose)
    with step("FEM reference"):
        fem = plot.fem(post.x_test, post.y_test, HERE / "output" / f"fem_reference_{args.shape}.npz")
    if args.mode == "single":
        plot.loss(opt.history)
    with step("Plotting"):
        plot.plot(post, u1_mean, u1_std, u2_mean, u2_std, fem)
    with step("Profiles"):
        xp, yp = plot.profile_points()
        (p1, s1), (p2, s2) = Posterior(kmat, data, args.verbose, test_points=(xp, yp)).cal_posterior(final_params)
        fem_p = plot.fem(xp, yp, HERE / "output" / f"fem_profiles_{args.shape}.npz")
        plot.profiles(xp, yp, {"u_x": (p1, s1), "u_y": (p2, s2)}, fem_p)
    with step("Summary"):
        diag.save_summary(OUTPUT_DIR / "report.json", opt.logGP, th0, final_params,
                          {"u_x": u1_mean, "u_y": u2_mean}, fem,
                          epsilon=float(ϵ), maxiter=500, timings=timings)
    print(f"\n[time] total {sum(timings.values()):.1f} s   output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()