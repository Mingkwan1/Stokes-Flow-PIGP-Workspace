"""
example run code
uv run python src/workspace/sharded_stokes_flow_3d/main.py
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
from data_prep import DIMS, INTERIOR, INTERIORS, SHAPES, DataPrep
from diagnostic import Diagnostics
from k_matrix import KMatrix, ϵ
from optimizer import PARAM_MODE, PARAMS, Optimizer, theta_init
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
    p.add_argument("--n_iter", type=int, default=2500)
    p.add_argument("--params", choices=PARAMS, default=PARAM_MODE)
    p.add_argument("--interior", choices=INTERIORS, default=INTERIOR)
    p.add_argument("--sparse", type=int, nargs="?", const=200, default=0)      # number of velocity points replacing the wall
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.mode == "load" and args.hyper_path is None:
        p.error("--mode load needs --hyper_path")
    print("devices:", jax.devices())
    timings["Imports"] = round(IMPORT_TIME, 2)
    print(f"[time] Imports: {IMPORT_TIME:.2f} s")

    with step("Data"):
        data = DataPrep(args.shape, args.dim, args.verbose, n_sparse=args.sparse,
                        fem_cache=HERE / "output" / f"fem_sparse_{args.shape}.npz", interior=args.interior)
    OUTPUT_DIR = HERE / "output" / (f"{datetime.now():%Y%m%d}_N_train{len(data.y)}_{args.shape}_{args.mode}_{args.params}_{args.interior}_{args.n_iter}"
                                    + (f"_sparse{args.sparse}" if args.sparse else ""))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    diag = Diagnostics(data.groups, data.y, args.verbose, OUTPUT_DIR)

    with step("K matrix (compile + build)"):
        kmat = KMatrix(data, args.verbose, diag)
        kmat.build(theta_init).block_until_ready()
        kmat.check(theta_init, "theta_init")

    with step(f"Optimization ({args.mode})"):
        opt = Optimizer(kmat, data, OUTPUT_DIR, args.verbose, n_iter=args.n_iter,
                        params=args.params)
        th0 = opt.theta_start
        if args.mode == "single":
            final_params = opt.run()
        elif args.mode == "grid":
            best, results = opt.grid_search()
            if best is None:
                raise SystemExit(f"every grid start exploded, see {OUTPUT_DIR / 'grid_search_results.json'}")
            final_params, th0 = jnp.array(best["theta_after"]), jnp.array(best["theta_before"])
        else:
            final_params = jnp.array(json.loads(args.hyper_path.read_text()))

    plot = Plotter(data, OUTPUT_DIR, args.verbose)
    if opt.history:
        with step("Loss plot"):
            plot.loss(opt.history)
    means, refs = {}, {}
    for plane in ("xy", "xz"):          # xy: z = 0 plane, xz: y = 0 plane
        with step(f"Posterior ({plane})"):
            post = Posterior(kmat, data, args.verbose, plane=plane)
            (u1_mean, u1_std), (u2_mean, u2_std), (u3_mean, u3_std) = post.cal_posterior(final_params)
            u1_mean.block_until_ready()
        with step(f"Reference ({plane})"):
            fem = plot.fem(post.x_test, post.y_test, HERE / "output" / f"fem_reference_{args.shape}_{plane}.npz", plane)
        with step(f"Profiles ({plane})"):
            xp, yp = plot.profile_points()
            (p1, s1), (p2, s2), (p3, s3) = Posterior(kmat, data, args.verbose, test_points=(xp, yp), plane=plane).cal_posterior(final_params)
            fem_p = plot.fem(xp, yp, HERE / "output" / f"fem_profiles_{args.shape}_{plane}.npz", plane)
            plot.profiles(xp, yp, {"u_x": (p1, s1), "u_y": (p2, s2), "u_z": (p3, s3)}, fem_p, plane=plane)
        with step(f"Plotting ({plane})"):
            plot.plot(post, u1_mean, u1_std, u2_mean, u2_std, u3_mean, u3_std, fem)
        means.update({f"{k}_{plane}": m for k, m in (("u_x", u1_mean), ("u_y", u2_mean), ("u_z", u3_mean))})
        refs.update({f"{k}_{plane}": fem[k] for k in ("u_x", "u_y", "u_z")})
    with step("Summary"):
        diag.save_summary(OUTPUT_DIR / "report.json", opt.logGP, th0, final_params, means, refs,
                          epsilon=float(ϵ), maxiter=args.n_iter, params=args.params, interior=args.interior,
                          timings=timings)
    print(f"\n[time] total {sum(timings.values()):.1f} s   output: {OUTPUT_DIR}")
    plot.show()          # xy and xz windows together, after everything is saved; not counted in the timings


if __name__ == "__main__":
    main()