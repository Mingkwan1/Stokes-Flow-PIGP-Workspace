"""
example run code
uv run python src/workspace/unsteady_stokes_flow_2d/main.py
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
from data_prep import DIMS, L, N_T, SHAPES, T_MAX, DataPrep
from diagnostic import Diagnostics
from k_matrix import KMatrix, ϵ
from optimizer import PARAM_MODE, PARAMS, Optimizer, theta_init
from plotting import SNAP_TIMES, Plotter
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
    p.add_argument("--n_iter", type=int, default=100)
    p.add_argument("--params", choices=PARAMS, default=PARAM_MODE)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.mode == "load" and args.hyper_path is None:
        p.error("--mode load needs --hyper_path")
    print("devices:", jax.devices())
    timings["Imports"] = round(IMPORT_TIME, 2)
    print(f"[time] Imports: {IMPORT_TIME:.2f} s")

    with step("Data"):
        data = DataPrep(args.shape, args.dim, args.verbose)
    n_sparse = 0 if getattr(data, "sparse_pts", None) is None else len(data.sparse_pts)
    OUTPUT_DIR = HERE / "output" / (f"{datetime.now():%Y%m%d}_{args.shape}_{args.mode}_{args.params}_iter{args.n_iter}"
                                    f"_dt{T_MAX / N_T:g}_N_train{len(data.y)}_" + (f"sparse{n_sparse}" if n_sparse else "nosparse"))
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
    with step("Posterior"):
        post = Posterior(kmat, data, args.verbose)
        # map grid, profile lines and centerline in one calculation, at the test times and the snapshot times
        n_map, (xp, yp), xc = len(post.x_test), plot.profile_points(), np.linspace(0.0, float(L), 100)
        post.x_map, post.y_map = post.x_test, post.y_test
        post.x_test = jnp.concatenate([post.x_map, jnp.asarray(xp), jnp.asarray(xc)])
        post.y_test = jnp.concatenate([post.y_map, jnp.asarray(yp), jnp.zeros(len(xc))])
        times = np.unique(np.round(np.concatenate([np.asarray(post.t_test), SNAP_TIMES]), 9))
        post.t_test = jnp.asarray(times)
        u1, u2 = post.cal_posterior(final_params)
        u1[0].block_until_ready()
    with step("FEM reference"):
        fem = plot.fem(post.x_test, post.y_test, times, HERE / "output" / f"fem_unsteady_{args.shape}.npz")
    maps, prof, center = slice(0, n_map), slice(n_map, n_map + len(xp)), slice(n_map + len(xp), None)
    cut = lambda s: ({"u_x": (u1[0][:, s], u1[1][:, s]), "u_y": (u2[0][:, s], u2[1][:, s])}, {k: v[:, s] for k, v in fem.items()})
    with step("Plots against t"):
        plot.centerline_error(times, *cut(center))
        plot.uncertainty(times, *cut(maps))
    with step("Evolution images"):
        plot.evolution_maps(post, times, *cut(maps))
        plot.evolution_profiles(xp, yp, times, *cut(prof))
    with step("Last snapshot"):          # the steady-code plots, at the last snapshot time
        k = int(np.argmin(np.abs(times - max(SNAP_TIMES))))
        at = lambda pf: ({f: (m_[k], s_[k]) for f, (m_, s_) in pf[0].items()}, {f: v[k] for f, v in pf[1].items()})
        plot.profiles(xp, yp, *at(cut(prof)))
        (pm, fm) = at(cut(maps))
        plot.plot(post, *pm["u_x"], *pm["u_y"], fm)
    with step("Movies"):
        plot.evolution_maps_movie(post, times, *cut(maps))
        plot.evolution_profiles_movie(xp, yp, times, *cut(prof))
    means, refs = {f: v[0] for f, v in cut(maps)[0].items()}, cut(maps)[1]
    with step("Summary"):
        diag.save_summary(OUTPUT_DIR / "report.json", opt.logGP, th0, final_params, means, refs,
                          epsilon=float(ϵ), maxiter=args.n_iter, params=args.params,
                          test_times=[float(t) for t in times],
                          l2_rel_vs_t={f: [float(np.linalg.norm(np.asarray(means[f])[i] - refs[f][i]) / np.linalg.norm(refs[f][i])) if t > 0 else None
                                           for i, t in enumerate(times)] for f in means},
                          timings=timings)
    print(f"\n[time] total {sum(timings.values()):.1f} s   output: {OUTPUT_DIR}")
    plot.show()          # after everything is saved; not counted in the timings


if __name__ == "__main__":
    main()