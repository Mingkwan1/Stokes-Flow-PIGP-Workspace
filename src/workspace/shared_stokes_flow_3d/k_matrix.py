"""
K_matrix.py — physics-informed covariance matrix K for 3D Stokes flow (PIGP).

Unknowns : u = (u1, u2, u3) and p, each with its own independent GP prior
           (u_a-u_b (a != b) = 0 and u-p = 0, Fujita Sec. 3.1.2)

Training blocks (order of K and y):
    u_a  = 0                           on R_wall    no-slip
    Su_a = u_a(r) - u_a(r + L e_x) = 0 on R_dSu     periodic velocity
    Sp   = p(r)   - p(r + L e_x)   = 0 on R_sp      periodic pressure
    f_a  = ∂_a p - η ∇² u_a        = F_a on R_f     momentum (Stokes)
    s    = ∇·u                     = 0 on R_s       continuity

theta : flat (16,) = 4 kernels [ux-ux, uy-uy, uz-uz, p-p] x (gamma, log lx, log ly, log lz)

Run modes:
    default        all points, every block evaluated in one go (supercomputer)
    local=True     each point set randomly thinned to <= local_max_points (quick check on a PC)
    chunk=64       evaluate blocks 64 rows at a time (only if memory runs out)

Standalone:
    python K_matrix.py --shape cylinder --verbose            # full size
    python K_matrix.py --shape cylinder --verbose --local    # small, for a local PC

From main.py:
    from K_matrix import KMatrix
    km = KMatrix(dp.points, eta=dp.η, L=dp.L, FBODY=dp.FBODY,
                 local=args.local, verbose=args.verbose)
    K  = km.run(theta)            # build_K + inspect (if verbose)
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from kernel_functions import MAX_DERIV_PER_ARG, get_kernel

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------- #
# Operator combinators on kernels k(r, rp, t)
# unprimed = slot 0 (r), primed = slot 1 (rp). None = identically zero kernel.
# ---------------------------------------------------------------------- #
def D(k, a):
    """∂/∂r_a"""
    return None if k is None else (lambda r, rp, t: jax.grad(k, 0)(r, rp, t)[a])


def Dp(k, a):
    """∂/∂r'_a"""
    return None if k is None else (lambda r, rp, t: jax.grad(k, 1)(r, rp, t)[a])


def Lap(k):
    """∇² w.r.t. r"""
    return None if k is None else (lambda r, rp, t: jnp.trace(jax.hessian(k, 0)(r, rp, t)))


def Lapp(k):
    """∇² w.r.t. r'"""
    return None if k is None else (lambda r, rp, t: jnp.trace(jax.hessian(k, 1)(r, rp, t)))


def mul(c, k):
    return None if k is None else (lambda r, rp, t: c * k(r, rp, t))


def add(*ks):
    ks = [k for k in ks if k is not None]
    if not ks:
        return None
    if len(ks) == 1:
        return ks[0]
    return lambda r, rp, t: sum(k(r, rp, t) for k in ks)


def S(k, e):
    """Periodic difference on slot 0: k(r, rp) - k(r + e, rp)"""
    return None if k is None else (lambda r, rp, t: k(r, rp, t) - k(r + e, rp, t))


def Sp(k, e):
    """Periodic difference on slot 1: k(r, rp) - k(r, rp + e)"""
    return None if k is None else (lambda r, rp, t: k(r, rp, t) - k(r, rp + e, t))


def rbf3d_params(t):
    """theta block (gamma, log lx, log ly, log lz) -> rbf3d params.
    sigma = e^gamma gives Molina's form exp(γ - Σ_d (x_d - y_d)² / (2 l_d²))."""
    return {"sigma": jnp.exp(t[0]),
            "ellx": jnp.exp(t[1]), "elly": jnp.exp(t[2]), "ellz": jnp.exp(t[3])}


# ---------------------------------------------------------------------- #
# K matrix
# ---------------------------------------------------------------------- #
class KMatrix:
    KERNEL_NAMES = ("ux-ux", "uy-uy", "uz-uz", "p-p")
    N_PER_KERNEL = 4                               # (gamma, log lx, log ly, log lz)
    POINT_KEYS = ("R_wall", "R_dSu", "R_sp", "R_f", "R_s")

    def __init__(self, points: dict, eta: float, L: float, FBODY,
                 kernel: str = "rbf3d", theta_to_params=rbf3d_params,
                 eps: float = 1e-3, local: bool = False, local_max_points: int = 100,
                 chunk: int | None = None, verbose: bool = False):
        missing = [k for k in self.POINT_KEYS if k not in points]
        if missing:
            raise KeyError(f"points is missing {missing}; DataPrep must return {self.POINT_KEYS}.")
        if MAX_DERIV_PER_ARG.get(kernel, 0) < 2:
            raise ValueError(f"Kernel {kernel!r} is not smooth enough for ∇² on both arguments.")

        self.kernel_name = kernel
        self.kernel = get_kernel(kernel)
        self.theta_to_params = theta_to_params
        self.eta = float(eta)
        self.L = float(L)
        self.FBODY = jnp.asarray(FBODY)
        self.eps = eps                             # K -> K + eps² I  (Molina et al. 2023)
        self.chunk = chunk                         # None = no chunking; int = rows per batch
        self.local = local
        self.local_max_points = local_max_points
        self.verbose = verbose
        self.n_theta = self.N_PER_KERNEL * len(self.KERNEL_NAMES)

        if local:
            points = self._subsample(points, local_max_points)

        self.blocks = self._make_blocks(points)    # [(kind, R, y_values), ...]
        self.y = jnp.concatenate([v for _, _, v in self.blocks])
        self.n_train = self.y.shape[0]
        sizes = [R.shape[0] for _, R, _ in self.blocks]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])

        self.kfn = self._make_kfn()
        self._assemble_jit = jax.jit(self._assemble)

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _subsample(self, points: dict, m: int, seed: int = 0) -> dict:
        """Random m rows of each point set (fixed seed). Sets of equal size get the same
        rows, so aliases such as R_dSu = R_sp stay identical."""
        out = {}
        for k in self.POINT_KEYS:
            R = points[k]
            n = R.shape[0]
            if n <= m:
                out[k] = R
            else:
                idx = np.sort(np.random.default_rng(seed).choice(n, m, replace=False))
                out[k] = R[idx]
        return out

    def _make_blocks(self, P):
        n_wall, n_dsu, n_sp = P["R_wall"].shape[0], P["R_dSu"].shape[0], P["R_sp"].shape[0]
        n_f, n_s = P["R_f"].shape[0], P["R_s"].shape[0]
        return ([(f"u{a+1}",  P["R_wall"], jnp.zeros(n_wall))           for a in range(3)] +  # no-slip
                [(f"Su{a+1}", P["R_dSu"],  jnp.zeros(n_dsu))            for a in range(3)] +  # u periodic
                [("Sp",       P["R_sp"],   jnp.zeros(n_sp))] +                                # p periodic
                [(f"f{a+1}",  P["R_f"],    jnp.full(n_f, self.FBODY[a])) for a in range(3)] +  # momentum
                [("s",        P["R_s"],    jnp.zeros(n_s))])                                  # continuity

    def default_theta(self) -> jnp.ndarray:
        """gamma = 0, l = 1 for every kernel."""
        return jnp.zeros(self.n_theta)

    def _base(self, i):
        """Base kernel i, reading its 4 parameters from the flat theta."""
        n = self.N_PER_KERNEL
        return lambda r, rp, t: self.kernel(r, rp, self.theta_to_params(t[n * i:n * (i + 1)]))

    def _make_kfn(self) -> dict:
        η = self.eta
        eL = jnp.array([self.L, 0.0, 0.0])

        # ---- base kernels ----
        k_uu = [[self._base(0), None, None],
                [None, self._base(1), None],
                [None, None, self._base(2)]]
        k_pp = self._base(3)
        k_up = [None, None, None]
        k_pu = [None, None, None]

        # ---- derived kernels ----
        k_u_dsu = lambda a, b: Sp(k_uu[a][b], eL)
        k_u_dsp = lambda a:    Sp(k_up[a], eL)
        k_uf    = lambda a, b: add(Dp(k_up[a], b), mul(-η, Lapp(k_uu[a][b])))
        k_us    = lambda a:    add(*[Dp(k_uu[a][b], b) for b in range(3)])

        k_pf    = lambda a: add(Dp(k_pp, a), mul(-η, Lapp(k_pu[a])))
        k_ps    =           add(*[Dp(k_pu[b], b) for b in range(3)])

        k_dsu_dsu = lambda a, b: Sp(S(k_uu[a][b], eL), eL)
        k_dsu_dsp = lambda a:    Sp(S(k_up[a], eL), eL)
        k_dsu_f   = lambda a, b: S(k_uf(a, b), eL)
        k_dsu_s   = lambda a:    S(k_us(a), eL)

        k_dsp_dsp = Sp(S(k_pp, eL), eL)
        k_dsp_f   = lambda b: S(k_pf(b), eL)
        k_dsp_s   = S(k_ps, eL)

        k_ff = lambda a, b: add(D(k_pf(b), a), mul(-η, Lap(k_uf(a, b))))
        k_fs = lambda a:    add(D(k_ps, a),    mul(-η, Lap(k_us(a))))
        k_ss = add(*[D(k_us(a), a) for a in range(3)])

        # ---- (row kind, column kind) -> kernel; only one triangle is stored ----
        u, Su, f = (lambda a: f"u{a+1}"), (lambda a: f"Su{a+1}"), (lambda a: f"f{a+1}")
        R3 = range(3)
        kfn = {}
        kfn.update({(u(a), u(b)):    k_uu[a][b]       for a in R3 for b in R3 if a <= b})
        kfn.update({(u(a), Su(b)):   k_u_dsu(a, b)    for a in R3 for b in R3})
        kfn.update({(u(a), "Sp"):    k_u_dsp(a)       for a in R3})
        kfn.update({(u(a), f(b)):    k_uf(a, b)       for a in R3 for b in R3})
        kfn.update({(u(a), "s"):     k_us(a)          for a in R3})
        kfn.update({(Su(a), Su(b)):  k_dsu_dsu(a, b)  for a in R3 for b in R3})
        kfn.update({(Su(a), "Sp"):   k_dsu_dsp(a)     for a in R3})
        kfn.update({(Su(a), f(b)):   k_dsu_f(a, b)    for a in R3 for b in R3})
        kfn.update({(Su(a), "s"):    k_dsu_s(a)       for a in R3})
        kfn[("Sp", "Sp")] = k_dsp_dsp
        kfn.update({("Sp", f(b)):    k_dsp_f(b)       for b in R3})
        kfn[("Sp", "s")] = k_dsp_s
        kfn.update({(f(a), f(b)):    k_ff(a, b)       for a in R3 for b in R3})
        kfn.update({(f(a), "s"):     k_fs(a)          for a in R3})
        kfn[("s", "s")] = k_ss
        return kfn

    # ------------------------------------------------------------------ #
    # Building
    # ------------------------------------------------------------------ #
    def _kmat(self, k):
        """Pointwise kernel -> function of two point sets returning (N, M)."""
        if k is None:
            return lambda R1, R2, t: jnp.zeros((R1.shape[0], R2.shape[0]))
        if self.chunk is None:                                 
            return jax.vmap(jax.vmap(k, (None, 0, None)), (0, None, None))
        row = jax.checkpoint(jax.vmap(k, (None, 0, None)))      
        return lambda R1, R2, t: jax.lax.map(lambda r: row(r, R2, t), R1,
                                             batch_size=self.chunk)

    def block(self, ki: str, Ri, kj: str, Rj, theta) -> jnp.ndarray:
        """Covariance block cov(ki(Ri), kj(Rj)), shape (len(Ri), len(Rj)).
        Also used by posterior.py, e.g. block("u1", R_test, "f1", R_f, theta)."""
        if (ki, kj) in self.kfn:
            return self._kmat(self.kfn[(ki, kj)])(Ri, Rj, theta)
        if (kj, ki) in self.kfn:
            return self._kmat(self.kfn[(kj, ki)])(Rj, Ri, theta).T
        raise KeyError(f"No covariance defined for ({ki!r}, {kj!r}).")

    def _assemble(self, theta):
        n = len(self.blocks)
        rows = [[None] * n for _ in range(n)]
        for i in range(n):
            ki, Ri, _ = self.blocks[i]
            for j in range(i, n):
                kj, Rj, _ = self.blocks[j]
                Kij = self.block(ki, Ri, kj, Rj, theta)
                rows[i][j], rows[j][i] = Kij, Kij.T
        K = jnp.block(rows)
        return 0.5 * (K + K.T)                  

    def build_K(self, theta=None, jitter: bool = True) -> jnp.ndarray:
        """(n_train, n_train) training covariance. Pure and jit-compiled: safe to call
        from the optimizer's loss. No printing here (verbose output is in inspect)."""
        theta = self.default_theta() if theta is None else jnp.asarray(theta)
        K = self._assemble_jit(theta)
        if jitter:
            K = K + self.eps ** 2 * jnp.eye(self.n_train)
        return K

    def build_K_star(self, theta, kind: str, R_test) -> jnp.ndarray:
        """Cross-covariance (len(R_test), n_train) between `kind` at test points and
        all training blocks (for posterior.py), e.g. kind = "u1"."""
        return jnp.concatenate([self.block(kind, R_test, kj, Rj, theta)
                                for kj, Rj, _ in self.blocks], axis=1)

    # ------------------------------------------------------------------ #
    # Inspection
    # ------------------------------------------------------------------ #
    def block_slices(self) -> dict[str, slice]:
        return {k: slice(self.offsets[i], self.offsets[i + 1])
                for i, (k, _, _) in enumerate(self.blocks)}

    def inspect(self, K, eig: bool = True) -> dict:
        """Check K for NaN/Inf, symmetry, positive definiteness and conditioning.
        Returns a report dict; prints it when verbose."""
        K = np.asarray(K)
        sl = self.block_slices()
        names = list(sl)
        rep = {"shape": K.shape, "dtype": str(K.dtype),
               "shape_ok": K.shape == (self.n_train, self.n_train)}

        finite = np.isfinite(K)
        rep["n_nan"] = int(np.isnan(K).sum())
        rep["n_inf"] = int(np.isinf(K).sum())
        rep["bad_blocks"] = [(a, b) for i, a in enumerate(names) for b in names[i:]
                             if not finite[sl[a], sl[b]].all()]
        rep["finite"] = rep["n_nan"] == 0 and rep["n_inf"] == 0

        Kf = np.where(finite, K, 0.0)
        scale = np.abs(Kf).max() or 1.0
        rep["asymmetry"] = float(np.abs(Kf - Kf.T).max() / scale)
        diag = np.diag(Kf)
        rep["min_diag"] = float(diag.min())
        rep["n_zero_rows"] = int((np.abs(Kf).max(axis=1) == 0).sum())
        rep["block_scale"] = {k: float(np.abs(Kf[s, s]).max()) for k, s in sl.items()}

        rep["cholesky_ok"] = False
        rep["eig_min"] = rep["eig_max"] = rep["cond"] = None
        if rep["finite"]:
            try:
                np.linalg.cholesky(K)
                rep["cholesky_ok"] = True
            except np.linalg.LinAlgError:
                pass
            if eig:
                w = np.linalg.eigvalsh(K)
                rep["eig_min"], rep["eig_max"] = float(w[0]), float(w[-1])
                rep["cond"] = float(w[-1] / w[0]) if w[0] > 0 else float("inf")

        rep["ok"] = rep["shape_ok"] and rep["finite"] and rep["cholesky_ok"]
        if self.verbose:
            self._print_report(rep)
        return rep

    def _print_report(self, rep: dict) -> None:
        P = "[KMatrix]"
        mode = (f"LOCAL (each point set thinned to <= {self.local_max_points})"
                if self.local else "full")
        mode += "" if self.chunk is None else f", chunk = {self.chunk}"
        print(f"{P} mode: {mode}")
        print(f"{P} K {rep['shape']} {rep['dtype']}   kernel = {self.kernel_name}, "
              f"theta ({self.n_theta},), eps = {self.eps:g}")
        print(f"{P} NaN: {rep['n_nan']}   Inf: {rep['n_inf']}"
              + (f"   in blocks {rep['bad_blocks']}" if rep["bad_blocks"] else ""))
        print(f"{P} asymmetry (rel): {rep['asymmetry']:.1e}   min diag: {rep['min_diag']:.3e}   "
              f"zero rows: {rep['n_zero_rows']}")
        line = f"{P} Cholesky: {'ok' if rep['cholesky_ok'] else 'FAILED'}"
        if rep["cond"] is not None:
            line += (f"   eig min/max: {rep['eig_min']:.3e} / {rep['eig_max']:.3e}"
                     f"   cond: {rep['cond']:.2e}")
        print(line)
        if rep["cond"] is not None and rep["cond"] > 1e12:
            print(f"{P} WARNING: cond > 1e12, K is close to singular (raise eps or thin the points).")
        print(f"{P} diagonal blocks: n points, max|K_ii|")
        sl = self.block_slices()
        for k, v in rep["block_scale"].items():
            print(f"{P}   {k:<4s} {sl[k].stop - sl[k].start:>5d}   {v:.3e}")
        print(f"{P} {'OK' if rep['ok'] else 'PROBLEM'}")

    # ------------------------------------------------------------------ #
    # Pipeline entry
    # ------------------------------------------------------------------ #
    def run(self, theta=None) -> jnp.ndarray:
        t0 = time.perf_counter()
        K = self.build_K(theta).block_until_ready()
        if self.verbose:
            print(f"[KMatrix] built K in {time.perf_counter() - t0:.1f} s "
                  f"(first call includes jit compile)")
            self.inspect(K)
        return K


def build_parser() -> argparse.ArgumentParser:
    from data_prep import SHAPES
    parser = argparse.ArgumentParser(description="Build and inspect the PIGP K matrix.")
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--shitty_pc", action="store_true",
                        help="Thin each point set to --local-max-points for a quick check on a PC.")
    parser.add_argument("--local-max-points", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=None,
                        help="Evaluate blocks this many rows at a time (only if memory runs out).")
    return parser


def main(argv: list[str] | None = None) -> jnp.ndarray:
    from data_prep import DataPrep
    args = build_parser().parse_args(argv)
    dp = DataPrep(shape=args.shape)               
    dp.run()
    km = KMatrix(dp.points, eta=dp.η, L=dp.L, FBODY=dp.FBODY,
                 local=args.local, local_max_points=args.local_max_points,
                 chunk=args.chunk, verbose=args.verbose)
    return km.run()


if __name__ == "__main__":
    main()