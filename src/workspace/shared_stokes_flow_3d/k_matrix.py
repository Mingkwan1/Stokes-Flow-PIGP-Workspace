"""
k_matrix.py — physics-informed covariance matrix K for 2D or 3D Stokes flow (PIGP).

The dimension d (2 or 3) is read from the points.

Training blocks (order of K and y), a = 1..d:
    u_a  = 0                           on R_wall    no-slip
    Su_a = u_a(r) - u_a(r + L e_x) = 0 on R_dSu     periodic velocity
    Sp   = p(r)   - p(r + L e_x)   = 0 on R_sp      periodic pressure
    f_a  = ∂_a p - η ∇² u_a        = F_a on R_f     momentum (Stokes)
    s    = ∇·u                     = 0 on R_s       continuity

Base kernels, each a product of 1D squared exponentials with (gamma, log l_x, log l_y[, log l_z]):
    coupled = False (default, Fujita Sec. 3.1.2): u_a-u_a and p-p only, cross-correlations zero
        3D: ux-ux, uy-uy, uz-uz, p-p                       -> theta (16,)
        2D: ux-ux, uy-uy, p-p                              -> theta (9,)
    coupled = True  (Molina et al. 2023): also u_a-u_b (a != b) and u_a-p
        2D: u1-u1, u1-u2, u2-u2, u1-p, u2-p, p-p          -> theta (18,)

Run modes:
    default        all points, every block evaluated in one go
    local=True     each point set randomly thinned to <= local_max_points (quick check on a PC)
    chunk=64       evaluate blocks 64 rows at a time (only if memory runs out)

Standalone:
    python k_matrix.py --shape cylinder --verbose --shitty_pc
    python k_matrix.py --shape sinusoidal --dim 2 --verbose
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
# Operator combinators on kernels k(r, rp, t); None = zero kernel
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


def swap(k):
    """k(r', r): the transposed cross-kernel, e.g. k_pu from k_up."""
    return None if k is None else (lambda r, rp, t: k(rp, r, t))


def S(k, e):
    """Periodic difference on slot 0: k(r, rp) - k(r + e, rp)"""
    return None if k is None else (lambda r, rp, t: k(r, rp, t) - k(r + e, rp, t))


def Sp(k, e):
    """Periodic difference on slot 1: k(r, rp) - k(r, rp + e)"""
    return None if k is None else (lambda r, rp, t: k(r, rp, t) - k(r, rp + e, t))


def prod_se_params(t):
    """theta block (gamma, log lx, log ly[, log lz]) -> rbf2d / rbf3d params, sigma = e^gamma."""
    keys = ("ellx", "elly", "ellz")[:t.shape[0] - 1]
    return {"sigma": jnp.exp(t[0]), **{k: jnp.exp(t[i + 1]) for i, k in enumerate(keys)}}


# ---------------------------------------------------------------------- #
# K matrix
# ---------------------------------------------------------------------- #
class KMatrix:
    POINT_KEYS = ("R_wall", "R_dSu", "R_sp", "R_f", "R_s")
    _KERNEL_DIM = {"rbf2d": 2, "rbf3d": 3}
    # initial (gamma, log l) per kernel type, all axes share log l
    THETA_INIT = {3: {"uu": (0.0, -0.5), "up": (0.0, -0.5), "pp": (0.0, -0.5)},
                  2: {"uu": (1.2, -1.2), "up": (0.0, -1.2), "pp": (1.2, -1.2)}}

    def __init__(self, points: dict, eta: float, L: float, FBODY,
                 kernel: str | None = None, coupled: bool = False,
                 theta_to_params=prod_se_params, eps: float = 1e-3,
                 local: bool = False, local_max_points: int = 100,
                 chunk: int | None = None, verbose: bool = False):
        missing = [k for k in self.POINT_KEYS if k not in points]
        if missing:
            raise KeyError(f"points is missing {missing}; DataPrep must return {self.POINT_KEYS}.")

        dims = {k: points[k].shape[1] for k in self.POINT_KEYS}
        d = dims["R_wall"]
        if d not in (2, 3) or len(set(dims.values())) != 1:
            raise ValueError(f"All point sets must be (N, 2) or all (N, 3); got {dims}.")
        self.dim = d
        self.FBODY = jnp.asarray(FBODY)
        if self.FBODY.shape != (d,):
            raise ValueError(f"FBODY has shape {self.FBODY.shape}, expected ({d},) for {d}D points.")

        kernel = kernel or f"rbf{d}d"
        if self._KERNEL_DIM.get(kernel, d) != d:
            raise ValueError(f"Kernel {kernel!r} is for {self._KERNEL_DIM[kernel]}D, but the points are {d}D.")
        if MAX_DERIV_PER_ARG.get(kernel, 0) < 2:
            raise ValueError(f"Kernel {kernel!r} is not smooth enough for ∇² on both arguments.")

        self.kernel_name = kernel
        self.kernel = get_kernel(kernel)
        self.theta_to_params = theta_to_params
        self.eta = float(eta)
        self.L = float(L)
        self.eps = eps                             # K -> K + eps² I
        self.chunk = chunk
        self.local = local
        self.local_max_points = local_max_points
        self.verbose = verbose

        self.coupled = bool(coupled)
        self.kernel_list = self._kernel_list()     # [(type, name, a, b), ...]
        self.kernel_names = tuple(name for _, name, _, _ in self.kernel_list)
        self.n_per_kernel = 1 + d
        self.n_theta = self.n_per_kernel * len(self.kernel_list)

        if local:
            points = self._subsample(points, local_max_points)
        self.blocks = self._make_blocks(points)    # [(kind, R, y_values), ...]
        self.y = jnp.concatenate([v for _, _, v in self.blocks])
        self.n_train = self.y.shape[0]
        self.offsets = np.concatenate([[0], np.cumsum([R.shape[0] for _, R, _ in self.blocks])])

        self.kfn = self._make_kfn()
        self._assemble_jit = jax.jit(self._assemble)

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _kernel_list(self):
        d, Rd = self.dim, range(self.dim)
        if self.coupled:
            uu = [("uu", f"u{a+1}-u{b+1}", a, b) for a in Rd for b in Rd if a <= b]
            up = [("up", f"u{a+1}-p", a, None) for a in Rd]
        else:
            uu = [("uu", f"u{c}-u{c}", a, a) for a, c in enumerate("xyz"[:d])]
            up = []
        return uu + up + [("pp", "p-p", None, None)]

    def _subsample(self, points: dict, m: int, seed: int = 0) -> dict:
        """Random m rows of each point set; equal-size sets get the same rows (aliases stay equal)."""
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
        d = self.dim
        n = {k: P[k].shape[0] for k in self.POINT_KEYS}
        return ([(f"u{a+1}",  P["R_wall"], jnp.zeros(n["R_wall"]))           for a in range(d)] +
                [(f"Su{a+1}", P["R_dSu"],  jnp.zeros(n["R_dSu"]))            for a in range(d)] +
                [("Sp",       P["R_sp"],   jnp.zeros(n["R_sp"]))] +
                [(f"f{a+1}",  P["R_f"],    jnp.full(n["R_f"], self.FBODY[a])) for a in range(d)] +
                [("s",        P["R_s"],    jnp.zeros(n["R_s"]))])

    def default_theta(self) -> jnp.ndarray:
        """Initial theta from THETA_INIT: (gamma, log l, ..., log l) per kernel."""
        init = self.THETA_INIT[self.dim]
        typ0 = lambda typ, a, b: "up" if (typ == "uu" and a != b) else typ
        return jnp.concatenate([jnp.array([init[typ0(typ, a, b)][0]] + [init[typ0(typ, a, b)][1]] * self.dim)
                                for typ, _, a, b in self.kernel_list])

    def theta_table(self, theta) -> str:
        """Per kernel: amplitude A = e^gamma and the length scales."""
        th = np.asarray(theta).reshape(len(self.kernel_list), self.n_per_kernel)
        axes = "xyz"[:self.dim]
        lines = [f"{'kernel':>8} {'A=e^g':>10}" + "".join(f"{'l' + c:>10}" for c in axes)]
        for name, row in zip(self.kernel_names, th):
            lines.append(f"{name:>8} {np.exp(row[0]):10.4f}" + "".join(f"{np.exp(v):10.4f}" for v in row[1:]))
        return "\n".join(lines)

    def _base(self, i):
        """Base kernel i, reading its (1 + d) parameters from the flat theta."""
        n = self.n_per_kernel
        return lambda r, rp, t: self.kernel(r, rp, self.theta_to_params(t[n * i:n * (i + 1)]))

    def _make_kfn(self) -> dict:
        η, d = self.eta, self.dim
        Rd = range(d)
        eL = jnp.zeros(d).at[0].set(self.L)

        k_uu = [[None] * d for _ in Rd]
        k_up = [None] * d
        k_pp = None
        for i, (typ, _, a, b) in enumerate(self.kernel_list):
            if typ == "uu":
                k_uu[a][b] = self._base(i)
                if a != b:
                    k_uu[b][a] = swap(k_uu[a][b])
            elif typ == "up":
                k_up[a] = self._base(i)
            else:
                k_pp = self._base(i)
        k_pu = [swap(k) for k in k_up]

        k_u_dsu = lambda a, b: Sp(k_uu[a][b], eL)
        k_u_dsp = lambda a:    Sp(k_up[a], eL)
        k_uf    = lambda a, b: add(Dp(k_up[a], b), mul(-η, Lapp(k_uu[a][b])))
        k_us    = lambda a:    add(*[Dp(k_uu[a][b], b) for b in Rd])

        k_pf    = lambda a: add(Dp(k_pp, a), mul(-η, Lapp(k_pu[a])))
        k_ps    =           add(*[Dp(k_pu[b], b) for b in Rd])

        k_dsu_dsu = lambda a, b: Sp(S(k_uu[a][b], eL), eL)
        k_dsu_dsp = lambda a:    Sp(S(k_up[a], eL), eL)
        k_dsu_f   = lambda a, b: S(k_uf(a, b), eL)
        k_dsu_s   = lambda a:    S(k_us(a), eL)

        k_dsp_dsp = Sp(S(k_pp, eL), eL)
        k_dsp_f   = lambda b: S(k_pf(b), eL)
        k_dsp_s   = S(k_ps, eL)

        k_ff = lambda a, b: add(D(k_pf(b), a), mul(-η, Lap(k_uf(a, b))))
        k_fs = lambda a:    add(D(k_ps, a),    mul(-η, Lap(k_us(a))))
        k_ss = add(*[D(k_us(a), a) for a in Rd])

        u, Su, f = (lambda a: f"u{a+1}"), (lambda a: f"Su{a+1}"), (lambda a: f"f{a+1}")
        kfn = {}
        kfn.update({(u(a), u(b)):    k_uu[a][b]       for a in Rd for b in Rd if a <= b})
        kfn.update({(u(a), Su(b)):   k_u_dsu(a, b)    for a in Rd for b in Rd})
        kfn.update({(u(a), "Sp"):    k_u_dsp(a)       for a in Rd})
        kfn.update({(u(a), f(b)):    k_uf(a, b)       for a in Rd for b in Rd})
        kfn.update({(u(a), "s"):     k_us(a)          for a in Rd})
        kfn.update({(Su(a), Su(b)):  k_dsu_dsu(a, b)  for a in Rd for b in Rd})
        kfn.update({(Su(a), "Sp"):   k_dsu_dsp(a)     for a in Rd})
        kfn.update({(Su(a), f(b)):   k_dsu_f(a, b)    for a in Rd for b in Rd})
        kfn.update({(Su(a), "s"):    k_dsu_s(a)       for a in Rd})
        kfn[("Sp", "Sp")] = k_dsp_dsp
        kfn.update({("Sp", f(b)):    k_dsp_f(b)       for b in Rd})
        kfn[("Sp", "s")] = k_dsp_s
        kfn.update({(f(a), f(b)):    k_ff(a, b)       for a in Rd for b in Rd})
        kfn.update({(f(a), "s"):     k_fs(a)          for a in Rd})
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
        return lambda R1, R2, t: jax.lax.map(lambda r: row(r, R2, t), R1, batch_size=self.chunk)

    def block(self, ki: str, Ri, kj: str, Rj, theta) -> jnp.ndarray:
        """cov(ki(Ri), kj(Rj)), shape (len(Ri), len(Rj))."""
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
        """(n_train, n_train) training covariance (+ eps² I). Pure and jit-compiled."""
        theta = self.default_theta() if theta is None else jnp.asarray(theta)
        K = self._assemble_jit(theta)
        if jitter:
            K = K + self.eps ** 2 * jnp.eye(self.n_train)
        return K

    def build_K_star(self, theta, kind: str, R_test) -> jnp.ndarray:
        """Cross-covariance (len(R_test), n_train) between `kind` at test points and all training blocks."""
        return jnp.concatenate([self.block(kind, R_test, kj, Rj, theta)
                                for kj, Rj, _ in self.blocks], axis=1)

    def prior_var(self, theta, kind: str, R_test) -> jnp.ndarray:
        """Prior variance k(r, r) of `kind` at each test point (diagonal of K**)."""
        k = self.kfn[(kind, kind)]
        return jax.vmap(lambda r: k(r, r, theta))(R_test)

    # ------------------------------------------------------------------ #
    # Inspection
    # ------------------------------------------------------------------ #
    def block_slices(self) -> dict[str, slice]:
        return {k: slice(self.offsets[i], self.offsets[i + 1])
                for i, (k, _, _) in enumerate(self.blocks)}

    def inspect(self, K, eig: bool = True) -> dict:
        """NaN/Inf (and in which block), symmetry, positive definiteness, conditioning."""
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
        rep["min_diag"] = float(np.diag(Kf).min())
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
        mode = f"LOCAL (each point set thinned to <= {self.local_max_points})" if self.local else "full"
        mode += "" if self.chunk is None else f", chunk = {self.chunk}"
        print(f"{P} mode: {mode}   dim: {self.dim}D   coupled: {self.coupled}")
        print(f"{P} K {rep['shape']} {rep['dtype']}   kernel = {self.kernel_name}, "
              f"theta ({self.n_theta},) = {self.kernel_names}, eps = {self.eps:g}")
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

    def run(self, theta=None) -> jnp.ndarray:
        t0 = time.perf_counter()
        K = self.build_K(theta).block_until_ready()
        if self.verbose:
            print(f"[KMatrix] built K in {time.perf_counter() - t0:.1f} s (first call includes jit compile)")
            self.inspect(K)
        return K


def build_parser() -> argparse.ArgumentParser:
    from data_prep import DIMS, SHAPES
    parser = argparse.ArgumentParser(description="Build and inspect the PIGP K matrix.")
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--dim", type=int, choices=DIMS, default=3)
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--shitty_pc", action="store_true", help="Thin the training points (quick check on a PC).")
    parser.add_argument("--shitty_pc_max_points", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> jnp.ndarray:
    from data_prep import DataPrep
    args = build_parser().parse_args(argv)
    dp = DataPrep(shape=args.shape, dim=args.dim)
    dp.run()
    km = KMatrix(dp.points, eta=dp.η, L=dp.L, FBODY=dp.FBODY,
                 local=args.shitty_pc, local_max_points=args.shitty_pc_max_points,
                 chunk=args.chunk, verbose=args.verbose)
    return km.run()


if __name__ == "__main__":
    main()