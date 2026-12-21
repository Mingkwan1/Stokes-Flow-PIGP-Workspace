"""Reference Stokes solution in a 3D pipe with radius R(x) = W/2 + a sin(2 pi x / L).

a = 0  (straight pipe): exact Hagen-Poiseuille, u_x = F (R^2 - r^2) / (4 eta).
a != 0 (sinusoidal pipe): the flow is axisymmetric, so it is solved in the (x, r) half-plane
with scikit-fem: Taylor-Hood P2/P1, weak form weighted by r, no-slip at r = R(x),
u_r = 0 on the axis, x-periodic, driven by a uniform body force F along x.
Velocities are returned in Cartesian components at 3D points (x, y, z).
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def _fingerprint(cfg, sample_points):
    d = dict(cfg)
    d["points_hash"] = hashlib.sha256(np.ascontiguousarray(sample_points, dtype=np.float64).tobytes()).hexdigest()[:16]
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _periodic_prolongation(basis, L, tol=1e-9):
    """P (n_full x n_reduced) identifying dofs at x = L with their partners at x = 0."""
    from scipy.sparse import coo_matrix
    dl = basis.doflocs
    n = dl.shape[1]
    left = np.flatnonzero(np.abs(dl[0]) < tol)
    right = np.flatnonzero(np.abs(dl[0] - L) < tol)
    key = lambda idx: idx[np.lexsort((idx, np.round(dl[1, idx], 12)))]
    left, right = key(left), key(right)
    if left.size != right.size or not np.allclose(dl[1, left], dl[1, right], atol=1e-9):
        raise RuntimeError("periodic pairing failed: x = 0 and x = L dofs do not line up")
    keep = np.ones(n, dtype=bool)
    keep[right] = False
    new = np.full(n, -1, dtype=np.int64)
    new[keep] = np.arange(keep.sum())
    new[right] = new[left]
    return coo_matrix((np.ones(n), (np.arange(n), new)), shape=(n, int(keep.sum()))).tocsr()


def poiseuille(sample_points, *, avg_width, eta, body_force_x, **_):
    P = np.asarray(sample_points, dtype=np.float64)
    r2 = P[:, 1]**2 + P[:, 2]**2
    u1 = body_force_x * ((avg_width / 2)**2 - r2) / (4 * eta)
    zero = np.zeros(len(P))
    return u1, zero, zero.copy(), zero.copy()


def solve(sample_points, *, L, a, avg_width, eta, body_force_x, nx=240, nr=48, verbose=True):
    """Returns (u1, u2, u3, p) at `sample_points`, shape (N, 3). p is mean-subtracted."""
    if a == 0:
        return poiseuille(sample_points, avg_width=avg_width, eta=eta, body_force_x=body_force_x)
    from skfem import (MeshTri, Basis, ElementVector, ElementTriP2, ElementTriP1,
                       BilinearForm, LinearForm, condense, solve as skfem_solve)
    from skfem.helpers import grad, div
    import scipy.sparse as sp

    R = lambda x: avg_width / 2 + a * np.sin(2 * np.pi * x / L)

    # tensor mesh on [0, L] x [0, 1], second coordinate scaled to r in [0, R(x)]
    m0 = MeshTri.init_tensor(np.linspace(0.0, L, nx + 1), np.linspace(0.0, 1.0, nr + 1))
    p = m0.p.copy()
    p[1] = p[1] * R(p[0])
    m = MeshTri(p, m0.t)
    ub = Basis(m, ElementVector(ElementTriP2()), intorder=4)
    pb = ub.with_element(ElementTriP1())

    # u = (u_x, u_r); the r-weighted forms are the axisymmetric Stokes equations
    @BilinearForm
    def viscous(u, v, w):
        r = w.x[1]
        return eta * (np.einsum('ij...,ij...', grad(u), grad(v)) * r + u[1] * v[1] / r)

    @BilinearForm
    def divergence(u, q, w):
        return -q * (div(u) * w.x[1] + u[1])

    @LinearForm
    def body(v, w):
        return body_force_x * v[0] * w.x[1]

    A, B, f = viscous.assemble(ub), divergence.assemble(ub, pb), body.assemble(ub)
    nu = ub.N
    K = sp.bmat([[A, B.T], [B, None]], format="csr")
    Fv = np.concatenate([f, np.zeros(pb.N)])

    P = sp.block_diag([_periodic_prolongation(ub, L), _periodic_prolongation(pb, L)], format="csr")
    Kr, Fr = (P.T @ K @ P).tocsr(), P.T @ Fv

    # facets picked on the unmapped mesh (same numbering): s = 1 is the wall, s = 0 the axis
    wall = ub.get_dofs(facets=m0.facets_satisfying(lambda x: np.isclose(x[1], 1.0))).all()
    axis = ub.get_dofs(facets=m0.facets_satisfying(lambda x: np.isclose(x[1], 0.0))).all(["u^2"])
    full_to_red = np.asarray(P.argmax(axis=1)).ravel()
    D = np.unique(np.concatenate([full_to_red[wall], full_to_red[axis], [full_to_red[nu]]]))

    x = P @ skfem_solve(*condense(Kr, Fr, D=D))
    u, pr = x[:nu], x[nu:]

    S = np.asarray(sample_points, dtype=np.float64)
    xs = np.mod(S[:, 0], L)
    xv = np.linspace(0.0, L, nx + 1)
    rs = np.minimum(np.hypot(S[:, 1], S[:, 2]), np.interp(xs, xv, R(xv)) * (1 - 1e-12))   # mesh wall is piecewise linear
    pts = np.stack([xs, rs])

    def sample(basis, vals, chunk=250):
        itp = basis.interpolator(vals)
        return np.concatenate([itp(pts[:, k:k+chunk]) for k in range(0, pts.shape[1], chunk)], axis=-1)

    ux, ur = sample(ub, u)
    pv = sample(pb, pr)
    pv = pv - np.nanmean(pv)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos, sin = np.where(rs > 0, S[:, 1] / rs, 0.0), np.where(rs > 0, S[:, 2] / rs, 0.0)
    if verbose:
        print(f"[fem] mesh {m.p.shape[1]} vertices, {m.t.shape[1]} triangles; "
              f"{wall.size} wall dofs, {axis.size} axis dofs")
        print(f"[fem] peak u_x = {np.nanmax(ux):.4f}   max|u_r| = {np.nanmax(np.abs(ur)):.4f}")
    return ux, ur * cos, ur * sin, pv


def get(sample_points, cache_path, *, refit=False, **kwargs):
    """Cached wrapper around solve(). The straight pipe is exact, so it is never cached."""
    if kwargs.get("a", 0) == 0:
        print("[ref] straight pipe: exact Hagen-Poiseuille")
        return poiseuille(sample_points, **kwargs)
    cache_path = Path(cache_path)
    fp = _fingerprint(kwargs, sample_points)
    if not refit and cache_path.exists():
        d = np.load(cache_path, allow_pickle=False)
        if str(d["fingerprint"]) == fp:
            print(f"[fem] loaded cached solution from {cache_path}")
            return d["u1"], d["u2"], d["u3"], d["p"]
        print("[fem] fingerprint mismatch -> re-solving")
    print("[fem] solving axisymmetric Stokes with scikit-fem ...")
    u1, u2, u3, p = solve(sample_points, **kwargs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, u1=u1, u2=u2, u3=u3, p=p, fingerprint=np.asarray(fp))
    print(f"[fem] wrote {cache_path}")
    return u1, u2, u3, p