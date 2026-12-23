from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax import jit, vmap, grad
import jax.random as jrd
import numpy as np

jax.config.update("jax_enable_x64", True)

DIMS = 3
SHAPES = ("pipe", "sinusoidal")

# Layout of the interior (f, s) points. Change it here or with --interior on the command line.
#   "grid"    your rings: every x-station has the same 4 radii and 8 angles
#   "halton"  same number of points, scattered (scrambled Halton): each point has its own x, radius and angle
#   "rings"   Fujita's layout: 26 cross-sections from x = 0 to x = L (both ends included), mirror-symmetric
#             rings whose radii shift from section to section. The inlet points are mirror-symmetric too
# With "grid", a velocity that wiggles between the repeated radii satisfies every constraint, and minimizing
# the NLL drives theta into that wiggly (wrong) flow. "halton" leaves no such gap.
INTERIORS = ("grid", "halton", "rings")
INTERIOR = "rings"

# 1.) Creating points

## Parameters

L = 2.5
W = 1.0
a = 0.2
F = 12
eta = 1
def width(x, a=a):
    """Width of the pipe at position x."""
    return W + 2 * a * jnp.sin(2 * jnp.pi * x / L)
def radius(x, a=a):
    return width(x, a)/2
## 1.1) Wall points
n_wall = 28 # 392
n_theta = 14

x_u_b, boundary_theta = jnp.meshgrid(jnp.linspace(0.0, L, n_wall),
                                     jnp.linspace(0.0, 2*jnp.pi, n_theta, endpoint=False),
                                     indexing="ij")
R_wall = jnp.stack([x_u_b,
                    radius(x_u_b) * jnp.cos(boundary_theta),
                    radius(x_u_b) * jnp.sin(boundary_theta)], axis=-1).reshape(-1, 3)
def make_wall_points(id, R_wall=R_wall):
    return {
        "id":id, "val": jnp.zeros(R_wall.shape[0]),
        "xcoord": R_wall[:,0],
        "ycoord": R_wall[:,1],
        "zcoord": R_wall[:,2],
    }

u1_wall, u2_wall, u3_wall = make_wall_points("u1"),make_wall_points("u2"),make_wall_points("u3")
u_wall = jnp.concatenate([u1_wall["val"], u2_wall["val"], u3_wall["val"]])

## 1.2) Interior points (f,s)
n_interior = 25
n_ring = 5
n_points_ring = 6

def grid_interior(nx, nr, nt, margin=0.99, a=a):
    """Structured points inside the pipe: nx stations along x, nr rings, nt angles per ring."""
    x_c = (jnp.arange(nx) + 0.5) / nx * L                    # cell centres, no duplicate at L
    # rings at equal-AREA radii: r_k = sqrt((k+0.5)/nr), so each ring holds the same area
    s   = jnp.sqrt((jnp.arange(nr) + 0.5) / nr) * margin     # fraction of local radius, in (0, margin)
    th  = jnp.arange(nt) * 2*jnp.pi / nt                     # no endpoint: 0 and 2π are the same
    X, S, T = jnp.meshgrid(x_c, s, th, indexing="ij")
    r = S * radius(X, a)
    return jnp.stack([X, r*jnp.cos(T), r*jnp.sin(T)], axis=-1).reshape(-1, 3)

R_f = grid_interior(n_interior, n_ring, n_points_ring, 0.98)        # (N, 3)

def halton_interior(n, margin=0.99, a=a, seed=0):
    """n scattered points inside the pipe: x uniform in [0, L), uniform over the cross-section area."""
    from scipy.stats import qmc
    h = jnp.asarray(qmc.Halton(d=3, scramble=True, seed=seed).random(n))
    x = h[:, 0] * L
    r = jnp.sqrt(h[:, 1]) * margin * radius(x, a)
    t = 2*jnp.pi * h[:, 2]
    return jnp.stack([x, r*jnp.cos(t), r*jnp.sin(t)], axis=1)

def ring_interior(n, margin=0.98, a=a, nx=26):
    """About n points: nx sections including x = 0 and x = L. One spacing h everywhere, so wide sections get more
    rings and more points per ring. 4m evenly spaced angles per ring keep y -> -y and z -> -z symmetric."""
    golden, best = (np.sqrt(5) - 1) / 2, None
    for h in np.linspace(0.12, 0.30, 400):           # pick the spacing whose count is closest to n
        pts = []
        for i, x in enumerate(np.linspace(0.0, L, nx)):
            R = margin * (W/2 + a*np.sin(2*np.pi*x/L))
            nr = max(2, int(round(R / h)))
            shift = (i * golden) % 1.0 * 0.96 + 0.02     # different radii in every section
            for k in range(nr):
                r = (k + shift) / nr * R
                m = max(1, int(round(np.pi * r / (2*h))))
                t = (np.pi / (4*m) if (i + k) % 2 else 0.0) + np.arange(4*m) * 2*np.pi / (4*m)
                pts.append(np.stack([np.full(4*m, x), r*np.cos(t), r*np.sin(t)], axis=1))
        pts = np.concatenate(pts)
        if best is None or abs(len(pts) - n) < abs(len(best) - n):
            best = pts
    return jnp.asarray(best)

def mirror_inlet(n_quarter=55, margin=0.98):
    """Inlet disk at x = 0: scattered points in one quarter, mirrored in y and z (4 * n_quarter points)."""
    from scipy.stats import qmc
    h = qmc.Halton(d=3, scramble=True, seed=90).random(n_quarter)
    r, t = margin * W/2 * np.sqrt(h[:, 1]), np.pi/2 * h[:, 2]
    y, z = r*np.cos(t), r*np.sin(t)
    return {"val": jnp.zeros(4*n_quarter), "xcoord": jnp.zeros(4*n_quarter),
            "ycoord": jnp.asarray(np.concatenate([y, y, -y, -y])), "zcoord": jnp.asarray(np.concatenate([z, -z, z, -z]))}

def make_interior(R):
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    return ({"id": "u1", "val": jnp.full_like(x, F), "xcoord": x, "ycoord": y, "zcoord": z},
            {"id": "u2", "val": jnp.zeros_like(x), "xcoord": x, "ycoord": y, "zcoord": z},
            {"id": "u3", "val": jnp.zeros_like(x), "xcoord": x, "ycoord": y, "zcoord": z},
            {"id": "s",  "val": jnp.zeros_like(x), "xcoord": x, "ycoord": y, "zcoord": z})
x_f, y_f, z_f = R_f[:, 0], R_f[:, 1], R_f[:, 2]

coor_interior = jnp.stack([x_f, y_f, z_f], axis=1)

u1_f_interior = jnp.full_like(x_f, F)       # body force along x
u2_f_interior = jnp.zeros_like(x_f)
u3_f_interior = jnp.zeros_like(x_f)

f_interior = jnp.concatenate([u1_f_interior, u2_f_interior, u3_f_interior])   # 3N values
s_interior = jnp.zeros_like(x_f)

f1_interior = {"id": "u1", "val": u1_f_interior,
               "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

f2_interior = {"id": "u2", "val": u2_f_interior,
               "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

f3_interior = {"id": "u3", "val": u3_f_interior,
               "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

s_interior = {"id": "s", "val": s_interior,
              "xcoord": x_f, "ycoord": y_f, "zcoord": z_f}

## 1.3) Inlet points (Ru, Rp)

N_DISK = 219
R0 = radius(0.0)
DISK_MARGIN = 0.98

k_disk = jnp.arange(N_DISK)
radial = DISK_MARGIN * R0 * jnp.sqrt((k_disk + 0.5) / N_DISK)
theta_around_disk = k_disk * jnp.pi * (3 - jnp.sqrt(5.0))      # golden angle
R_disk = jnp.stack([jnp.zeros_like(radial),
                    radial * jnp.cos(theta_around_disk),
                    radial * jnp.sin(theta_around_disk)], axis=-1)
R_dSu = R_disk
R_sp  = R_disk

# inlet points (x = 0) from the disk grid above
x_coor_inlet = R_disk[:, 0]
y_coor_inlet = R_disk[:, 1]
z_coor_inlet = R_disk[:, 2]
n_inlet = R_disk.shape[0]

coor_inlet = jnp.stack([x_coor_inlet, y_coor_inlet, z_coor_inlet], axis=1)

def make_inlet(id_):
    return {"id": id_, "val": jnp.zeros(n_inlet),
            "xcoord": x_coor_inlet, "ycoord": y_coor_inlet, "zcoord": z_coor_inlet}

u1_inlet, u2_inlet, u3_inlet = make_inlet("u1"), make_inlet("u2"), make_inlet("u3")
p_inlet = make_inlet("p")

Ru_inlet = jnp.concatenate([u1_inlet["val"], u2_inlet["val"], u3_inlet["val"]])   # 3 * n_inlet
Rp_inlet = p_inlet["val"]                                                          # n_inlet

eL = jnp.array([L, 0.0, 0.0])

y = jnp.concatenate([
    u1_wall["val"], u2_wall["val"], u3_wall["val"],
    u1_inlet["val"], u2_inlet["val"], u3_inlet["val"],
    p_inlet["val"],
    f1_interior["val"], f2_interior["val"], f3_interior["val"],
    s_interior["val"],
])

# Straight pipe (a = 0): same layout as above.
R_wall_pipe = jnp.stack([x_u_b,
                         radius(x_u_b, 0.0) * jnp.cos(boundary_theta),
                         radius(x_u_b, 0.0) * jnp.sin(boundary_theta)], axis=-1).reshape(-1, 3)
u1_wall_pipe, u2_wall_pipe, u3_wall_pipe = (make_wall_points(i, R_wall_pipe) for i in ("u1", "u2", "u3"))

R_f_pipe = grid_interior(n_interior, n_ring, n_points_ring, 0.98, a=0.0)
x_fp, y_fp, z_fp = R_f_pipe[:, 0], R_f_pipe[:, 1], R_f_pipe[:, 2]
f1_interior_pipe = {"id": "u1", "val": u1_f_interior, "xcoord": x_fp, "ycoord": y_fp, "zcoord": z_fp}
f2_interior_pipe = {"id": "u2", "val": u2_f_interior, "xcoord": x_fp, "ycoord": y_fp, "zcoord": z_fp}
f3_interior_pipe = {"id": "u3", "val": u3_f_interior, "xcoord": x_fp, "ycoord": y_fp, "zcoord": z_fp}
s_interior_pipe  = {"id": "s",  "val": s_interior["val"], "xcoord": x_fp, "ycoord": y_fp, "zcoord": z_fp}
u1_inlet_pipe, u2_inlet_pipe, u3_inlet_pipe, p_inlet_pipe = u1_inlet, u2_inlet, u3_inlet, p_inlet

# scattered interior points, same count as the rings
f1_interior_halton, f2_interior_halton, f3_interior_halton, s_interior_halton = make_interior(halton_interior(R_f.shape[0], 0.98))
f1_interior_halton_pipe, f2_interior_halton_pipe, f3_interior_halton_pipe, s_interior_halton_pipe = make_interior(
    halton_interior(R_f.shape[0], 0.98, a=0.0))

# wall points on the z = 0 plane, drawn on the maps
coord_wall      = np.asarray(R_wall)[np.abs(np.asarray(R_wall[:, 2])) < 1e-9, :2]
coord_wall_pipe = np.asarray(R_wall_pipe)[np.abs(np.asarray(R_wall_pipe[:, 2])) < 1e-9, :2]
# wall points on the y = 0 plane, as (x, z)
coord_wall_xz      = np.asarray(R_wall)[np.abs(np.asarray(R_wall[:, 1])) < 1e-9][:, [0, 2]]
coord_wall_xz_pipe = np.asarray(R_wall_pipe)[np.abs(np.asarray(R_wall_pipe[:, 1])) < 1e-9][:, [0, 2]]

# test grid on the z = 0 plane, same as the 2D channel
def points_grid(N, n_cols=25, a=a):
    n_rows = int(jnp.ceil(N / n_cols))
    x_c = (jnp.arange(n_cols) + 0.5) / n_cols * L
    eta = ((jnp.arange(n_rows) + 0.5) / n_rows - 0.5) * (1 - 2*0.01)   # fraction of local width
    X, E = jnp.meshgrid(x_c, eta, indexing="ij")
    Y = E * width(X, a)
    idx = jnp.round(jnp.linspace(0, n_cols * n_rows - 1, N)).astype(int)   # drop the extra points evenly, not all from the last column
    return jnp.asarray(X.ravel()[idx]), Y.ravel()[idx]

def points_grid_pipe(N, n_cols=25):
    return points_grid(N, n_cols, a=0.0)


class DataPrep:
    def __init__(self, shape="sinusoidal", dim=DIMS, verbose=False, n_sparse=0, fem_cache=None, interior=INTERIOR):
        g, sfx = globals(), ("_pipe" if shape == "pipe" else "")
        isfx = ("_halton" if interior == "halton" else "") + sfx
        self.shape, self.dim, self.verbose, self.y, self.interior = shape, dim, verbose, y, interior
        self.train = SimpleNamespace(a=0.0 if sfx else a, **{k: g[k + sfx] for k in (
            "u1_wall", "u2_wall", "u3_wall", "u1_inlet", "u2_inlet", "u3_inlet", "p_inlet",
            "coord_wall", "coord_wall_xz", "points_grid")},
            **{k: g[k + isfx] for k in ("f1_interior", "f2_interior", "f3_interior", "s_interior")})
        t = self.train
        if interior == "rings":
            t.f1_interior, t.f2_interior, t.f3_interior, t.s_interior = make_interior(ring_interior(R_f.shape[0], a=t.a))
            for k in ("u1", "u2", "u3", "p"):
                setattr(t, f"{k}_inlet", {"id": k, **mirror_inlet()})
            self.y = jnp.concatenate([d["val"] for d in (t.u1_wall, t.u2_wall, t.u3_wall, t.u1_inlet, t.u2_inlet, t.u3_inlet,
                                                         t.p_inlet, t.f1_interior, t.f2_interior, t.f3_interior, t.s_interior)])
        nw, ni, nf = t.u1_wall["xcoord"].size, t.p_inlet["xcoord"].size, t.f1_interior["xcoord"].size
        self.groups = [("u1", nw), ("u2", nw), ("u3", nw),
                       ("Ru1", ni), ("Ru2", ni), ("Ru3", ni), ("Rp", ni),
                       ("f1", nf), ("f2", nf), ("f3", nf), ("s", nf)]
        self.sparse_pts = None
        if n_sparse:
            self.use_sparse(n_sparse, fem_cache)

    def use_sparse(self, n, fem_cache, seed=0):
        """Paper Sec. 3.3: the no-slip wall data is replaced by noiseless reference velocities at n random
        points inside the pipe. Ru, Rp, f and s are unchanged."""
        import fem_stokes_axi
        kx, kr, kt = jrd.split(jrd.PRNGKey(seed), 3)
        xs = jrd.uniform(kx, (n,), minval=0.0, maxval=L)
        rs = jnp.sqrt(jrd.uniform(kr, (n,))) * 0.98 * radius(xs, self.train.a)
        ts = jrd.uniform(kt, (n,), minval=0.0, maxval=2*jnp.pi)
        ys, zs = rs * jnp.cos(ts), rs * jnp.sin(ts)
        u1, u2, u3, _ = fem_stokes_axi.get(np.asarray(jnp.stack([xs, ys, zs], axis=1)), fem_cache, refit=False,
                                           L=float(L), a=float(self.train.a), avg_width=float(W),
                                           eta=float(eta), body_force_x=float(F))
        for k, u in (("u1", u1), ("u2", u2), ("u3", u3)):
            setattr(self.train, f"{k}_wall", {"id": k, "val": jnp.asarray(u), "xcoord": xs, "ycoord": ys, "zcoord": zs})
        self.y = jnp.concatenate([jnp.asarray(u1), jnp.asarray(u2), jnp.asarray(u3), self.y[len(u_wall):]])
        self.groups[:3] = [("u1", n), ("u2", n), ("u3", n)]
        self.sparse_pts = np.asarray(jnp.stack([xs, ys, zs], axis=1))