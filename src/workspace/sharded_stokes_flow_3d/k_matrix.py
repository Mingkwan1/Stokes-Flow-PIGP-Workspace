import jax.numpy as jnp
from jax import jit

from kernel_functions import *

ϵ = 1E-6

def _strip(d):
    return {k: v for k, v in d.items() if k != "id"}

@jit
def build_K_jit(u1_wall, u2_wall, u3_wall, u1_inlet, u2_inlet, u3_inlet, p_inlet,
            f1_interior, f2_interior, f3_interior, s_interior, theta):
    k_uu = jnp.block([
        [build_k_u1u1(u1_wall, u1_wall, theta),   build_k_u1u2(u1_wall, u2_wall, theta),   build_k_u1u3(u1_wall, u3_wall, theta)],
        [build_k_u1u2(u1_wall, u2_wall, theta).T, build_k_u2u2(u2_wall, u2_wall, theta),   build_k_u2u3(u2_wall, u3_wall, theta)],
        [build_k_u1u3(u1_wall, u3_wall, theta).T, build_k_u2u3(u2_wall, u3_wall, theta).T, build_k_u3u3(u3_wall, theta)],
    ])
    k_uRu = jnp.block([
        [build_k_u1Ru1(u1_wall, u1_inlet, theta), build_k_u1Ru2(u1_wall, u2_inlet, theta), build_k_u1Ru3(u1_wall, u3_inlet, theta)],
        [build_k_u2Ru1(u2_wall, u1_inlet, theta), build_k_u2Ru2(u2_wall, u2_inlet, theta), build_k_u2Ru3(u2_wall, u3_inlet, theta)],
        [build_k_u3Ru1(u3_wall, u1_inlet, theta), build_k_u3Ru2(u3_wall, u2_inlet, theta), build_k_u3Ru3(u3_wall, u3_inlet, theta)],
    ])
    k_uRp = jnp.block([
        [build_k_u1Rp(u1_wall, p_inlet, theta)],
        [build_k_u2Rp(u2_wall, p_inlet, theta)],
        [build_k_u3Rp(u3_wall, p_inlet, theta)],
    ])
    k_uf = jnp.block([
        [build_k_u1f1(u1_wall, f1_interior, theta), build_k_u1f2(u1_wall, f2_interior, theta), build_k_u1f3(u1_wall, f3_interior, theta)],
        [build_k_u2f1(u2_wall, f1_interior, theta), build_k_u2f2(u2_wall, f2_interior, theta), build_k_u2f3(u2_wall, f3_interior, theta)],
        [build_k_u3f1(u3_wall, f1_interior, theta), build_k_u3f2(u3_wall, f2_interior, theta), build_k_u3f3(u3_wall, f3_interior, theta)],
    ])
    k_us = jnp.block([
        [build_k_u1s(u1_wall, s_interior, theta)],
        [build_k_u2s(u2_wall, s_interior, theta)],
        [build_k_u3s(u3_wall, s_interior, theta)],
    ])
    k_RuRu = jnp.block([
        [build_k_Ru1Ru1(u1_inlet, theta),             build_k_Ru1Ru2(u1_inlet, u2_inlet, theta),   build_k_Ru1Ru3(u1_inlet, u3_inlet, theta)],
        [build_k_Ru1Ru2(u1_inlet, u2_inlet, theta).T, build_k_Ru2Ru2(u2_inlet, theta),             build_k_Ru2Ru3(u2_inlet, u3_inlet, theta)],
        [build_k_Ru1Ru3(u1_inlet, u3_inlet, theta).T, build_k_Ru2Ru3(u2_inlet, u3_inlet, theta).T, build_k_Ru3Ru3(u3_inlet, theta)],
    ])
    k_RuRp = jnp.block([
        [build_k_Ru1Rp(u1_inlet, theta)],
        [build_k_Ru2Rp(u2_inlet, theta)],
        [build_k_Ru3Rp(u3_inlet, theta)],
    ])
    k_Ruf = jnp.block([
        [build_k_Ru1_f1(u1_inlet, f1_interior, theta), build_k_Ru1_f2(u1_inlet, f2_interior, theta), build_k_Ru1_f3(u1_inlet, f3_interior, theta)],
        [build_k_Ru2_f1(u2_inlet, f1_interior, theta), build_k_Ru2_f2(u2_inlet, f2_interior, theta), build_k_Ru2_f3(u2_inlet, f3_interior, theta)],
        [build_k_Ru3_f1(u3_inlet, f1_interior, theta), build_k_Ru3_f2(u3_inlet, f2_interior, theta), build_k_Ru3_f3(u3_inlet, f3_interior, theta)],
    ])
    k_Rus = jnp.block([
        [build_k_Ru1s(u1_inlet, s_interior, theta)],
        [build_k_Ru2s(u2_inlet, s_interior, theta)],
        [build_k_Ru3s(u3_inlet, s_interior, theta)],
    ])
    k_RpRp = build_k_RpRp(p_inlet, theta)
    k_Rpf = jnp.block([
        [build_k_Rp_f1(p_inlet, f1_interior, theta), build_k_Rp_f2(p_inlet, f2_interior, theta), build_k_Rp_f3(p_inlet, f3_interior, theta)],
    ])
    k_Rps = build_k_Rp_s(p_inlet, s_interior, theta)
    k_ff = jnp.block([
        [build_k_f1f1(f1_interior, theta),              build_k_f1f2(f1_interior, f2_interior, theta), build_k_f1f3(f1_interior, f3_interior, theta)],
        [build_k_f2f1(f1_interior, f2_interior, theta), build_k_f2f2(f2_interior, theta),              build_k_f2f3(f2_interior, f3_interior, theta)],
        [build_k_f3f1(f1_interior, f3_interior, theta), build_k_f3f2(f2_interior, f3_interior, theta), build_k_f3f3(f3_interior, theta)],
    ])
    k_fs = jnp.block([
        [build_k_f1s(f1_interior, s_interior, theta)],
        [build_k_f2s(f2_interior, s_interior, theta)],
        [build_k_f3s(f3_interior, s_interior, theta)],
    ])
    k_ss = build_k_ss(s_interior, theta)

    h = [k_uu.shape[0], k_RuRu.shape[0], k_RpRp.shape[0], k_ff.shape[0], k_ss.shape[0]]
    w = h
    def Z(i, j):
        return jnp.zeros((h[i], w[j]))

    K = jnp.block([
        [k_uu,   k_uRu,  k_uRp,  k_uf,   k_us ],
        [Z(1,0), k_RuRu, k_RuRp, k_Ruf,  k_Rus],
        [Z(2,0), Z(2,1), k_RpRp, k_Rpf,  k_Rps],
        [Z(3,0), Z(3,1), Z(3,2), k_ff,   k_fs ],
        [Z(4,0), Z(4,1), Z(4,2), Z(4,3), k_ss ],
    ])
    return K

def build_K(u1_wall, u2_wall, u3_wall, u1_inlet, u2_inlet, u3_inlet, p_inlet,
            f1_interior, f2_interior, f3_interior, s_interior, theta):
    return build_K_jit(*map(_strip, (u1_wall, u2_wall, u3_wall, u1_inlet, u2_inlet, u3_inlet, p_inlet,
                                      f1_interior, f2_interior, f3_interior, s_interior)), theta)

# jnp.set_printoptions(precision=3, suppress=True, linewidth=320)
# print(K.shape)
# print(K)

### Need to make code that build a K matrix
## The matrix should be a square matrix with the size of every training points combined.

# To know which hyperparams to use, we will tag them with "u1" "u2" "p", then if
# "u1-u1" "u1-u2" "u1-p" "u2-u2" "u2-p" "p-p", we will use the corresponding hyperparams.

# In addition to that, the differential and on which element too will be recognize via a tagging system.
# Firtly, D, Dp, L, Lp
# Secondly, alpha or beta.
# Everything have to be calculated before the numerical calculation started, while in matrix form.
# How do i make a system where u alpha - f beta get recognized immediately?
# Let's make every point a size 3-5 line and then calculate everything and then we can inspect the inside of the K_training matrix
# After that works out, we can train the hyperparameters to get the optimized value.
# Let's finish this by tonight 


def no_cross(theta):
    # u1-u2, u1-u3, u2-u3, u1-p, u2-p, u3-p amplitudes: exp(-inf) = 0
    return theta.at[jnp.array([4, 8, 16, 24, 28, 32])].set(-jnp.inf)

class KMatrix:
    def __init__(self, data, verbose=False, diag=None):
        self.t, self.verbose, self.diag = data.train, verbose, diag

    def build(self, theta):
        theta = no_cross(theta) # turn off to turn back to original
        t = self.t
        return build_K(t.u1_wall, t.u2_wall, t.u3_wall, t.u1_inlet, t.u2_inlet, t.u3_inlet, t.p_inlet,
                       t.f1_interior, t.f2_interior, t.f3_interior, t.s_interior, theta)

    def check(self, theta, label=""):
        if self.verbose:
            K = self.build(theta)
            self.diag.K(jnp.triu(K) + jnp.triu(K, 1).T, label)