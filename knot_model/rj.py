"""Random jump (uniform random polygon) knots: sampling and invariants.

One knot = n i.i.d. points in R^3 joined cyclically by straight segments.
Invariants are read off the projection to the xy plane.
"""

import numpy as np


# ---------- vertex distributions ----------
def sample_points(dist, n, rng):
    if dist == "cube":  # uniform in [0,1]^3
        return rng.random((n, 3))
    if dist == "slab":  # cube squashed 100x in z (affine image of cube)
        return rng.random((n, 3)) * np.array([1.0, 1.0, 0.01])
    if dist == "gauss":  # standard normal in R^3
        return rng.standard_normal((n, 3))
    if dist == "ball":  # uniform in unit ball
        v = rng.standard_normal((n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v * rng.random((n, 1)) ** (1 / 3)
    if dist == "sphere":  # uniform on unit sphere surface
        v = rng.standard_normal((n, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    if dist == "cylinder":  # uniform in solid cylinder r<=1, |z|<=1
        th = rng.random(n) * 2 * np.pi
        r = np.sqrt(rng.random(n))
        return np.column_stack([r * np.cos(th), r * np.sin(th), 2 * rng.random(n) - 1])
    raise ValueError(dist)


# ---------- crossings of the xy projection ----------
def crossings(P):
    """Return arrays over crossings: position of over pass, position of under pass
    (positions along the curve in [0, n)), and sign (+1/-1).
    Sign = sign of z-component of (over direction) x (under direction)."""
    n = len(P)
    A = P
    D = np.roll(P, -1, axis=0) - P  # edge i goes A[i] -> A[i]+D[i]
    edge_i, edge_j = np.triu_indices(n, 2)  # i < j-1
    keep = ~((edge_i == 0) & (edge_j == n - 1))  # edges 0 and n-1 are adjacent
    edge_i, edge_j = edge_i[keep], edge_j[keep]
    dx, dy = D[edge_i, 0], D[edge_i, 1]
    ex, ey = D[edge_j, 0], D[edge_j, 1]
    wx, wy = A[edge_j, 0] - A[edge_i, 0], A[edge_j, 1] - A[edge_i, 1]
    den = dx * ey - dy * ex
    t = (wx * ey - wy * ex) / den  # param on edge i
    u = (wx * dy - wy * dx) / den  # param on edge j
    hit = (t > 0) & (t < 1) & (u > 0) & (u < 1)
    edge_i, edge_j, t, u = edge_i[hit], edge_j[hit], t[hit], u[hit]
    zi = A[edge_i, 2] + t * D[edge_i, 2]
    zj = A[edge_j, 2] + u * D[edge_j, 2]
    i_over = zi > zj
    pos_i, pos_j = edge_i + t, edge_j + u
    over = np.where(i_over, pos_i, pos_j)
    under = np.where(i_over, pos_j, pos_i)
    cz = (
        D[edge_i, 0] * D[edge_j, 1] - D[edge_i, 1] * D[edge_j, 0]
    )  # (edge i) x (edge j)
    sign = np.where(i_over, np.sign(cz), -np.sign(cz)).astype(int)
    return over, under, sign


def casson_c2(over, under, sign, base=0.0, n=None, pattern="A"):
    """Polyak-Viro Gauss diagram formula for c2 with a base point.
    Pattern A: from the base point we meet a-under, b-over, a-over, b-under."""
    if len(sign) < 2:
        return 0
    if base:
        over = (over - base) % n
        under = (under - base) % n
    Oa, Ua = over[:, None], under[:, None]
    Ob, Ub = over[None, :], under[None, :]
    if pattern == "A":
        m = (Ua < Ob) & (Ob < Oa) & (Oa < Ub)
    else:
        m = (Oa < Ub) & (Ub < Ua) & (Ua < Ob)
    return int((sign[:, None] * sign[None, :] * m).sum())


def pd_code(over, under, sign):
    """Planar diagram code (KnotTheory/spherogram convention):
    each crossing (under_in, ., under_out, .) read counterclockwise."""
    C = len(sign)
    pos = np.concatenate([over, under])
    order = np.argsort(pos)  # passages along the curve
    rank = np.empty(2 * C, dtype=int)
    rank[order] = np.arange(2 * C)  # passage k is entered by edge rank-1
    L = 2 * C
    pd = []
    for k in range(C):
        o, uu = rank[k], rank[C + k]
        u_in, u_out = (uu - 1) % L, uu
        o_in, o_out = (o - 1) % L, o
        if sign[k] > 0:
            pd.append((u_in, o_out, u_out, o_in))
        else:
            pd.append((u_in, o_in, u_out, o_out))
    return pd


def batched_c2(P):
    """c2 for a batch of polygons P of shape (K, n, 3), same Gauss diagram formula as casson_c2."""
    n = P.shape[1]
    edge_i, edge_j = np.triu_indices(n, 2)
    keep = ~((edge_i == 0) & (edge_j == n - 1))
    edge_i, edge_j = edge_i[keep], edge_j[keep]
    D = np.roll(P, -1, axis=1) - P
    dx, dy, dz = D[:, edge_i, 0], D[:, edge_i, 1], D[:, edge_i, 2]
    ex, ey = D[:, edge_j, 0], D[:, edge_j, 1]
    wx = P[:, edge_j, 0] - P[:, edge_i, 0]
    wy = P[:, edge_j, 1] - P[:, edge_i, 1]
    den = dx * ey - dy * ex
    t = (wx * ey - wy * ex) / den
    u = (wx * dy - wy * dx) / den
    hit = (t > 0) & (t < 1) & (u > 0) & (u < 1)
    zi = P[:, edge_i, 2] + t * dz
    zj = P[:, edge_j, 2] + u * D[:, edge_j, 2]
    iov = zi > zj
    over = np.where(iov, edge_i + t, edge_j + u)
    under = np.where(iov, edge_j + u, edge_i + t)
    sign = np.where(iov, np.sign(den), -np.sign(den)) * hit
    m = (
        (under[:, :, None] < over[:, None, :])
        & (over[:, None, :] < over[:, :, None])
        & (over[:, :, None] < under[:, None, :])
    )
    return np.einsum("ka,kb,kab->k", sign, sign, m.astype(float)).round().astype(int)
