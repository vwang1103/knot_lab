"""Area uniform samplers on the surfaces of the experiment plan (R = 1).

g = 0: the unit sphere.
g >= 1: the boundary of the r neighborhood of g unit circles in the xy plane centered at (0,0), (2,0), (4,0).
        For g = 1 this is the torus of revolution with tube radius r.
"""

import numpy as np


def torus(U, r):
    """Map uniforms U[..., :2] to the torus (R = 1, tube radius r), area uniform.
    theta = 2 pi U0. The tube angle phi (0 on the outer equator) has density (1 + r cos phi) / (2 pi),
    so phi = F^-1(U1) with F(phi) = (phi + r sin phi) / (2 pi), solved by bisection
    (F is increasing for every r <= 1, including the horn torus)."""
    th, u = 2 * np.pi * U[..., 0], U[..., 1]
    lo, hi = np.zeros_like(u), np.full_like(u, 2 * np.pi)
    for _ in range(55):  # interval 2 pi / 2^55 < 1e-15
        mid = (lo + hi) / 2
        below = mid + r * np.sin(mid) < 2 * np.pi * u
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    ph = (lo + hi) / 2
    rho = 1 + r * np.cos(ph)
    return np.stack([rho * np.cos(th), rho * np.sin(th), r * np.sin(ph)], axis=-1)


def dist_to_circles(X, g):
    """Distance from points X (..., 3) to each of the g unit circles, shape (..., g)."""
    cx = 2.0 * np.arange(g)
    rho = np.hypot(X[..., None, 0] - cx, X[..., None, 1])
    return np.hypot(rho - 1, X[..., None, 2])


def points(g, r, size, rng):
    """size i.i.d. area uniform points on the genus g surface, shape (size, 3)."""
    if g == 0:
        X = rng.standard_normal((size, 3))
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    if g == 1:
        # No rejection here: each radius receives the same uniforms under CRN.
        return torus(rng.random((size, 2)), r)
    # The surface is the union of the parts of the g tori lying outside the other tubes. The tori have
    # equal area, so: pick a torus uniformly, sample it area uniformly, drop points inside another tube.
    out, have = [], 0
    while have < size:
        k = rng.integers(g, size=size)
        X = torus(rng.random((size, 2)), r)
        X[:, 0] += 2.0 * k
        D = dist_to_circles(X, g)
        D[np.arange(size), k] = np.inf  # ignore the torus the point was drawn on
        X = X[(D >= r).all(axis=1)]
        out.append(X)
        have += len(X)
    return np.concatenate(out)[:size]


def cylinder_points(size, rng):
    """Thin-torus limiting model, coupled to :func:`torus` by the same uniforms.

    Scale z by 1/r (an affine map, so knot types are unchanged). With the
    inverse CDF coupling, vertex i of the torus polygon becomes

        ((1 + r cos phi_i) cos theta_i,
         (1 + r cos phi_i) sin theta_i,
         sin phi_i),

    which tends to (cos theta_i, sin theta_i, sin(2 pi U_i)) as r -> 0:
    points on a unit cylinder with arcsine distributed heights. That limit
    polygon is embedded almost surely, so P(K) on the torus tends to P(K) for
    this cylinder model.
    """
    U = rng.random((size, 2))
    th, ph = 2 * np.pi * U[:, 0], 2 * np.pi * U[:, 1]
    return np.stack([np.cos(th), np.sin(th), np.sin(ph)], axis=-1)
