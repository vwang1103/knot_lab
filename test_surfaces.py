"""Checks that the samplers are area uniform and that points lie on the intended surfaces."""

import numpy as np
from scipy import stats

from knot_model import surfaces

rng = np.random.default_rng(0)
K = 200_000

# Torus: theta is uniform and phi has CDF (phi + r sin phi) / (2 pi). Kolmogorov Smirnov p values should not be small.
for r in (0.01, 0.5, 1.0):
    X = surfaces.points(1, r, K, rng)
    th = np.arctan2(X[:, 1], X[:, 0]) % (2 * np.pi)
    ph = np.arctan2(X[:, 2], np.hypot(X[:, 0], X[:, 1]) - 1) % (2 * np.pi)
    p_th = stats.kstest(th / (2 * np.pi), "uniform").pvalue
    p_ph = stats.kstest(
        ph,
        lambda t, radius=r: (t + radius * np.sin(t)) / (2 * np.pi),
    ).pvalue
    print(f"torus r = {r}: KS p value theta = {p_th:.3f}, phi = {p_ph:.3f}")

# Double and triple torus: every point is at distance exactly r from the circles (on the boundary, not inside
# another tube), and the surface is symmetric under x -> 2(g - 1) - x, so the mean of x is g - 1.
for g in (2, 3):
    X = surfaces.points(g, 0.5, K, rng)
    off = np.abs(surfaces.dist_to_circles(X, g).min(axis=1) - 0.5).max()
    z = (X[:, 0].mean() - (g - 1)) / (X[:, 0].std() / np.sqrt(K))
    print(
        f"g = {g}, r = 0.5: max |distance - r| = {off:.1e}, mean x z score = {z:+.2f}"
    )
