"""Statistical methods shared by stopping, analysis, and reporting.

The module contains formulas, not decisions about which configurations should
be compared. Binomial estimates use Wilson intervals; paired differences use
the common observations shared by two CRN runs; independent comparisons use
large-sample normal or delta-method approximations. The completed study uses a
fixed nominal 95% confidence level with z = 1.96 throughout.
"""

from math import erfc, sqrt

import numpy as np

CONFIDENCE_LEVEL = 0.95
Z_VALUE = 1.96


# ---------- probability estimation and confidence intervals ----------
def estimate_probability(count, m):
    return count / m


def wilson(count, m):
    """Nominal 95% Wilson score interval for a binomial probability."""
    z = Z_VALUE
    p = estimate_probability(count, m)
    denominator = 1 + z * z / m
    center = (p + z * z / (2 * m)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / denominator
    return center - half_width, center + half_width


# ---------- precision and replication determination ----------
def relative_half_width(count, m):
    """Wilson half width divided by the Monte Carlo probability estimate."""
    if count == 0:
        return np.inf
    low, high = wilson(count, m)
    return (high - low) / 2 / estimate_probability(count, m)


def rarest_rel_half_width(counts, m):
    """Wilson half width over the estimate, for the rarest knot type observed.

    The unknot and ``other`` are excluded. Unobserved types are also excluded
    because their relative half width is undefined.
    """
    observed = np.asarray(counts)[1:-1]  # exclude unknot and catch-all "other"
    observed = observed[observed > 0]
    return np.inf if len(observed) == 0 else relative_half_width(observed.min(), m)


# ---------- independent comparisons and hypothesis tests ----------
def ratio_ci(x1, m1, x0, m0):
    """Ratio p1/p0 and nominal 95% delta-method interval on the log scale."""
    z = Z_VALUE
    p1, p0 = estimate_probability(x1, m1), estimate_probability(x0, m0)
    standard_error = np.sqrt((1 - p1) / x1 + (1 - p0) / x0)
    ratio = p1 / p0
    return (
        ratio,
        ratio * np.exp(-z * standard_error),
        ratio * np.exp(z * standard_error),
    )


def diff_p(x1, m1, x0, m0):
    """Two-sided normal-test p-value for a difference of independent proportions."""
    p1, p0 = estimate_probability(x1, m1), estimate_probability(x0, m0)
    standard_error = np.sqrt(p1 * (1 - p1) / m1 + p0 * (1 - p0) / m0)
    return erfc(abs(p1 - p0) / standard_error / sqrt(2))


# ---------- paired comparisons (common random numbers) ----------
def paired_difference(x, y):
    """Mean of y-x and its nominal 95% paired normal interval."""
    z = Z_VALUE
    difference = np.asarray(y, dtype=float) - np.asarray(x, dtype=float)
    estimate = difference.mean()
    half_width = z * difference.std(ddof=1) / np.sqrt(len(difference))
    return estimate, estimate - half_width, estimate + half_width


def variance_reduction_factor(x, y):
    """Independent variance divided by paired-difference variance."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    difference_variance = (y - x).var()
    return (
        (x.var() + y.var()) / difference_variance if difference_variance > 0 else np.inf
    )
