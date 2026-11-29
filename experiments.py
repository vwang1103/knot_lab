"""Scientific questions and configurations for the random-knot study.

This module states what is being compared; it contains no sampling, knot
classification, stopping, or confidence-interval implementation.
"""

VERTEX_COUNTS = (7, 8)
RATIOS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)

# Experiment 0 -- analytical validation. The six-vertex sphere has a known
# trefoil probability, 1 / (16 pi^2), and gates the rest of the study.
VALIDATION = (0, None, 6)

# Experiment 1 / RQ1 -- effect of surface genus. Hold r/R = 0.5 fixed and compare the
# sphere, torus, double torus, and triple torus for n = 7 and n = 8.
GENUS_CONFIGS = [
    config
    for n in VERTEX_COUNTS
    for config in ((0, None, n), (1, 0.5, n), (2, 0.5, n), (3, 0.5, n))
]

# Experiment 2 / RQ2 -- effect of torus shape. The radius is omitted from the RNG
# seed, so the sweep is intentionally coupled by common random numbers.
TORUS_CONFIGS = [(1, r, n) for n in VERTEX_COUNTS for r in RATIOS]

# Supplementary experiment supporting RQ2 -- thin-torus limit.
# As r/R -> 0, does the torus knotting probability approach the probability
# under the cylinder limiting model?
# Compare r/R = 0.01 and 0.02 with the cylinder, using the sample size common to
# both torus runs so every comparison remains paired by common random numbers.
THIN_LIMIT_RATIOS = (0.01, 0.02)
CYLINDER_VERTEX_COUNTS = VERTEX_COUNTS

# RQ3 -- pattern in genus at fixed shape. This comparison reuses results from
# Experiments 1 and 2; it requires no additional Monte Carlo configurations.

# (g, r, n), with row V first. dict preserves research-question ordering while
# preventing the shared r/R = 0.5 configurations from being simulated twice.
CONFIGS = list(dict.fromkeys([VALIDATION] + GENUS_CONFIGS + TORUS_CONFIGS))


def name(config):
    """Stable result-file stem for a configuration (g, r, n)."""
    g, r, n = config
    return f"g0_n{n}" if g == 0 else f"g{g}_r{r}_n{n}"


def cylinder_name(n):
    """Stable result-file stem for a cylinder limiting-model run."""
    return f"cylinder_n{n}"
