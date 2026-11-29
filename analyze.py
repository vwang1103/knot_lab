"""Tables from results/*.npz, organized by research question.

results/estimates.csv: for every configuration, P(knotted) and each knot type
  with its 95% Wilson interval. Every type allowed for that n is listed (count
  0 gives an upper bound); any other label seen is listed too.
results/paired.csv: torus sweep, P(r2) - P(r1) for neighbouring ratios, over the
  replications both runs share (same random numbers), with a 95% normal interval
  and the variance reduction factor relative to independent runs,
  var(x) + var(y) over var(y - x).
results/thin_limit.json: cylinder estimate and paired torus-minus-cylinder
  comparisons for r/R = 0.01 and 0.02.

Statistical formulas live in ``simulation.statistics``. This file selects the
estimands and comparisons needed to answer the experiment's research questions.
"""

import csv
import json
import os
from itertools import pairwise

import numpy as np

from experiments import (
    GENUS_CONFIGS,
    RATIOS,
    THIN_LIMIT_RATIOS,
    TORUS_CONFIGS,
    VALIDATION,
    VERTEX_COUNTS,
    cylinder_name,
    name,
)
from knot_model import LABELS, SUPPORT
from simulation.statistics import (
    CONFIDENCE_LEVEL,
    paired_difference,
    relative_half_width,
    variance_reduction_factor,
    wilson,
)


def load(config):
    with np.load(f"results/{name(config)}.npz", allow_pickle=False) as result:
        return result["codes"]


def estimate_rows(configs):
    """Estimate each requested configuration, skipping unavailable results."""
    rows = []
    for config in configs:
        if not os.path.exists(f"results/{name(config)}.npz"):
            continue
        g, r, n = config
        codes = load(config)
        m = len(codes)
        counts = np.bincount(codes, minlength=len(LABELS))
        items = [("knotted", m - counts[0])] + [
            (label, counts[i])
            for i, label in enumerate(LABELS)
            if label in SUPPORT[n] or counts[i] > 0
        ]
        for label, count in items:
            low, high = wilson(count, m)
            rows.append(
                [
                    g,
                    r,
                    n,
                    m,
                    label,
                    count,
                    count / m,
                    low,
                    high,
                    relative_half_width(count, m),
                ]
            )
        print(f"{name(config):14s} m = {m:.1e}  P(knotted) = {items[0][1] / m:.5f}")
    return rows


# ---------- Validation ----------
def analyze_validation():
    return estimate_rows([VALIDATION])


# ---------- RQ1: Surface genus ----------
def analyze_genus():
    return estimate_rows(GENUS_CONFIGS)


# ---------- RQ2: Torus shape ----------
def analyze_torus_ratios():
    genus_set = set(GENUS_CONFIGS)
    return estimate_rows(
        [config for config in TORUS_CONFIGS if config not in genus_set]
    )


# ---------- RQ2 supplementary analysis: Thin-torus limit ----------
def analyze_thin_limit():
    """Calculate and interpret whether the thin torus agrees with its limit.

    The estimand is P_torus(knotted) - P_cylinder(knotted). A paired interval
    containing zero means the simulation does not resolve a difference at that
    radius; decreasing differences from r/R = 0.02 to 0.01 provide evidence of
    convergence toward the limiting model.
    """
    required = [f"results/{cylinder_name(n)}.npz" for n in VERTEX_COUNTS] + [
        f"results/{name((1, ratio, n))}.npz"
        for n in VERTEX_COUNTS
        for ratio in THIN_LIMIT_RATIOS
    ]
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        print(
            "thin-limit analysis skipped; run.py has not produced all required observations"
        )
        return

    results = {"confidence_level": CONFIDENCE_LEVEL}
    for n in VERTEX_COUNTS:
        with np.load(f"results/{cylinder_name(n)}.npz", allow_pickle=False) as data:
            cylinder = data["knotted"]
        torus = {ratio: load((1, ratio, n)) != 0 for ratio in THIN_LIMIT_RATIOS}
        # All paired estimators must use the common observation prefix.
        m = min(len(cylinder), *(len(indicators) for indicators in torus.values()))
        cylinder = cylinder[:m]
        low, high = wilson(cylinder.sum(), m)
        result = {
            "m": m,
            "p": float(cylinder.mean()),
            "low": float(low),
            "high": float(high),
        }
        for ratio, indicators in torus.items():
            indicators = indicators[:m]
            difference, diff_low, diff_high = paired_difference(cylinder, indicators)
            result[f"diff_{ratio}"] = [
                float(difference),
                float(diff_low),
                float(diff_high),
                int((indicators != cylinder).sum()),
            ]
        results[n] = result

        print(f"cylinder n={n}: m = {result['m']:.1e}  P(knotted) = {result['p']:.5f}")
        for ratio in THIN_LIMIT_RATIOS:
            difference, low, high, discordant = result[f"diff_{ratio}"]
            conclusion = (
                "interval includes 0" if low <= 0 <= high else "resolved difference"
            )
            print(
                f"  torus r/R={ratio:g} minus cylinder: {difference:+.6f} "
                f"[{low:+.6f}, {high:+.6f}], discordant pairs = {discordant} "
                f"({conclusion})"
            )

    with open("results/thin_limit.json", "w") as output_file:
        json.dump(results, output_file, indent=1)


# ---------- RQ3: Genus versus shape ----------
def analyze_genus_vs_shape():
    """Compare the genus effect with the torus-shape effect using existing runs."""
    rows = []
    for n in VERTEX_COUNTS:
        torus = (1, 0.5, n)
        triple_torus = (3, 0.5, n)
        horn_torus = (1, 1.0, n)
        configs = (torus, triple_torus, horn_torus)
        if not all(os.path.exists(f"results/{name(config)}.npz") for config in configs):
            print(f"RQ3 n={n} skipped; required simulation results are missing")
            continue

        probabilities = {}
        for config in configs:
            codes = load(config)
            probabilities[config] = np.count_nonzero(codes) / len(codes)
        genus_change = probabilities[triple_torus] / probabilities[torus] - 1
        shape_change = probabilities[horn_torus] / probabilities[torus] - 1
        row = {
            "n": n,
            "genus_1_to_3": genus_change,
            "ratio_0.5_to_1.0": shape_change,
        }
        rows.append(row)
        print(
            f"RQ3 n={n}: genus 1 -> 3 = {100 * genus_change:+.2f}%; "
            f"r/R 0.5 -> 1.0 = {100 * shape_change:+.2f}%"
        )
    return rows


# ---------- Simulation methodology: Precision ----------
def analyze_precision():
    rows = analyze_validation() + analyze_genus() + analyze_torus_ratios()
    with open("results/estimates.csv", "w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "g",
                "r",
                "n",
                "m",
                "knot",
                "count",
                "p_hat",
                "wilson_low",
                "wilson_high",
                "rel_half_width",
            ]
        )
        writer.writerows(rows)


# ---------- Simulation methodology: CRN variance reduction ----------
def analyze_variance_reduction():
    """Compare neighboring torus radii over their shared CRN observations."""
    rows = []
    for n in VERTEX_COUNTS:
        for r1, r2 in pairwise(RATIOS):
            configs = ((1, r1, n), (1, r2, n))
            if not all(
                os.path.exists(f"results/{name(config)}.npz") for config in configs
            ):
                continue
            first, second = (load(config) for config in configs)
            m = min(len(first), len(second))
            first, second = first[:m], second[:m]
            tests = {"knotted": (first != 0, second != 0)}
            tests.update(
                {
                    LABELS[i]: (first == i, second == i)
                    for i in range(1, len(LABELS))
                    if ((first == i) | (second == i)).any()
                }
            )
            for label, (x, y) in tests.items():
                difference, low, high = paired_difference(x, y)
                rows.append(
                    [
                        n,
                        r1,
                        r2,
                        m,
                        label,
                        x.mean(),
                        y.mean(),
                        difference,
                        low,
                        high,
                        variance_reduction_factor(x, y),
                    ]
                )
    with open("results/paired.csv", "w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "n",
                "r1",
                "r2",
                "m_common",
                "knot",
                "p_r1",
                "p_r2",
                "diff",
                "low",
                "high",
                "variance_reduction",
            ]
        )
        writer.writerows(rows)


def main():
    analyze_precision()
    analyze_thin_limit()
    analyze_genus_vs_shape()
    analyze_variance_reduction()


if __name__ == "__main__":
    main()
