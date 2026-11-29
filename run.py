"""Experiment plan runner: knot types of random n-gons with vertices area uniform on genus g surfaces.

Row V (sphere, n = 6) runs first; if its interval for P(3_1) misses
1/(16 pi^2), nothing else runs. Finished configurations are skipped, so an
interrupted primary run resumes.

Usage: python3 run.py
Output: results/<name>.npz with ``codes``, the label code (index into LABELS) of
every polygon, in order. If no completed thin-limit summary exists, cylinder
observations are saved separately for the comparison performed by analyze.py.
"""

import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from experiments import (
    CONFIGS,
    CYLINDER_VERTEX_COUNTS,
    THIN_LIMIT_RATIOS,
    VALIDATION,
    cylinder_name,
    name,
)
from knot_model import CODE, LABELS
from simulation.monte_carlo import (
    BATCH_SIZE,
    MAX_REPLICATIONS,
    SEED,
    TARGET_REL_HALF_WIDTH,
    WORKERS,
    simulate,
    simulate_cylinder,
)
from simulation.statistics import CONFIDENCE_LEVEL, rarest_rel_half_width, wilson

# Increment when a code change makes otherwise identical cached observations stale.
RESULT_SCHEMA_VERSION = 1
THIN_LIMIT_RESULT_PATH = "results/thin_limit.json"


def result_path(config):
    return f"results/{name(config)}.npz"


def simulation_metadata():
    """Parameters that determine whether a cached simulation can be reused."""
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_replications": MAX_REPLICATIONS,
        "target_rel_half_width": TARGET_REL_HALF_WIDTH,
        "confidence_level": CONFIDENCE_LEVEL,
    }


def primary_metadata(config):
    g, r, n = config
    return simulation_metadata() | {
        "configuration": np.array([g, np.nan if r is None else r, n]),
    }


def cylinder_metadata(n, replications):
    return simulation_metadata() | {
        "model": "cylinder",
        "n": n,
        "replications": replications,
    }


def metadata_matches(path, expected):
    """Return False for legacy, incomplete, or differently configured results."""
    try:
        with np.load(path, allow_pickle=False) as result:
            for key, expected_value in expected.items():
                if key not in result.files:
                    return False
                actual = np.asarray(result[key])
                wanted = np.asarray(expected_value)
                if actual.shape != wanted.shape:
                    return False
                if np.issubdtype(wanted.dtype, np.number):
                    if not np.array_equal(actual, wanted, equal_nan=True):
                        return False
                elif not np.array_equal(actual, wanted):
                    return False
    except (OSError, ValueError):
        return False
    return True


def save_result(config, codes, mismatches):
    np.savez_compressed(
        result_path(config),
        codes=codes,
        c2_mismatch=mismatches,
        **primary_metadata(config),
    )


def load_result(config):
    with np.load(result_path(config), allow_pickle=False) as result:
        return result["codes"], int(result["c2_mismatch"])


def print_summary(config, codes, mismatches):
    m = len(codes)
    counts = np.bincount(codes, minlength=len(LABELS))
    low, high = wilson(m - counts[0], m)
    print(
        f"  m = {m:.1e}  P(knotted) = {1 - counts[0] / m:.5f} "
        f"[{low:.5f}, {high:.5f}]  rarest type relative half width = "
        f"{rarest_rel_half_width(counts, m):.3f}  c2 disagreements = "
        f"{mismatches}  other = {counts[-1]}",
        flush=True,
    )
    return counts


def validate_benchmark(codes):
    """Enforce the analytical n=6 sphere validation gate."""
    counts = np.bincount(codes, minlength=len(LABELS))
    m = len(codes)
    trefoils = counts[CODE["3_1 left"]] + counts[CODE["3_1 right"]]
    low, high = wilson(trefoils, m)
    exact = 1 / (16 * np.pi**2)
    print(
        f"  V: P(3_1) = {trefoils / m:.6f} [{low:.6f}, {high:.6f}], "
        f"exact 1/(16 pi^2) = {exact:.6f}"
    )
    if not low <= exact <= high:
        sys.exit("Row V failed: the interval misses the exact value. Stopping.")


def run_primary_experiments(pool):
    """Run validation first, then every unique genus and torus configuration."""
    for config in CONFIGS:
        path = result_path(config)
        # A matching filename alone is insufficient: parameters may have changed.
        current = os.path.exists(path) and metadata_matches(
            path, primary_metadata(config)
        )
        if os.path.exists(path) and not current:
            print(
                f"{name(config)} metadata is missing or outdated; rerunning", flush=True
            )
        if not current:
            started = time.time()
            codes, mismatches = simulate(config, pool)
            save_result(config, codes, mismatches)
            print(
                f"{name(config)} done in {(time.time() - started) / 60:.1f} min",
                flush=True,
            )
        codes, mismatches = load_result(config)
        print_summary(config, codes, mismatches)
        if config == VALIDATION:  # row V gate
            validate_benchmark(codes)


def run_cylinder_experiments(pool):
    """Generate cylinder observations at the torus runs' matched sample size.

    The cylinder map receives the same uniforms as the torus runs, so its
    later comparisons with r/R = 0.01 and 0.02 are paired. Knotted means
    c2 != 0 (exact for n <= 8). Statistical comparisons belong to analyze.py.

    Configurations stop at different replication counts. Restricting all three
    series to their common prefix preserves one-to-one CRN pairing and avoids
    treating unmatched observations as paired data.
    """
    for n in CYLINDER_VERTEX_COUNTS:
        replications = min(
            len(load_result((1, ratio, n))[0]) for ratio in THIN_LIMIT_RATIOS
        )
        path = f"results/{cylinder_name(n)}.npz"
        metadata = cylinder_metadata(n, replications)
        current = os.path.exists(path) and metadata_matches(path, metadata)
        if os.path.exists(path) and not current:
            print(
                f"{cylinder_name(n)} metadata is missing or outdated; rerunning",
                flush=True,
            )
        if not current:
            started = time.time()
            knotted = simulate_cylinder(n, replications, pool)
            np.savez_compressed(path, knotted=knotted, **metadata)
            print(
                f"{cylinder_name(n)} done in {(time.time() - started) / 60:.1f} min",
                flush=True,
            )
        else:
            print(
                f"{cylinder_name(n)} reused ({replications:,} replications)", flush=True
            )


def main():
    os.makedirs("results", exist_ok=True)
    with Pool(WORKERS) as pool:
        run_primary_experiments(pool)
        # The completed legacy summary represents 12.5 million cylinder draws.
        if os.path.exists(THIN_LIMIT_RESULT_PATH):
            print(f"{THIN_LIMIT_RESULT_PATH} reused; cylinder simulation skipped")
        else:
            run_cylinder_experiments(pool)


if __name__ == "__main__":
    main()
