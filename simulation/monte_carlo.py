"""Monte Carlo replication, common random numbers, and stopping.

Each configuration (g, r, n) runs batches of 10^5 polygons until the rarest
knot type observed so far has a 95% Wilson interval with half width at most 5%
of its estimate, capped at 10^7 polygons.

Random streams are keyed by (g, n, batch), not by r, so the torus sweep uses
common random numbers. Batches are consumed in index order, so results do not
depend on the number of workers.
"""

import os
from multiprocessing import Pool

import numpy as np

import knot_model
from simulation.statistics import rarest_rel_half_width

SEED = 20261106
BATCH_SIZE = 100_000
MAX_REPLICATIONS = 10_000_000
TARGET_REL_HALF_WIDTH = 0.05
WORKERS = os.cpu_count() or 1


def make_rng(g, n, batch_id):
    """Return one reproducible batch stream; radius is excluded for CRN."""
    return np.random.default_rng([SEED, g, n, batch_id])


def simulate_batch(config, batch_id, batch_size=BATCH_SIZE):
    """Generate one batch of observations; experimental policy lives elsewhere."""
    g, r, n = config
    rng = make_rng(g, n, batch_id)
    vertices = knot_model.points(g, r, batch_size * n, rng)
    polygons = vertices.reshape(batch_size, n, 3)
    return knot_model.classify_batch(polygons)


def should_stop(counts, m):
    """Apply the precision target and the hard replication cap."""
    return (
        m >= MAX_REPLICATIONS
        or rarest_rel_half_width(counts, m) <= TARGET_REL_HALF_WIDTH
    )


def simulate(config, pool=None):
    """Batches in index order until the stopping rule holds.

    Batches finished in parallel beyond that point are discarded, so the
    stopping time is the one a single worker would reach. A caller may supply a
    shared process pool; otherwise this function owns, closes, and joins one.
    """
    owns_pool = pool is None
    if owns_pool:
        pool = Pool(WORKERS)
    try:
        counts = np.zeros(len(knot_model.LABELS), dtype=int)
        code_batches = []
        mismatches = 0
        batch_id = 0
        stop = False
        while not stop:
            job_count = min(WORKERS, MAX_REPLICATIONS // BATCH_SIZE - batch_id)
            jobs = [(config, batch_id + offset) for offset in range(job_count)]
            # starmap yields in job order even when workers finish out of order.
            for codes, batch_mismatches in pool.starmap(simulate_batch, jobs):
                code_batches.append(codes)
                mismatches += batch_mismatches
                batch_id += 1
                counts += np.bincount(codes, minlength=len(knot_model.LABELS))
                stop = should_stop(counts, batch_id * BATCH_SIZE)
                if stop:
                    break
        return np.concatenate(code_batches), mismatches
    finally:
        if owns_pool:
            pool.close()
            pool.join()


def simulate_cylinder_batch(n, batch_id, batch_size=BATCH_SIZE):
    """Knot indicators for one batch from the thin-torus limiting cylinder.

    The stream is exactly torus batch ``(g=1, n, batch_id)``. For n <= 8,
    ``c2 != 0`` is equivalent to being knotted for the possible knot types, so
    full Jones labels are unnecessary for this knotted/unknotted comparison.
    """
    rng = make_rng(1, n, batch_id)  # the stream of torus batch batch_id
    vertices = knot_model.cylinder_points(batch_size * n, rng)
    polygons = vertices.reshape(batch_size, n, 3)
    return knot_model.is_knotted_batch(polygons)


def simulate_cylinder(n, replications, pool=None):
    """Run the limiting model at the sample size shared by the thin torus runs."""
    owns_pool = pool is None
    if owns_pool:
        pool = Pool(WORKERS)
    try:
        full_batches, remainder = divmod(replications, BATCH_SIZE)
        jobs = [(n, batch_id, BATCH_SIZE) for batch_id in range(full_batches)]
        if remainder:
            jobs.append((n, full_batches, remainder))
        return np.concatenate(pool.starmap(simulate_cylinder_batch, jobs))
    finally:
        if owns_pool:
            pool.close()
            pool.join()
