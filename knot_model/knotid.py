"""Identify the knot type (with chirality) of a polygon via the Jones polynomial.

Pipeline: projection crossings -> PD code -> spherogram simplification -> Jones polynomial
(Kauffman bracket state sum) -> lookup in a table of prime knots up to 8 crossings,
their mirrors, and the composite knots granny (3_1#3_1), square (3_1#3_1*), 3_1#4_1.

Batch classification first uses c2. Here c2 = 0 means unknot, because every
knot on Calvo's lists for n <= 8 has c2 != 0 (including 8_18, whose c2 is -1).
A polygon with c2 != 0 is identified by a simplified diagram and Jones
polynomial lookup. The identified knot's c2 must equal the polygon's c2;
disagreements are counted.
"""

import warnings
from itertools import product

import numpy as np

from . import rj

warnings.filterwarnings("ignore")

MAX_CROSSINGS = 14  # state sum is 2^c; simplified diagrams of 8-gons are far smaller

# Mirror images remain separate labels.
LABELS = [
    "0_1",
    "3_1 left",
    "3_1 right",
    "4_1",
    "5_1",
    "5_1*",
    "5_2",
    "5_2*",
    "6_1",
    "6_1*",
    "6_2",
    "6_2*",
    "6_3",
    "granny",
    "granny*",
    "square",
    "8_19",
    "8_19*",
    "8_20",
    "8_20*",
    "other",
]
CODE = {lab: i for i, lab in enumerate(LABELS)}
RENAME = {
    "3_1": "3_1 left",
    "3_1*": "3_1 right",
}  # SnapPy's 3_1 has Jones t^-1 + t^-3 - t^-4: left handed
C2 = {
    "3_1": 1,
    "4_1": -1,
    "5_1": 3,
    "5_2": 2,
    "6_1": -2,
    "6_2": -1,
    "6_3": 1,
    "granny": 2,
    "square": 2,
    "8_19": 5,
    "8_20": 2,
}  # z^2 coefficient of the Conway polynomial, same for mirrors
SUPPORT = {6: LABELS[:3], 7: LABELS[:4], 8: LABELS[:-1]}  # Calvo's lists


def jones(pd, writhe):
    """Jones polynomial as a sorted tuple of (power of t, coefficient)."""
    c = len(pd)
    if c == 0:
        return ((0, 1),)
    labels = sorted({e for x in pd for e in x})
    idx = {e: i for i, e in enumerate(labels)}
    X = [[idx[e] for e in x] for x in pd]
    bracket = {}
    for state in product((0, 1), repeat=c):
        parent = list(range(len(labels)))

        for (a, b, cc, d), s in zip(X, state):
            pairs = (
                ((a, b), (cc, d)) if s == 0 else ((a, d), (b, cc))
            )  # A or B smoothing
            for p, q in pairs:
                parent[_find_root(parent, p)] = _find_root(parent, q)
        loops = len({_find_root(parent, i) for i in range(len(labels))})
        apow = state.count(0) - state.count(1)
        # (-A^2 - A^-2)^(loops-1), expanded binomially
        m = loops - 1
        for k in range(m + 1):
            coeff = (-1) ** m * _binom(m, k)
            e = apow + 2 * (m - k) - 2 * k
            bracket[e] = bracket.get(e, 0) + coeff
    # V(t) = (-A^3)^(-w) <K>, A = t^(-1/4)
    V = {}
    for e, co in bracket.items():
        if co == 0:
            continue
        ee = e - 3 * writhe
        assert ee % 4 == 0
        V[-ee // 4] = V.get(-ee // 4, 0) + co * (-1) ** (writhe % 2)
    return tuple(sorted((k, v) for k, v in V.items() if v != 0))


def _binom(m, k):
    from math import comb

    return comb(m, k)


def _find_root(parent, index):
    """Find a union-find root while compressing the traversed path."""
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def hfk_fingerprint(L):
    """Knot Floer homology ranks by (Alexander, Maslov) grading: a second, independent invariant."""
    return tuple(sorted(L.knot_floer_homology()["ranks"].items()))


def _canonical_label(labels):
    """Collapse the two names generated for an amphichiral knot."""
    ordered = sorted(labels)
    if len(ordered) == 2 and ordered[1] == ordered[0] + "*":
        return ordered[0]
    return "/".join(ordered)


def _table():
    import spherogram

    names = (
        ["3_1", "4_1", "5_1", "5_2", "6_1", "6_2", "6_3"]
        + [f"7_{i}" for i in range(1, 8)]
        + [f"8_{i}" for i in range(1, 22)]
    )
    entries = [(n, spherogram.Link(n)) for n in names]
    T, F = spherogram.Link("3_1"), spherogram.Link("4_1")
    entries += [
        ("granny", T.connected_sum(T)),
        ("square", T.connected_sum(T.mirror())),
        ("3_1#4_1", T.connected_sum(F)),
    ]
    table = {}
    for name, L in entries:
        for lab, K in ((name, L), (name + "*", L.mirror())):
            V = jones(K.PD_code(), K.writhe())
            table.setdefault(V, set()).add(lab)
            HFK[lab] = hfk_fingerprint(K)
    # amphichiral knots appear as {K, K*} under one polynomial: keep the base name
    return {V: _canonical_label(labs) for V, labs in table.items()}


TABLE, HFK = None, {}


def identify(P, check_hfk=False):
    """Knot type label of the polygon with vertices P (n x 3).
    With check_hfk, also return whether knot Floer homology agrees with the table entry."""
    global TABLE
    import spherogram

    if TABLE is None:
        TABLE = _table()
    o, u, s = rj.crossings(P)
    L = spherogram.Link(rj.pd_code(o, u, s)) if len(s) else None
    if L is not None:
        L.simplify("global")
    if L is None or len(L.crossings) == 0:
        return ("0_1", True) if check_hfk else "0_1"
    if len(L.crossings) > MAX_CROSSINGS:
        return ("unresolved", False) if check_hfk else "unresolved"
    label = TABLE.get(jones(L.PD_code(), L.writhe()), "other")
    if not check_hfk:
        return label
    names = [label] if label in HFK else [label + "*"] if label + "*" in HFK else []
    return label, bool(names) and hfk_fingerprint(L) == HFK[names[0]]


def _batch_c2(polygons):
    """Conway coefficients in chunks that bound vectorized temporary arrays."""
    return np.concatenate(
        [
            rj.batched_c2(polygons[i : i + 10_000])
            for i in range(0, len(polygons), 10_000)
        ]
    )


def is_knotted_batch(polygons):
    """Knot indicators for n <= 8 polygons, where c2 != 0 is exact."""
    return _batch_c2(polygons) != 0


def classify_batch(polygons):
    """Label codes of the polygons and the number of c2 disagreements.

    ``batched_c2`` is chunked to control the temporary arrays used by its
    vectorized Gauss-diagram calculation. Zero coefficients stay at code 0;
    nonzero cases go through diagram simplification and Jones identification.
    ``other`` collects anything outside the expected n <= 8 support.
    """
    size = len(polygons)
    c2 = _batch_c2(polygons)
    codes = np.zeros(size, dtype=np.uint8)
    mismatches = 0
    # Jones identification is expensive, so run it only for nonzero c2 values.
    for i in np.flatnonzero(c2):
        label = identify(polygons[i])
        mismatches += C2.get(label.rstrip("*")) != c2[i]
        codes[i] = CODE.get(RENAME.get(label, label), CODE["other"])
    return codes, mismatches
