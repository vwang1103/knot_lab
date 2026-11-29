# Knot types of random polygons on genus-g surfaces

Implements `experiment_list.tex`: n = 7, 8 vertices i.i.d. area uniform on the
sphere, the torus (14 ratios r/R), and the double and triple torus at r/R = 0.5,
plus the n = 6 sphere sanity check (row V). The implementation separates the
mathematical knot model from Monte Carlo methodology, experimental design,
analysis, and report generation.

## Project structure

| Path | Responsibility |
|---|---|
| `knot_model/surfaces.py` | Area-uniform surface samplers, cylinder-limit sampler, and geometric distances. |
| `knot_model/rj.py` | Polygon crossings, Conway invariant, and planar-diagram calculations. |
| `knot_model/knotid.py` | Jones-polynomial identification and two-stage batch classification. |
| `simulation/monte_carlo.py` | Reproducible streams, CRN, batching, multiprocessing, stopping, and cylinder execution. |
| `simulation/statistics.py` | Estimation, confidence intervals, precision, independent comparisons, and paired comparisons. |
| `experiments.py` | Validation, genus, torus-thickness, and thin-limit experimental designs. |
| `run.py` | Runs configured experiments, enforces validation, and saves results. |
| `analyze.py` | Analyzes results by research question and writes CSV summaries. |
| `export_tex.py` | Formats report tables and figures. |
| `test_surfaces.py` | Scientific diagnostics for the surface samplers. |

## Workflow

```bash
python3 run.py
python3 analyze.py
python3 export_tex.py
```

`run.py` skips completed configurations whose saved metadata matches the current
seed and simulation parameters. It also reuses `results/thin_limit.json` when
present, avoiding another 12.5 million cylinder draws. If that summary is
absent, it generates matched cylinder observations and `analyze.py` performs
the paired thin-limit comparison. To run the sampler diagnostics separately:

```bash
python3 test_surfaces.py
```

Compile the report by running `pdflatex results.tex` twice inside `tex/`.
`run.py` uses every core and gives the same result for any number of workers.

## Experimental design

- **Analytical validation:** six-vertex sphere polygons are checked against the
  exact trefoil probability `1 / (16 pi^2)` before the rest of the study runs.
- **RQ1 — Surface genus:** seven- and eight-vertex polygons are compared from
  genus 0 through genus 3 at radius ratio 0.5.
- **RQ2 — Torus shape:** 14 radius ratios from 0.01 through 1.0 are compared
  using common random numbers.
- **RQ2 supplementary — Thin-torus limit:** asks whether P(knotted) approaches the
  unit-cylinder limiting probability as r/R tends to zero. Ratios 0.01 and
  0.02 are paired with the cylinder model at matched sample sizes; the analysis
  reports P(torus) - P(cylinder) and its paired confidence interval.
- **RQ3 — Genus versus shape:** compares the genus 1-to-3 effect with the
  r/R = 0.5-to-1.0 shape effect using existing results; no new simulation is
  required.

Each primary configuration runs in batches of 100,000 until the rarest observed
modeled knot type has a 95% Wilson relative half width of at most 5%, or until
10 million replications. Streams are keyed by `(g, n, batch)`, deliberately
excluding radius, and completed parallel batches are consumed in deterministic
index order.

## Design decisions

- **Classification.** c2 = 0 means unknot (every knot on Calvo's lists for
  n <= 8 has c2 != 0, including 8_18, whose c2 is -1). Polygons with c2 != 0
  are identified by their Jones polynomial after diagram simplification.
  Check: the identified knot's c2 must equal the polygon's c2 (counted as
  `c2_mismatch`).
- **Labels.** Mirror images are separate: `3_1 left` (Jones
  t^-1 + t^-3 - t^-4) and `3_1 right`; other chiral knots are K (the Rolfsen
  diagram in SnapPy) and K*. `other` collects anything outside Calvo's lists;
  it should stay 0.
- **Common random numbers.** Streams are keyed by (g, n, batch), not r, so every
  torus ratio sees the same uniforms. Configurations stop at different m, and
  the paired differences use the replications both runs share.
- **Stopping rule.** The rarest observed type excludes the unknot and `other`.
  For n = 8 some 6 crossing type is always observed and never reaches 5%, so
  every n = 8 configuration runs to the cap of 10^7.
- **Intervals.** The completed study uses a fixed nominal 95% level with
  z = 1.96. Wilson intervals agree with normal intervals when counts are large.

## Statistical limitations

- The precision rule is evaluated after every batch. Because the stopping time
  is data-dependent, the reported fixed-sample Wilson intervals are nominal
  95% intervals; the sequential procedure does not guarantee exact 95%
  coverage.
- The stopping criterion uses the rarest *observed* modeled knot type.
  Unobserved rare types are excluded, so satisfying the stopping rule does not
  establish the target relative precision for a type with count zero.

## Success checks

1. Row V: the Wilson interval for P(3_1) covers 1/(16 pi^2) (enforced by
   `run.py`).
2. Sphere n = 7, 8 agree with the earlier independent study (P(knotted) 1.917%
   and 3.863%).
3. `c2_mismatch` = 0 and `other` = 0 in every configuration.
4. `test_surfaces.py` passes.

Dependencies are listed in `requirements.txt`.
