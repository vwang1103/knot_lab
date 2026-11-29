# Random polygon knots on genus g surfaces: results

Experiment plan `experiment_list.tex`; design in `experiments.py`, mathematical code in `knot_model/`, and Monte Carlo methods in `simulation/`. Vertices i.i.d. area uniform; R = 1.
Stopping rule: batches of 10^5 until the rarest observed type has relative 95% Wilson half width at most 5%, capped at 10^7.

## Validation

* Row V (sphere, n = 6): P(3_1) = 0.006354 [0.006138, 0.006578] covers 1/(16 pi^2) = 0.006333.
* Sphere n = 7 and 8 agree with the earlier independent study (1.922% vs 1.917%; 3.887% vs 3.863%, z = 1.2).
* c2 of every identified knot matches the polygon's c2 in all 35 configurations; no type outside Calvo's lists appeared.
* Mirror symmetry (every surface here is reflection symmetric): 149 binomial chirality tests, 3 with p < 0.05 (7.5 expected), minimum p = 0.014.
* Sampler tests: KS p values 0.16 to 0.98 for both torus angles at r = 0.01, 0.5, 1; double and triple torus points lie on the surface to 1e-15.

## P(knotted), percent, 95% Wilson interval

| Surface | m (n = 7) | n = 7 | n = 8 (m = 10^7) |
|---|---|---|---|
| sphere | 2.00e+06 | 1.922 [1.903, 1.941] | 3.887 [3.875, 3.899] |
| torus r/R = 0.01 | 2.50e+06 | 1.648 [1.632, 1.664] | 3.399 [3.387, 3.410] |
| torus r/R = 0.02 | 2.50e+06 | 1.647 [1.631, 1.663] | 3.396 [3.385, 3.407] |
| torus r/R = 0.05 | 2.50e+06 | 1.638 [1.622, 1.654] | 3.377 [3.366, 3.388] |
| torus r/R = 0.1 | 2.60e+06 | 1.622 [1.607, 1.638] | 3.331 [3.319, 3.342] |
| torus r/R = 0.2 | 2.70e+06 | 1.577 [1.562, 1.592] | 3.248 [3.237, 3.259] |
| torus r/R = 0.3 | 2.80e+06 | 1.543 [1.529, 1.558] | 3.195 [3.184, 3.206] |
| torus r/R = 0.5 | 2.70e+06 | 1.542 [1.528, 1.557] | 3.165 [3.154, 3.176] |
| torus r/R = 0.7 | 2.60e+06 | 1.601 [1.586, 1.616] | 3.272 [3.261, 3.283] |
| torus r/R = 0.8 | 2.50e+06 | 1.649 [1.634, 1.665] | 3.367 [3.356, 3.378] |
| torus r/R = 0.9 | 2.40e+06 | 1.711 [1.695, 1.727] | 3.482 [3.471, 3.493] |
| torus r/R = 0.95 | 2.30e+06 | 1.747 [1.730, 1.764] | 3.551 [3.539, 3.562] |
| torus r/R = 0.98 | 2.30e+06 | 1.765 [1.748, 1.782] | 3.593 [3.581, 3.605] |
| torus r/R = 0.99 | 2.30e+06 | 1.771 [1.754, 1.788] | 3.606 [3.595, 3.618] |
| torus r/R = 1.0 | 2.30e+06 | 1.777 [1.760, 1.795] | 3.621 [3.609, 3.633] |
| double torus r/R = 0.5 | 2.70e+06 | 1.523 [1.508, 1.538] | 3.158 [3.147, 3.169] |
| triple torus r/R = 0.5 | 2.90e+06 | 1.510 [1.496, 1.524] | 3.141 [3.131, 3.152] |

## Findings

* Sphere to torus is the large effect: at r/R = 0.5 the torus has about 80% of the sphere's P(knotted) (0.803 at n = 7, 0.814 at n = 8).
* Beyond genus 1 the effect is small: at r/R = 0.5, double and triple torus are 0.2% to 2% (relative) below the torus; only the triple torus differs clearly (z of about 3 at both n).
* Shape matters more than genus: on the torus P(knotted) is lowest near r/R = 0.3 to 0.5, flattens as r/R goes to 0 (0.01 and 0.02 indistinguishable), and rises monotonically to the horn torus, where it is 14% to 15% above the minimum.
* As a fraction of the sphere value, the n = 7 and n = 8 torus curves nearly coincide.
* Common random numbers across r/R reduced the variance of neighbouring differences by 2.3x to 58x (largest where the ratio grid is dense).
* Achieved precision at n = 8 (cap 10^7): 4_1 1.1% to 1.3%; 5_2 and 5_2* 4.6% to 6.1%; 5_1 and 5_1* 5.5% to 7.1%; 6 crossing and 8 crossing types are reported as counts with Wilson intervals.

Full tables: `results/estimates.csv`, `results/paired.csv`.

## Statistical limitations

* The stopping rule is checked after every batch, so the fixed-sample Wilson intervals are nominal 95% intervals at a data-dependent stopping time; exact sequential coverage is not guaranteed.
* Unobserved knot types are excluded from the relative-precision rule. Reaching the stopping target therefore does not guarantee 5% relative precision for a type whose observed count is zero.
