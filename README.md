# isolation-forest-anomaly

Isolation Forest on numpy alone. Each tree splits a random subsample on a random feature at a random threshold; a point that needs few splits to separate is scored as anomalous with `s = 2 ** (-E[h(x)] / c(n))`. The demo ranks injected outliers against a max-absolute-z baseline so the two can be compared on the same data.

## Layout

```
isoforest/forest.py     IsolationForest, average_path_length
tests/test_forest.py    7 tests
demo.py                 the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
far 2-D outliers (4 to 9 units from the centre): 600 normal rows, 6 outliers, 2 features
  isolation forest  caught 4/6 in the top 6; outlier ranks [1, 2, 3, 4, 10, 18]
  z-score baseline  caught 6/6 in the top 6; outlier ranks [1, 2, 3, 4, 5, 6]
  score gap: outlier mean 0.715 vs normal mean 0.464

10-D outliers spread over every axis (about 1 sigma per axis): 600 normal rows, 6 outliers, 10 features
  isolation forest  caught 1/6 in the top 6; outlier ranks [1, 50, 125, 162, 229, 464]
  z-score baseline  caught 0/6 in the top 6; outlier ranks [10, 30, 38, 109, 354, 364]
  score gap: outlier mean 0.480 vs normal mean 0.443

rows just outside a dense cluster (far from neighbours, inside the global range): 600 normal rows, 6 outliers, 2 features
  isolation forest  caught 0/6 in the top 6; outlier ranks [85, 86, 89, 90, 93, 101]
  z-score baseline  caught 0/6 in the top 6; outlier ranks [96, 98, 100, 101, 102, 103]
  score gap: outlier mean 0.523 vs normal mean 0.468

single extreme row in 2-D: 600 normal rows, 3 outliers, 2 features
  isolation forest  caught 3/3 in the top 3; outlier ranks [1, 2, 3]
  z-score baseline  caught 3/3 in the top 3; outlier ranks [1, 2, 3]
  score gap: outlier mean 0.752 vs normal mean 0.464

top 5 scores in the last run:
  row 602 (outlier) score 0.752
  row 601 (outlier) score 0.752
  row 600 (outlier) score 0.752
  row 281 (normal ) score 0.731
  row 496 (normal ) score 0.714
```

`python -m pytest -q`:

```
.......                                                                  [100%]
7 passed in 0.74s
```

## What the numbers say

- Far outliers in 2-D (4 to 9 units out): isolation forest put 4 of 6 in the top 6, the z-score baseline all 6. On pure distance the simple baseline wins.
- Outliers spread across 10 dimensions at about 1 sigma per axis: isolation forest caught 1 of 6, z-score 0 of 6. Neither method finds rows that look ordinary on every axis.
- Rows just outside a dense cluster, far from their own neighbours but inside the global range: both methods miss the top ranks (isolation forest 85 to 101, z-score 96 to 103). The whole dense cluster is the globally isolated thing, so its members fill the top scores.
- A single extreme row: both methods rank all three injected points first.
- Scores tie easily, which is why the comparison uses ranks instead of a quantile cutoff.

## Limits

- This is a global isolation measure. It flags the dense cluster, not the points at that cluster's edge, so it is the wrong tool for local density anomalies (that is what LOF is for).
- High-dimensional data with spread-out anomalies defeats it, as the 10-D run shows.
- Scoring loops in Python over trees and rows: fine at thousands of rows, slow at millions.
- No missing-value handling, no feature subsampling beyond one random feature per split, and `predict` is a plain quantile of the scores, so `contamination` sets a count rather than a threshold you can compare across datasets.
- The tests assert ordering and determinism, not a recall figure on a benchmark. The demo numbers are from synthetic data with injected outliers.
