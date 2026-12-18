"""Rank injected outliers against normal data, and compare with a z-score baseline.

Both methods only order rows by how unusual they look. Scoring is compared by rank (how many of the
outliers land in the top k), which avoids the tie problem a hard quantile cutoff has.
"""
import numpy as np

from isoforest import IsolationForest


def evaluate(name, normal, outliers):
    data = np.vstack([normal, outliers])
    is_outlier = np.arange(len(data)) >= len(normal)
    k = len(outliers)

    scores = IsolationForest(n_trees=150, random_state=7).fit(normal).score_samples(data)
    z = np.abs((data - normal.mean(axis=0)) / (normal.std(axis=0) + 1e-12)).max(axis=1)

    print(f"{name}: {len(normal)} normal rows, {k} outliers, {data.shape[1]} features")
    for label, values in (("isolation forest", scores), ("z-score baseline", z)):
        order = np.argsort(-values)
        caught = int(is_outlier[order[:k]].sum())
        ranks = sorted(int(np.flatnonzero(order == index)[0]) + 1 for index in np.flatnonzero(is_outlier))
        print(f"  {label:17} caught {caught}/{k} in the top {k}; outlier ranks {ranks}")
    print(f"  score gap: outlier mean {scores[is_outlier].mean():.3f} vs normal mean "
          f"{scores[~is_outlier].mean():.3f}")
    print()
    return scores, is_outlier


rng = np.random.default_rng(3)

normal2 = rng.normal(size=(600, 2))
directions = rng.normal(size=(6, 2))
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
far = directions * np.array([[4.0], [5.0], [6.0], [7.0], [8.0], [9.0]])
evaluate("far 2-D outliers (4 to 9 units from the centre)", normal2, far)

normal10 = rng.normal(size=(600, 10))
directions10 = rng.normal(size=(6, 10))
directions10 /= np.linalg.norm(directions10, axis=1, keepdims=True)
spread = directions10 * np.array([[2.5], [3.0], [3.5], [4.0], [4.5], [5.0]])
evaluate("10-D outliers spread over every axis (about 1 sigma per axis)", normal10, spread)

# a loose blob plus one dense cluster: the injected rows sit just outside the dense cluster, so they
# are far from their own neighbours but well inside the overall range of the data
normal_mix = np.vstack([rng.normal(size=(400, 2)),
                        rng.normal(size=(200, 2)) * 0.1 + np.array([5.0, 0.0])])
edge = rng.normal(size=(6, 2)) * 0.02 + np.array([5.45, 0.0])
evaluate("rows just outside a dense cluster (far from neighbours, inside the global range)", normal_mix, edge)

scores, is_outlier = evaluate("single extreme row in 2-D", normal2,
                              np.array([[9.0, -8.0], [8.5, -7.6], [9.4, -8.2]]))
top = np.argsort(-scores)[:5]
print("top 5 scores in the last run:")
for index in top:
    print(f"  row {index:3d} ({'outlier' if is_outlier[index] else 'normal ':7}) score {scores[index]:.3f}")
