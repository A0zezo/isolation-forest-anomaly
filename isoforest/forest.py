"""Isolation Forest on numpy alone: random split trees, path-length anomaly scores.

An isolated point needs few splits to separate it from the rest, so short average path length means
"anomalous". Each tree is built on a random subsample, splitting on a random feature at a random
threshold between that feature's min and max until a depth limit or a single point.

The score follows the original definition: s = 2 ** (-E[h(x)] / c(n)), where c(n) is the average
path length of an unsuccessful search in a binary search tree of n points. Scores near 1 mean
isolated, near 0.5 means unremarkable.
"""
from __future__ import annotations

import math

import numpy as np

_EULER = 0.5772156649015329


def average_path_length(n: int) -> float:
    """c(n): average path length of an unsuccessful BST search over n points."""
    if n <= 1:
        return 0.0
    return 2.0 * (math.log(n - 1) + _EULER) - 2.0 * (n - 1) / n


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "size")

    def __init__(self, size: int):
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.size = size

    @property
    def is_leaf(self) -> bool:
        return self.feature < 0


def _build(data: np.ndarray, depth: int, max_depth: int, rng: np.random.Generator) -> _Node:
    node = _Node(len(data))
    if depth >= max_depth or len(data) <= 1:
        return node
    spread = data.max(axis=0) - data.min(axis=0)
    candidates = np.flatnonzero(spread > 0)
    if candidates.size == 0:                 # every point identical on every feature
        return node
    feature = int(rng.choice(candidates))
    low = float(data[:, feature].min())
    high = float(data[:, feature].max())
    threshold = float(rng.uniform(low, high))
    goes_left = data[:, feature] < threshold
    if goes_left.all() or not goes_left.any():
        return node
    node.feature = feature
    node.threshold = threshold
    node.left = _build(data[goes_left], depth + 1, max_depth, rng)
    node.right = _build(data[~goes_left], depth + 1, max_depth, rng)
    return node


def _path_length(root: _Node, point: np.ndarray) -> float:
    node = root
    depth = 0
    while not node.is_leaf:
        node = node.left if point[node.feature] < node.threshold else node.right
        depth += 1
    return depth + average_path_length(node.size)


class IsolationForest:
    def __init__(self, n_trees: int = 100, sample_size: int = 256,
                 max_depth: int | None = None, random_state: int | None = 0):
        if n_trees < 1:
            raise ValueError("n_trees must be at least 1")
        if sample_size < 2:
            raise ValueError("sample_size must be at least 2")
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees_: list[_Node] = []
        self._normaliser = 0.0

    def fit(self, X) -> "IsolationForest":
        data = np.asarray(X, dtype=float)
        if data.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if len(data) == 0:
            raise ValueError("X must contain at least one row")
        rows = len(data)
        size = min(self.sample_size, rows)
        self._sample_size_used = size
        self._max_depth_used = self.max_depth or max(1, math.ceil(math.log2(max(size, 2))))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_trees):
            if size < rows:
                index = rng.choice(rows, size=size, replace=False)
            else:
                index = np.arange(rows)
            self.trees_.append(_build(data[index], 0, self._max_depth_used, rng))
        self._normaliser = average_path_length(size)
        return self

    def score_samples(self, X) -> np.ndarray:
        """Anomaly score per row: higher means more isolated."""
        if not self.trees_:
            raise RuntimeError("call fit before score_samples")
        data = np.asarray(X, dtype=float)
        if data.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        scores = np.empty(len(data), dtype=float)
        for row_index, point in enumerate(data):
            depth = sum(_path_length(tree, point) for tree in self.trees_) / len(self.trees_)
            if self._normaliser > 0:
                scores[row_index] = 2.0 ** (-depth / self._normaliser)
            else:
                scores[row_index] = 0.5
        return scores

    def predict(self, X, contamination: float = 0.1) -> np.ndarray:
        """1 for inliers, -1 for the `contamination` fraction with the highest scores."""
        if not 0 < contamination <= 1:
            raise ValueError("contamination must be in (0, 1]")
        scores = self.score_samples(X)
        cut = float(np.quantile(scores, 1.0 - contamination))
        return np.where(scores >= cut, -1, 1)
