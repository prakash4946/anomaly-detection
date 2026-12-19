"""Isolation forest implemented from scratch (Liu, Ting & Zhou, 2008).

Idea: anomalies are few and different, so random recursive partitioning
isolates them in fewer splits than normal points.  Each isolation tree
is built on a subsample by repeatedly picking a random feature and a
random split value in its observed range.  The anomaly score of a point
is  s(x) = 2 ** (-E[h(x)] / c(psi)),  where h(x) is the path length to
its leaf, E[.] averages over trees, psi is the subsample size, and
c(psi) is the expected path length of an unsuccessful search in a
binary search tree (the normalising constant from the paper).
Scores near 1 are anomalous; scores around 0.5 are unremarkable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def average_path_length_c(n: int) -> float:
    """c(n) = 2*H(n-1) - 2*(n-1)/n, H = harmonic number."""
    if n <= 1:
        return 0.0
    harmonic = math.log(n - 1) + 0.5772156649  # Euler-Mascheroni approx
    return 2.0 * harmonic - 2.0 * (n - 1) / n


@dataclass
class _Node:
    size: int                       # training points reaching this node
    feature: int = -1               # -1 => leaf
    split: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature < 0


class IsolationTree:
    def __init__(self, max_depth: int, rng: np.random.Generator) -> None:
        self.max_depth = max_depth
        self.rng = rng
        self.root: _Node | None = None

    def fit(self, X: np.ndarray) -> "IsolationTree":
        self.root = self._build(X, depth=0)
        return self

    def _build(self, X: np.ndarray, depth: int) -> _Node:
        node = _Node(size=len(X))
        if len(X) <= 1 or depth >= self.max_depth:
            return node
        feature = int(self.rng.integers(0, X.shape[1]))
        lo, hi = float(X[:, feature].min()), float(X[:, feature].max())
        if lo == hi:
            return node
        split = float(self.rng.uniform(lo, hi))
        left_mask = X[:, feature] < split
        if left_mask.all() or not left_mask.any():
            return node
        node.feature, node.split = feature, split
        node.left = self._build(X[left_mask], depth + 1)
        node.right = self._build(X[~left_mask], depth + 1)
        return node

    def path_length(self, x: np.ndarray) -> float:
        """Edges traversed plus c(leaf size) correction for early stops."""
        node, depth = self.root, 0
        assert node is not None
        while not node.is_leaf:
            node = node.left if x[node.feature] < node.split else node.right  # type: ignore[assignment]
            depth += 1
        return depth + average_path_length_c(node.size)


class IsolationForest:
    def __init__(
        self, n_trees: int = 200, subsample_size: int = 256, seed: int = 0
    ) -> None:
        self.n_trees = n_trees
        self.subsample_size = subsample_size
        self.rng = np.random.default_rng(seed)
        self.trees: list[IsolationTree] = []
        self._c_psi = average_path_length_c(subsample_size)

    def fit(self, X: np.ndarray) -> "IsolationForest":
        X = np.asarray(X, dtype=float)
        psi = min(self.subsample_size, len(X))
        self._c_psi = average_path_length_c(psi)
        max_depth = int(math.ceil(math.log2(max(psi, 2))))
        self.trees = []
        for _ in range(self.n_trees):
            idx = self.rng.choice(len(X), size=psi, replace=False)
            tree = IsolationTree(max_depth, self.rng).fit(X[idx])
            self.trees.append(tree)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Anomaly scores in (0, 1]; higher means more anomalous."""
        X = np.asarray(X, dtype=float)
        avg_path = np.zeros(len(X))
        for tree in self.trees:
            avg_path += np.array([tree.path_length(x) for x in X])
        avg_path /= len(self.trees)
        return 2.0 ** (-avg_path / self._c_psi)

    def predict(self, X: np.ndarray, threshold: float) -> np.ndarray:
        return (self.score_samples(X) >= threshold).astype(int)
