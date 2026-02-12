"""Decision Tree from scratch."""

import numpy as np
from collections import Counter


class Node:
    """Tree node (internal or leaf)."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, class_counts=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.class_counts = class_counts  # leaf: np.bincount(y) for predict_proba


class DecisionTreeScratch:
    """Decision tree classifier using Gini impurity."""

    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.root = None

    def _gini(self, y):
        """Gini impurity for labels."""
        if len(y) == 0:
            return 0
        counts = Counter(y)
        n_samples = len(y)
        gini = 1.0
        for count in counts.values():
            proportion = count / n_samples
            gini -= proportion ** 2
        return gini

    def _best_split(self, X, y):
        """Best (feature, threshold) by weighted Gini."""
        n_samples, n_features = X.shape
        if len(np.unique(y)) == 1:
            return None, None
        best_gini = float('inf')
        best_feature = None
        best_threshold = None
        for feature_idx in range(n_features):
            feature_values = X[:, feature_idx]
            unique_values = np.unique(feature_values)
            for threshold in unique_values:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                left_gini = self._gini(y[left_mask])
                right_gini = self._gini(y[right_mask])
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                n_total = n_samples
                weighted_gini = (n_left / n_total) * left_gini + (n_right / n_total) * right_gini
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_idx
                    best_threshold = threshold
        return best_feature, best_threshold

    def _build_tree(self, X, y, depth=0):
        """Build tree recursively; leaves get class_counts for predict_proba."""
        n_samples = len(y)
        if depth >= self.max_depth or len(np.unique(y)) == 1 or n_samples == 0:
            if n_samples == 0:
                return None
            counts = np.bincount(y.astype(np.int64))
            return Node(value=np.argmax(counts), class_counts=counts)
        best_feature, best_threshold = self._best_split(X, y)
        if best_feature is None:
            counts = np.bincount(y.astype(np.int64))
            return Node(value=np.argmax(counts), class_counts=counts)
        feature_values = X[:, best_feature]
        left_mask = feature_values <= best_threshold
        right_mask = ~left_mask
        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_node = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return Node(
            feature=best_feature,
            threshold=best_threshold,
            left=left_node,
            right=right_node
        )

    def _predict_one(self, x, node):
        """Predict one sample by traversing to leaf."""
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

    def _traverse_tree(self, x, node):
        """Return leaf node for sample (for predict_proba)."""
        if node is None:
            return None
        if node.value is not None:
            return node
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.root = self._build_tree(X, y, depth=0)
        return self

    def predict(self, X):
        if self.root is None:
            raise ValueError("Model must be fitted before making predictions.")
        X = np.array(X)
        predictions = []
        for sample in X:
            pred = self._predict_one(sample, self.root)
            predictions.append(pred)
        return np.array(predictions)

    def predict_proba(self, X):
        """P(class=1) from leaf class distribution: counts[1]/total."""
        if self.root is None:
            raise ValueError("Model must be fitted before making predictions.")
        X = np.array(X)
        probs = []
        for sample in X:
            leaf = self._traverse_tree(sample, self.root)
            if leaf is None:
                probs.append(0.5)
                continue
            if leaf.class_counts is not None:
                counts = np.asarray(leaf.class_counts)
                total = counts.sum()
                if total == 0:
                    probs.append(0.5)
                elif len(counts) > 1:
                    probs.append(float(counts[1]) / total)
                else:
                    probs.append(0.0)
            else:
                probs.append(1.0 if leaf.value == 1 else 0.0)
        return np.array(probs, dtype=np.float64)
