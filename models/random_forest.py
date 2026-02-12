"""Random Forest from scratch (bootstrap + feature subsample + DecisionTreeScratch)."""

import numpy as np
from collections import Counter
from .decision_tree import DecisionTreeScratch


class RandomForestScratch:
    def __init__(self, n_trees=15, max_depth=5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []
        self.feature_indices_per_tree = []
        self.n_features = None
    
    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]
    
    def _feature_subsample(self, n_features):
        n_selected = max(1, int(np.sqrt(n_features)))
        selected_indices = np.random.choice(n_features, size=n_selected, replace=False)
        return np.sort(selected_indices)
    
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.n_features = X.shape[1]
        self.trees = []
        self.feature_indices_per_tree = []
        for i in range(self.n_trees):
            X_bootstrap, y_bootstrap = self._bootstrap_sample(X, y)
            feature_indices = self._feature_subsample(self.n_features)
            X_bootstrap_subset = X_bootstrap[:, feature_indices]
            tree = DecisionTreeScratch(max_depth=self.max_depth)
            tree.fit(X_bootstrap_subset, y_bootstrap)
            self.trees.append(tree)
            self.feature_indices_per_tree.append(feature_indices)
        return self

    def predict(self, X):
        if len(self.trees) == 0:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        n_samples = X.shape[0]
        all_predictions = []
        for tree, feature_indices in zip(self.trees, self.feature_indices_per_tree):
            X_subset = X[:, feature_indices]
            all_predictions.append(tree.predict(X_subset))
        all_predictions = np.array(all_predictions)
        final_predictions = []
        for i in range(n_samples):
            sample_predictions = all_predictions[:, i]
            most_common = Counter(sample_predictions).most_common(1)[0][0]
            final_predictions.append(most_common)
        
        return np.array(final_predictions)
    
    def predict_proba(self, X):
        if len(self.trees) == 0:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        n_samples = X.shape[0]
        all_tree_probs = []
        for tree, feature_indices in zip(self.trees, self.feature_indices_per_tree):
            X_subset = X[:, feature_indices]
            if hasattr(tree, 'predict_proba'):
                try:
                    tree_probs = tree.predict_proba(X_subset)
                    if tree_probs.ndim == 1:
                        tree_probs = np.column_stack([1 - tree_probs, tree_probs])
                    all_tree_probs.append(tree_probs)
                except Exception:
                    tree_preds = tree.predict(X_subset)
                    tree_probs = np.zeros((n_samples, 2))
                    tree_probs[tree_preds == 0, 0] = 1.0
                    tree_probs[tree_preds == 1, 1] = 1.0
                    all_tree_probs.append(tree_probs)
            else:
                tree_preds = tree.predict(X_subset)
                tree_probs = np.zeros((n_samples, 2))
                tree_probs[tree_preds == 0, 0] = 1.0
                tree_probs[tree_preds == 1, 1] = 1.0
                all_tree_probs.append(tree_probs)
        averaged_probs = np.mean(all_tree_probs, axis=0)
        
        return averaged_probs
