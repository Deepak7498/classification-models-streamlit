"""K-Nearest Neighbors from scratch."""

import numpy as np
from collections import Counter


class KNNScratch:
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self

    def predict(self, X):
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model must be fitted before making predictions.")
        X = np.array(X)
        predictions = []
        for sample in X:
            distances = [self._euclidean_distance(sample, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = self.y_train[k_indices]
            most_common = Counter(k_nearest_labels).most_common(1)[0][0]
            predictions.append(most_common)
        return np.array(predictions)

    def predict_proba(self, X):
        """Proportion of k neighbors in each class."""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model must be fitted before making predictions.")
        X = np.array(X)
        n_samples = X.shape[0]
        classes = np.unique(self.y_train)
        n_classes = len(classes)
        probabilities = np.zeros((n_samples, n_classes))
        for i, sample in enumerate(X):
            distances = [self._euclidean_distance(sample, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = self.y_train[k_indices]
            for j, class_label in enumerate(classes):
                probabilities[i, j] = np.sum(k_nearest_labels == class_label) / self.k
        return probabilities
