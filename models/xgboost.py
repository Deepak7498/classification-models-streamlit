"""XGBoost-style gradient boosting from scratch (decision stumps)."""

import numpy as np


class XGBoostScratch:
    def __init__(self, n_estimators=20, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.initial_prediction = None
        self.stumps = []

    def _compute_residuals(self, y_true, y_pred):
        probabilities = 1 / (1 + np.exp(-np.clip(y_pred, -500, 500)))
        return y_true - probabilities

    def _train_stump(self, X, residuals):
        n_samples, n_features = X.shape
        best_feature, best_threshold = 0, 0.0
        best_loss = float('inf')
        best_left_value, best_right_value = 0.0, 0.0
        for feature_idx in range(n_features):
            feature_values = X[:, feature_idx]
            unique_values = np.unique(feature_values)
            for threshold in unique_values:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                left_value = np.mean(residuals[left_mask]) if np.sum(left_mask) > 0 else 0.0
                right_value = np.mean(residuals[right_mask]) if np.sum(right_mask) > 0 else 0.0
                predictions = np.where(left_mask, left_value, right_value)
                loss = np.mean((residuals - predictions) ** 2)
                if loss < best_loss:
                    best_loss = loss
                    best_feature = feature_idx
                    best_threshold = threshold
                    best_left_value = left_value
                    best_right_value = right_value
        return {
            'feature': best_feature,
            'threshold': best_threshold,
            'left_value': best_left_value,
            'right_value': best_right_value
        }

    def _stump_predict(self, X, feature, threshold, left_value, right_value):
        feature_values = X[:, feature]
        return np.where(feature_values <= threshold, left_value, right_value)

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        mean_label = np.mean(y)
        if mean_label == 0:
            mean_label = 1e-10
        elif mean_label == 1:
            mean_label = 1 - 1e-10
        self.initial_prediction = np.log(mean_label / (1 - mean_label))
        predictions = np.full(y.shape, self.initial_prediction)
        self.stumps = []
        for i in range(self.n_estimators):
            residuals = self._compute_residuals(y, predictions)
            stump = self._train_stump(X, residuals)
            self.stumps.append(stump)
            stump_predictions = self._stump_predict(
                X, stump['feature'], stump['threshold'],
                stump['left_value'], stump['right_value']
            )
            predictions += self.learning_rate * stump_predictions
        return self

    def predict_proba(self, X):
        if self.initial_prediction is None or len(self.stumps) == 0:
            raise ValueError("Model must be fitted before making predictions.")
        X = np.array(X)
        n_samples = X.shape[0]
        predictions = np.full(n_samples, self.initial_prediction)
        for stump in self.stumps:
            stump_predictions = self._stump_predict(
                X, stump['feature'], stump['threshold'],
                stump['left_value'], stump['right_value']
            )
            predictions += self.learning_rate * stump_predictions
        return 1 / (1 + np.exp(-np.clip(predictions, -500, 500)))

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)
