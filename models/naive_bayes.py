"""Gaussian Naive Bayes from scratch (log-probs for stability)."""

import numpy as np


class GaussianNaiveBayesScratch:
    def __init__(self):
        self.classes = None
        self.class_priors = None
        self.means = None
        self.variances = None
        self.epsilon = 1e-9

    def _gaussian_pdf(self, x, mean, var):
        var = var + self.epsilon
        coefficient = 1.0 / np.sqrt(2 * np.pi * var)
        exponent = -0.5 * ((x - mean) ** 2) / var
        return coefficient * np.exp(exponent)
    
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]
        self.means = np.zeros((n_classes, n_features))
        self.variances = np.zeros((n_classes, n_features))
        self.class_priors = np.zeros(n_classes)
        for i, c in enumerate(self.classes):
            X_c = X[y == c]
            self.class_priors[i] = X_c.shape[0] / X.shape[0]
            self.means[i] = np.mean(X_c, axis=0)
            self.variances[i] = np.var(X_c, axis=0)
        return self

    def predict_proba(self, X):
        if self.classes is None or self.means is None:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        
        log_probs = np.zeros((n_samples, n_classes))
        for i, c in enumerate(self.classes):
            log_prior = np.log(self.class_priors[i] + self.epsilon)
            log_likelihood = np.sum(
                np.log(self._gaussian_pdf(X, self.means[i], self.variances[i]) + self.epsilon),
                axis=1
            )
            log_probs[:, i] = log_prior + log_likelihood
        log_probs_max = np.max(log_probs, axis=1, keepdims=True)
        log_probs_shifted = log_probs - log_probs_max
        exp_log_probs = np.exp(log_probs_shifted)
        probabilities = exp_log_probs / np.sum(exp_log_probs, axis=1, keepdims=True)
        if n_classes == 2:
            class_1_idx = np.where(self.classes == 1)[0]
            if len(class_1_idx) > 0:
                return probabilities[:, class_1_idx[0]]
            else:
                return probabilities[:, 1]
        else:
            return probabilities

    def predict(self, X):
        if self.classes is None or self.means is None:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        
        # Calculate log-probabilities
        log_probs = np.zeros((n_samples, n_classes))
        
        for i, c in enumerate(self.classes):
            log_prior = np.log(self.class_priors[i] + self.epsilon)
            log_likelihood = np.sum(
                np.log(self._gaussian_pdf(X, self.means[i], self.variances[i]) + self.epsilon),
                axis=1
            )
            log_probs[:, i] = log_prior + log_likelihood
        predicted_indices = np.argmax(log_probs, axis=1)
        predictions = self.classes[predicted_indices]
        
        return predictions
