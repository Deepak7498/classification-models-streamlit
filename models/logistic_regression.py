"""Logistic Regression from scratch (gradient descent + L2)."""

import numpy as np


class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, epochs=1000, lambda_reg=0.0):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.lambda_reg = lambda_reg
        self.weights = None
        self.bias = None
    
    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y).reshape(-1, 1)
        n_samples, n_features = X.shape
        self.weights = np.zeros((n_features, 1))
        self.bias = 0.0
        for epoch in range(self.epochs):
            z = np.dot(X, self.weights) + self.bias
            predictions = self._sigmoid(z)
            dw = (1 / n_samples) * np.dot(X.T, (predictions - y))
            db = (1 / n_samples) * np.sum(predictions - y)
            if self.lambda_reg > 0:
                dw += (self.lambda_reg / n_samples) * self.weights
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
        return self

    def predict_proba(self, X):
        if self.weights is None or self.bias is None:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        z = np.dot(X, self.weights) + self.bias
        probabilities = self._sigmoid(z)
        
        return probabilities.flatten()
    
    def predict(self, X):
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)
