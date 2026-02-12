"""Data loading and train/test split for heart dataset."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_heart_dataset(csv_path="data/heart.csv"):
    """Load heart CSV; last column is target."""
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return X, y


def prepare_train_test_data(csv_path="data/heart.csv", test_size=0.2, random_state=42):
    """Load heart data and split train/test (stratified)."""
    X, y = load_heart_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def save_train_test_data(X_train, y_train, X_test, y_test, data_dir="data"):
    """Save train/test arrays as .npy files."""
    import os
    os.makedirs(data_dir, exist_ok=True)
    np.save(os.path.join(data_dir, "X_train.npy"), X_train)
    np.save(os.path.join(data_dir, "y_train.npy"), y_train)
    np.save(os.path.join(data_dir, "X_test.npy"), X_test)
    np.save(os.path.join(data_dir, "y_test.npy"), y_test)
    
    print(f"Data saved successfully to {data_dir}/")
    print(f"   - X_train.npy: shape {X_train.shape}")
    print(f"   - y_train.npy: shape {y_train.shape}")
    print(f"   - X_test.npy: shape {X_test.shape}")
    print(f"   - y_test.npy: shape {y_test.shape}")
