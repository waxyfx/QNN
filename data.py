"""
data.py — dataset loading and preprocessing.

Pipeline:  raw 30 features
           → stratified train/test split
           → StandardScaler   (zero mean, unit variance)
           → PCA              (compress to n_features = number of qubits)
           → MinMaxScaler     (map to [0, π], used as rotation angles)

IMPORTANT: every transformation is fitted on the TRAINING set only.
Fitting on all data would leak test-set information into the model
(data leakage) and inflate test accuracy.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import config


def load_dataset(n_features: int, seed: int):
    """Return X_train, X_test, y_train, y_test.

    n_features — number of PCA components kept (= number of qubits).
    seed       — controls the train/test split.
    """
    X, y = load_breast_cancer(return_X_y=True)   # X: (569, 30), y: 0/1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=seed,
        stratify=y,          # same class proportions in train and test
    )

    # 1) standardization
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    # 2) PCA: 30 features -> n_features
    pca = PCA(n_components=n_features, random_state=seed).fit(X_train)
    X_train = pca.transform(X_train)
    X_test = pca.transform(X_test)

    # 3) scale to [0, π]; the values are used as RY(x) rotation angles
    angle_scaler = MinMaxScaler(feature_range=(0, np.pi)).fit(X_train)
    X_train = angle_scaler.transform(X_train)
    X_test = np.clip(angle_scaler.transform(X_test), 0, np.pi)

    return X_train, X_test, y_train.astype(float), y_test.astype(float)


def majority_baseline_accuracy(y_train, y_test) -> float:
    """Accuracy of a 'model' that always predicts the most frequent training class.

    A model with accuracy close to this value has learned nothing.
    """
    majority = 1.0 if y_train.mean() >= 0.5 else 0.0
    return float((y_test == majority).mean())


if __name__ == "__main__":
    # Quick self-check: python data.py
    for n in config.QUBIT_GRID:
        Xtr, Xte, ytr, yte = load_dataset(n_features=n, seed=0)
        print(f"n_features={n}: train {Xtr.shape}, test {Xte.shape}, "
              f"range [{Xtr.min():.2f}, {Xtr.max():.2f}], "
              f"class-1 share: train {ytr.mean():.3f}, test {yte.mean():.3f}")
