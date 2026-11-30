"""
data.py — загрузка и подготовка датасета.

Pipeline:  сырые 30 признаков
           → train/test split (стратифицированный)
           → StandardScaler   (среднее 0, дисперсия 1)
           → PCA              (сжимаем до n_features = числу кубитов)
           → MinMaxScaler     (переводим в диапазон [0, π] — это углы поворота)

ВАЖНО: все преобразования обучаются (fit) ТОЛЬКО на train.
Если делать fit на всех данных, информация из теста «утечёт» в модель
(data leakage), и accuracy на тесте окажется завышенной.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import config


def load_dataset(n_features: int, seed: int):
    """Возвращает X_train, X_test, y_train, y_test.

    n_features — сколько признаков оставить после PCA (= число кубитов).
    seed       — определяет, как данные делятся на train/test.
    """
    X, y = load_breast_cancer(return_X_y=True)   # X: (569, 30), y: 0/1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=seed,
        stratify=y,          # одинаковая доля классов в train и test
    )

    # 1) стандартизация
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    # 2) PCA: 30 признаков -> n_features
    pca = PCA(n_components=n_features, random_state=seed).fit(X_train)
    X_train = pca.transform(X_train)
    X_test = pca.transform(X_test)

    # 3) масштабируем в [0, π] — будем использовать как углы RY(x)
    angle_scaler = MinMaxScaler(feature_range=(0, np.pi)).fit(X_train)
    X_train = angle_scaler.transform(X_train)
    X_test = np.clip(angle_scaler.transform(X_test), 0, np.pi)

    return X_train, X_test, y_train.astype(float), y_test.astype(float)


def majority_baseline_accuracy(y_train, y_test) -> float:
    """Accuracy «модели», которая всегда предсказывает самый частый класс train.

    Любая модель с accuracy около этого значения ничему не научилась.
    """
    majority = 1.0 if y_train.mean() >= 0.5 else 0.0
    return float((y_test == majority).mean())


if __name__ == "__main__":
    # Быстрая самопроверка: python data.py
    for n in config.QUBIT_GRID:
        Xtr, Xte, ytr, yte = load_dataset(n_features=n, seed=0)
        print(f"n_features={n}: train {Xtr.shape}, test {Xte.shape}, "
              f"range [{Xtr.min():.2f}, {Xtr.max():.2f}], "
              f"доля класса 1: train {ytr.mean():.3f}, test {yte.mean():.3f}")
