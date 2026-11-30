"""
config.py — все параметры эксперимента в одном месте.

Зачем отдельный файл: если параметры разбросаны по коду, невозможно
точно сказать, с какими настройками получен результат. Здесь — единственный
источник правды; снимок этих значений сохраняется в results/environment.json.
"""
from pathlib import Path

# ---------- Пути ----------
PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
PARAMS_DIR = RESULTS_DIR / "params"          # обученные параметры (для robustness-теста)

# ---------- Воспроизводимость ----------
# seed управляет ОДНОВРЕМЕННО: разбиением train/test, инициализацией весов,
# порядком мини-батчей. Для данного seed QNN и MLP видят одинаковые данные.
SEEDS = [0, 1, 2, 3, 4]

# ---------- Данные ----------
TEST_SIZE = 0.2                  # 20% данных — тест, 80% — обучение

# ---------- Базовая (опорная) конфигурация ----------
BASE_QUBITS = 4
BASE_DEPTH = 3
BASE_NOISE = 0.0

# ---------- Сетки экспериментов ----------
DEPTH_GRID = [1, 2, 3, 4, 6, 8]                              # Experiment B
NOISE_GRID = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]     # Experiment C
NOISE_DEPTH_NOISE_GRID = [0.0, 0.001, 0.005, 0.01, 0.02]     # Experiment D
QUBIT_GRID = [2, 4, 6, 8]                                    # Experiment E (без шума)
CLASSICAL_FEATURE_GRID = [2, 4, 6, 8]                        # Experiment A

# ---------- Barren plateau (без обучения) ----------
BP_QUBITS = [2, 4, 6, 8]
BP_DEPTHS = [1, 2, 4, 8, 12, 16, 20]
BP_SAMPLES = 200                 # случайных наборов параметров на конфигурацию
BP_COSTS = ["local", "global"]   # <Z_0>  vs  <Z_0 Z_1 ... Z_{n-1}>

# Градиенты при шуме без обучения (4 кубита, default.mixed)
BPN_QUBITS = 4
BPN_DEPTHS = [1, 2, 4, 8, 12, 16, 20]
BPN_NOISE = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
BPN_SAMPLES = 100

# ---------- Устойчивость к шуму во ВХОДНЫХ данных (одинаково для QNN и MLP) ----------
INPUT_NOISE_SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]   # std гауссова шума, радианы
INPUT_NOISE_REPEATS = 20                               # повторов шума на каждый sigma

# ---------- Обучение (одинаково для QNN и классической сети) ----------
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.05
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8

# ---------- Модели ----------
MLP_HIDDEN = 4

# ---------- Вычисления ----------
N_WORKERS = 6        # = числу физических ядер (Ryzen 5 5600H: 6 ядер / 12 потоков)
