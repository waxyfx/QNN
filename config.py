"""
config.py — every experimental parameter in one place.

Keeping the parameters in a single module makes it unambiguous which settings
produced a result; a snapshot of these values is written to results/environment.json.
"""
from pathlib import Path

# ---------- Paths ----------
PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
PARAMS_DIR = RESULTS_DIR / "params"          # trained parameters (used by the robustness test)

# ---------- Reproducibility ----------
# A seed fixes, at the same time, the train/test split, the parameter initialization
# and the mini-batch order. For a given seed the QNN and the MLP see identical data.
SEEDS = [0, 1, 2, 3, 4]

# ---------- Data ----------
TEST_SIZE = 0.2                  # 20 % test, 80 % training

# ---------- Reference configuration ----------
BASE_QUBITS = 4
BASE_DEPTH = 3
BASE_NOISE = 0.0

# ---------- Experiment grids ----------
DEPTH_GRID = [1, 2, 3, 4, 6, 8]                              # Experiment B
NOISE_GRID = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]     # Experiment C
NOISE_DEPTH_NOISE_GRID = [0.0, 0.001, 0.005, 0.01, 0.02]     # Experiment D
QUBIT_GRID = [2, 4, 6, 8]                                    # Experiment E (noiseless)
CLASSICAL_FEATURE_GRID = [2, 4, 6, 8]                        # Experiment A

# ---------- Barren plateau (no training) ----------
BP_QUBITS = [2, 4, 6, 8]
BP_DEPTHS = [1, 2, 4, 8, 12, 16, 20]
BP_SAMPLES = 200                 # random parameter sets per configuration
BP_COSTS = ["local", "global"]   # <Z_0>  vs  <Z_0 Z_1 ... Z_{n-1}>

# Gradients under noise, no training (4 qubits, default.mixed)
BPN_QUBITS = 4
BPN_DEPTHS = [1, 2, 4, 8, 12, 16, 20]
BPN_NOISE = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
BPN_SAMPLES = 100

# ---------- Robustness to noise on the INPUTS (identical for QNN and MLP) ----------
INPUT_NOISE_SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]   # std of Gaussian noise, radians
INPUT_NOISE_REPEATS = 20                               # noise draws per sigma

# ---------- Training (identical for the QNN and the classical network) ----------
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.05
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8

# ---------- Models ----------
MLP_HIDDEN = 4

# ---------- Compute ----------
N_WORKERS = 6        # = number of physical cores used for the reported runs (Ryzen 5 5600H: 6 cores / 12 threads)
