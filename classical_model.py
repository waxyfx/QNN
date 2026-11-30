"""
classical_model.py — классический baseline: MLP  input → 4 tanh → 1 sigmoid.

Почему pennylane.numpy, а не PyTorch:
    pennylane.numpy = обычный NumPy + autograd (автоматические градиенты).
    QNN тоже дифференцируется через autograd, поэтому обе модели обучаются
    ОДНИМ и тем же кодом (training.py): одинаковый Adam, одинаковый loss,
    одинаковые батчи. Это делает сравнение честнее, чем «PyTorch vs PennyLane».

Все параметры хранятся в ОДНОМ плоском векторе w — так же, как у QNN
(у QNN это массив формы (depth, n_qubits, 2)). Оптимизатор работает с ними
одинаково.
"""
from pennylane import numpy as pnp
import numpy as onp


class MLP:
    name = "mlp"

    def __init__(self, n_inputs: int, n_hidden: int = 4):
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden

    # Число параметров: W1 (in*h) + b1 (h) + W2 (h) + b2 (1)
    def n_params(self) -> int:
        return self.n_inputs * self.n_hidden + self.n_hidden + self.n_hidden + 1

    def init_params(self, seed: int):
        """Инициализация Ксавье/Глоро (std = sqrt(1/fan_in)) — стандарт для tanh."""
        rng = onp.random.default_rng(seed)
        n_in, h = self.n_inputs, self.n_hidden
        W1 = rng.normal(0, onp.sqrt(1.0 / n_in), size=n_in * h)
        b1 = onp.zeros(h)
        W2 = rng.normal(0, onp.sqrt(1.0 / h), size=h)
        b2 = onp.zeros(1)
        w = onp.concatenate([W1, b1, W2, b2])
        return pnp.array(w, requires_grad=True)

    def _unpack(self, w):
        n_in, h = self.n_inputs, self.n_hidden
        i = 0
        W1 = pnp.reshape(w[i:i + n_in * h], (n_in, h)); i += n_in * h
        b1 = w[i:i + h]; i += h
        W2 = w[i:i + h]; i += h
        b2 = w[i]
        return W1, b1, W2, b2

    def forward(self, w, X):
        """X: (batch, n_inputs) -> вероятность класса 1, форма (batch,)."""
        W1, b1, W2, b2 = self._unpack(w)
        X = onp.asarray(X)      # данные — обычный массив (градиент по ним не нужен)
        hidden = pnp.tanh(X @ W1 + b1)
        logits = hidden @ W2 + b2
        return 1.0 / (1.0 + pnp.exp(-logits))   # sigmoid
