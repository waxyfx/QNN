"""
quantum_model.py — Variational Quantum Classifier (QNN) на PennyLane.

Схема (n кубитов, L слоёв):

    |0>^n
      │  RY(x_i) на кубите i                 ← кодирование данных (angle encoding)
      │  ┌───────────── слой l = 1..L ─────────────┐
      │  │ RY(θ[l,i,0]) RZ(θ[l,i,1]) на каждом i     │ ← обучаемые повороты
      │  │ CNOT(i → i+1 mod n)  (кольцо)            │ ← запутывание
      │  │ DepolarizingChannel(p) на каждом кубите   │ ← шум (только если p > 0)
      │  └──────────────────────────────────────────┘
      ▼
    <Z_0>  (local cost)   или   <Z_0 Z_1 … Z_{n-1}>  (global cost, только для barren plateau)
    p(y=1) = (1 + <Z>) / 2

Число обучаемых параметров = n_qubits × depth × 2.
Особый случай n=2: «кольцо» CNOT(0→1), CNOT(1→0) — это два разных гейта, оба оставлены.

Модель шума (математическая, не модель конкретного процессора):
    после каждого слоя на КАЖДЫЙ кубит действует деполяризующий канал
        ρ → (1 − p) ρ + p/3 (XρX + YρY + ZρZ),
    т.е. p — вероятность того, что на кубите после слоя произошла одна из
    трёх Паули-ошибок. Шум размещён «послойно», а не после каждого гейта;
    гейт кодирования RY(x) и измерение считаются идеальными.

Симуляторы:
    p == 0 → default.qubit (вектор состояния, 2^n амплитуд)
    p >  0 → default.mixed (матрица плотности, 4^n элементов) — шум неунитарен,
             поэтому вектор состояния его описать не может.
    use_mixed=True заставляет использовать default.mixed и при p = 0 (нужно,
    чтобы в Experiment C/D время обучения сравнивалось на одном симуляторе).
Ожидания считаются аналитически (shots=None): шума конечного числа измерений нет.
"""
import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp


class QNN:
    name = "qnn"

    def __init__(self, n_qubits: int, depth: int, noise: float = 0.0,
                 cost: str = "local", use_mixed: bool = False):
        assert cost in ("local", "global")
        self.n_qubits = n_qubits
        self.depth = depth
        self.noise = float(noise)
        self.cost = cost
        self.device_name = "default.mixed" if (noise > 0 or use_mixed) else "default.qubit"
        dev = qml.device(self.device_name, wires=n_qubits)
        # backprop: градиент через autograd по всей симуляции (точный, без shot noise)
        self._circuit = qml.QNode(self._circuit_fn, dev, interface="autograd",
                                  diff_method="backprop")

    def n_params(self) -> int:
        return self.n_qubits * self.depth * 2

    def param_shape(self):
        return (self.depth, self.n_qubits, 2)

    def init_params(self, seed: int):
        """Равномерно в [0, 2π) — стандартная инициализация в литературе по barren plateau."""
        rng = onp.random.default_rng(seed)
        return pnp.array(rng.uniform(0, 2 * onp.pi, size=self.param_shape()),
                         requires_grad=True)

    def _circuit_fn(self, X, w):
        n = self.n_qubits
        # X имеет форму (batch, n): PennyLane выполняет схему сразу для всего
        # батча (parameter broadcasting) — математически это то же самое, что цикл.
        for i in range(n):
            qml.RY(X[:, i], wires=i)
        for l in range(self.depth):
            for i in range(n):
                qml.RY(w[l, i, 0], wires=i)
                qml.RZ(w[l, i, 1], wires=i)
            for i in range(n):
                qml.CNOT(wires=[i, (i + 1) % n])
            if self.noise > 0:
                for i in range(n):
                    qml.DepolarizingChannel(self.noise, wires=i)
        if self.cost == "local":
            return qml.expval(qml.PauliZ(0))
        obs = qml.PauliZ(0)
        for i in range(1, n):
            obs = obs @ qml.PauliZ(i)
        return qml.expval(obs)

    def expval(self, w, X):
        """<Z> для батча X формы (batch, n) → форма (batch,)."""
        return self._circuit(X, w)

    def forward(self, w, X):
        """Вероятность класса 1, форма (batch,)."""
        return (1.0 + self.expval(w, X)) / 2.0
