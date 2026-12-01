"""
quantum_model.py — Variational Quantum Classifier (QNN) in PennyLane.

Circuit (n qubits, L layers):

    |0>^n
      │  RY(x_i) on qubit i                   ← data encoding (angle encoding)
      │  ┌──────────── layer l = 1..L ─────────────┐
      │  │ RY(θ[l,i,0]) RZ(θ[l,i,1]) on every i     │ ← trainable rotations
      │  │ CNOT(i → i+1 mod n)  (ring)              │ ← entanglement
      │  │ DepolarizingChannel(p) on every qubit    │ ← noise (only if p > 0)
      │  └──────────────────────────────────────────┘
      ▼
    <Z_0>  (local cost)   or   <Z_0 Z_1 … Z_{n-1}>  (global cost, barren-plateau study only)
    p(y=1) = (1 + <Z>) / 2

Number of trainable parameters = n_qubits × depth × 2.
Special case n = 2: the "ring" CNOT(0→1), CNOT(1→0) consists of two distinct gates; both are kept.

Noise model (a mathematical model, not a model of a particular processor):
    after every layer a depolarizing channel acts on EVERY qubit,
        ρ → (1 − p) ρ + p/3 (XρX + YρY + ZρZ),
    i.e. p is the probability that one of the three Pauli errors occurred on a
    qubit after the layer. Noise is applied per layer, not after every gate;
    the encoding gates RY(x) and the measurement are noiseless.

Simulators:
    p == 0 → default.qubit (state vector, 2^n amplitudes)
    p >  0 → default.mixed (density matrix, 4^n entries) — the noise is
             non-unitary, so a state vector cannot represent it.
    use_mixed=True forces default.mixed even at p = 0 (so that training times in
    experiments C/D are compared on the same simulator).
Expectation values are exact (shots=None): there is no finite-sampling (shot) noise.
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
        # backprop: exact gradient via autograd through the whole simulation (no shot noise)
        self._circuit = qml.QNode(self._circuit_fn, dev, interface="autograd",
                                  diff_method="backprop")

    def n_params(self) -> int:
        return self.n_qubits * self.depth * 2

    def param_shape(self):
        return (self.depth, self.n_qubits, 2)

    def init_params(self, seed: int):
        """Uniform in [0, 2π) — the standard initialization in the barren-plateau literature."""
        rng = onp.random.default_rng(seed)
        return pnp.array(rng.uniform(0, 2 * onp.pi, size=self.param_shape()),
                         requires_grad=True)

    def _circuit_fn(self, X, w):
        n = self.n_qubits
        # X has shape (batch, n): PennyLane evaluates the circuit for the whole batch at
        # once (parameter broadcasting) — mathematically identical to a loop over samples.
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
        """<Z> for a batch X of shape (batch, n) → shape (batch,)."""
        return self._circuit(X, w)

    def forward(self, w, X):
        """Probability of class 1, shape (batch,)."""
        return (1.0 + self.expval(w, X)) / 2.0
