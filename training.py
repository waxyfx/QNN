"""
training.py — ONE training loop shared by both models (MLP and QNN).

If each model had its own training loop, it would be easy to make them differ
by accident (a different Adam, a different batch order). The shared loop guarantees
identical loss (BCE), optimizer (Adam), learning rate, epochs, batch size and batch order.

Adam is written out explicitly (10 lines) so that it is visible that exactly the
same update rule is applied to both models.
"""
import time

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp

import config
from metrics import accuracy, bce_loss, grad_stats


class Adam:
    def __init__(self, lr, betas=config.ADAM_BETAS, eps=config.ADAM_EPS):
        self.lr, (self.b1, self.b2), self.eps = lr, betas, eps
        self.m = self.v = None
        self.t = 0

    def step(self, w, g):
        g = onp.asarray(g)
        if self.m is None:
            self.m = onp.zeros_like(g)
            self.v = onp.zeros_like(g)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        new = onp.asarray(w) - self.lr * m_hat / (onp.sqrt(v_hat) + self.eps)
        return pnp.array(new, requires_grad=True)


def _as_input(X):
    return pnp.array(X, requires_grad=False)


def evaluate(model, w, X, y):
    p = model.forward(w, _as_input(X))
    return float(bce_loss(p, pnp.array(y, requires_grad=False))), accuracy(p, y)


def loss_and_grad(model, w, X, y):
    """Loss value and gradient dL/dw on the batch (X, y)."""
    Xb, yb = _as_input(X), pnp.array(y, requires_grad=False)
    cost = lambda ww: bce_loss(model.forward(ww, Xb), yb)
    grad_fn = qml.grad(cost)
    g = grad_fn(w)
    return float(grad_fn.forward), onp.asarray(g)


def train(model, X_train, y_train, X_test, y_test, seed,
          epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, lr=config.LEARNING_RATE):
    """Train a model. Returns (final_params, summary dict, history list)."""
    rng = onp.random.default_rng(seed + 10_000)   # mini-batch order (separate random stream)
    w = model.init_params(seed)
    opt = Adam(lr)
    n = len(X_train)

    t0 = time.perf_counter()
    # Gradient at initialization on the FULL training set — a trainability measure
    # that does not depend on the optimization trajectory.
    _, g0 = loss_and_grad(model, w, X_train, y_train)
    grad_init_mean, grad_init_std = grad_stats(g0)

    history, step_grad_means = [], []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        batch_losses, epoch_grads = [], []
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            loss, g = loss_and_grad(model, w, X_train[idx], y_train[idx])
            w = opt.step(w, g)
            gm, _ = grad_stats(g)
            batch_losses.append(loss)
            epoch_grads.append(gm)
        step_grad_means.extend(epoch_grads)
        test_loss, test_acc = evaluate(model, w, X_test, y_test)
        history.append(dict(epoch=epoch,
                            train_loss=float(onp.mean(batch_losses)),
                            test_loss=test_loss, test_accuracy=test_acc,
                            grad_mean=float(onp.mean(epoch_grads))))
    training_time = time.perf_counter() - t0

    train_loss, train_acc = evaluate(model, w, X_train, y_train)
    test_loss, test_acc = evaluate(model, w, X_test, y_test)
    summary = dict(
        accuracy=test_acc, loss=test_loss,
        train_accuracy=train_acc, train_loss=train_loss,
        # gradient_mean: mean over all training steps of mean_k |dL/dθ_k|
        # gradient_std : spread of that quantity across steps
        gradient_mean=float(onp.mean(step_grad_means)),
        gradient_std=float(onp.std(step_grad_means)),
        grad_init_mean=grad_init_mean, grad_init_std=grad_init_std,
        training_time=training_time,
        n_params=int(onp.asarray(w).size),
    )
    return onp.asarray(w), summary, history
