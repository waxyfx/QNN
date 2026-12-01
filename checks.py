"""
checks.py — automated validation checks, quick smoke test and audit of the results.

Run before expensive experiments (python main.py --experiment smoke).
If any check fails, the expensive experiments are not started.
(A separate module because the checks belong to no single model and must run
independently; tests/test_checks.py exposes the same checks to pytest.)
"""
import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp

import config
from classical_model import MLP
from data import load_dataset, majority_baseline_accuracy
from quantum_model import QNN
from training import loss_and_grad, train


def check(cond, msg):
    if not cond:
        raise AssertionError("FAILED: " + msg)
    print("  ok:", msg)


def check_data():
    print("[data]")
    for n in config.QUBIT_GRID:
        Xtr, Xte, ytr, yte = load_dataset(n, seed=0)
        check(Xtr.shape == (455, n) and Xte.shape == (114, n), f"shapes n={n}: {Xtr.shape}, {Xte.shape}")
        check(onp.isfinite(Xtr).all() and onp.isfinite(Xte).all(), f"no NaN/Inf n={n}")
        # MinMaxScaler fitted on train only ⇒ train min = 0 and max = π exactly
        check(onp.allclose(Xtr.min(0), 0) and onp.allclose(Xtr.max(0), onp.pi),
              f"train exactly spans [0, π] (scaler fit on train only) n={n}")
        check(Xte.min() >= 0 and Xte.max() <= onp.pi, f"test clipped to [0, π] n={n}")
    a = load_dataset(4, seed=3)
    b = load_dataset(4, seed=3)
    check(all(onp.array_equal(u, v) for u, v in zip(a, b)), "data deterministic for same seed")
    c = load_dataset(4, seed=4)
    check(not onp.array_equal(a[0], c[0]), "different seed -> different split")
    Xtr, Xte, ytr, yte = load_dataset(4, seed=0)
    check(abs(majority_baseline_accuracy(ytr, yte) - 0.6316) < 1e-3, "majority baseline = 63.2%")


def check_model(model, n_inputs, expected_params, label):
    w = model.init_params(0)
    check(onp.asarray(w).size == expected_params == model.n_params(),
          f"{label}: n_params = {expected_params}")
    Xtr, _, ytr, _ = load_dataset(n_inputs, seed=0)
    X = pnp.array(Xtr[:32], requires_grad=False)
    p = onp.asarray(model.forward(w, X))
    check(p.shape == (32,), f"{label}: output shape (32,)")
    check(((p >= 0) & (p <= 1)).all(), f"{label}: probabilities in [0, 1]")
    loss, g = loss_and_grad(model, w, Xtr[:32], ytr[:32])
    check(onp.isfinite(loss), f"{label}: loss finite ({loss:.4f})")
    check(g.shape == onp.asarray(w).shape and onp.isfinite(g).all(), f"{label}: gradient shape & finite")


def check_models():
    print("[models]")
    check_model(MLP(4, 4), 4, 25, "MLP 4-4-1")
    for n, d in [(2, 1), (4, 3), (6, 2), (8, 1)]:
        check_model(QNN(n, d), n, n * d * 2, f"QNN n={n} d={d}")
    check_model(QNN(4, 2, noise=0.01), 4, 16, "QNN n=4 d=2 p=0.01 (mixed)")


def check_simulators():
    print("[simulators]")
    # default.qubit and default.mixed must agree at p = 0
    Xtr, _, ytr, _ = load_dataset(4, seed=0)
    q, m = QNN(4, 3), QNN(4, 3, use_mixed=True)
    check(q.device_name == "default.qubit" and m.device_name == "default.mixed", "device selection")
    w = q.init_params(1)
    X = pnp.array(Xtr[:16], requires_grad=False)
    diff = onp.max(onp.abs(onp.asarray(q.expval(w, X)) - onp.asarray(m.expval(w, X))))
    check(diff < 1e-10, f"default.qubit == default.mixed at p=0 (max diff {diff:.1e})")
    _, gq = loss_and_grad(q, w, Xtr[:16], ytr[:16])
    _, gm = loss_and_grad(m, w, Xtr[:16], ytr[:16])
    check(onp.max(onp.abs(gq - gm)) < 1e-10, "gradients equal on both simulators at p=0")
    # Depolarizing channel: one qubit, no rotations; after the channel <Z> = 1 - 4p/3
    dev = qml.device("default.mixed", wires=1)

    @qml.qnode(dev)
    def one(p):
        qml.DepolarizingChannel(p, wires=0)
        return qml.expval(qml.PauliZ(0))
    for p in (0.01, 0.1):
        check(abs(float(one(p)) - (1 - 4 * p / 3)) < 1e-12, f"depolarizing p={p}: <Z> = 1-4p/3")
    # Noise must shrink the spread of the outputs
    noisy = QNN(4, 3, noise=0.1)
    e0 = onp.asarray(m.expval(w, X))
    e1 = onp.asarray(noisy.expval(w, X))
    check(onp.mean(onp.abs(e1)) < onp.mean(onp.abs(e0)), "noise p=0.1 shrinks mean |<Z>|")


def smoke_train():
    print("[smoke train: 2 epochs, seed 0]")
    for label, model, n in [("MLP", MLP(2, 4), 2), ("QNN p=0", QNN(2, 1), 2),
                            ("QNN p=0.01", QNN(2, 1, noise=0.01), 2)]:
        Xtr, Xte, ytr, yte = load_dataset(n, seed=0)
        w, summ, hist = train(model, Xtr, ytr, Xte, yte, seed=0, epochs=2)
        check(len(hist) == 2, f"{label}: history has 2 epochs")
        check(0 <= summ["accuracy"] <= 1 and onp.isfinite(summ["loss"]),
              f"{label}: acc={summ['accuracy']:.3f} loss={summ['loss']:.3f} time={summ['training_time']:.1f}s")
        check(onp.isfinite(summ["gradient_mean"]) and summ["gradient_mean"] >= 0, f"{label}: gradient stats finite")
        w2, summ2, _ = train(model, Xtr, ytr, Xte, yte, seed=0, epochs=2)
        check(onp.allclose(w, w2, atol=1e-12, rtol=0) and summ["loss"] == summ2["loss"],
              f"{label}: same seed -> identical result")


def audit_results():
    """Audit of the stored results: NaN/Inf, duplicates, coverage of the plan, value ranges."""
    import pandas as pd
    import experiments as ex
    print("[audit results]")
    R = config.RESULTS_DIR
    runs = pd.read_csv(R / "runs.csv")
    check(not runs.run_key.duplicated().any(), f"runs.csv: no duplicate run_key ({len(runs)} runs)")
    num = runs.select_dtypes("number")
    check(onp.isfinite(num.values).all(), "runs.csv: no NaN/Inf in numeric columns")
    check(runs.accuracy.between(0, 1).all() and runs.train_accuracy.between(0, 1).all(),
          "accuracies in [0, 1]")
    check((runs.loss > 0).all() and (runs.gradient_mean >= 0).all(), "loss > 0, |grad| >= 0")
    q = runs[runs.model == "qnn"]
    check((q.n_params == q.n_qubits * q.depth * 2).all(), "QNN n_params == n_qubits*depth*2 for every run")
    m = runs[runs.model == "mlp"]
    check((m.n_params == m.n_qubits * 4 + 4 + 4 + 1).all(), "MLP n_params == n*4+4+4+1 for every run")
    check(onp.allclose(runs.majority_baseline, 0.631579, atol=1e-5), "majority baseline 63.16% for every run")
    for name in ex.TRAINING_EXPERIMENTS:
        keys = {ex.run_key(s) for s in ex.experiment_specs(name)}
        missing = keys - set(runs.run_key)
        check(not missing, f"{name}: all {len(keys)} planned runs present")
        res = pd.read_csv(R / f"{name}_results.csv")
        check(len(res) == len(keys) and set(res.run_key) == keys, f"{name}_results.csv matches plan")
        summ = pd.read_csv(R / f"{name}_summary.csv")
        check((summ.accuracy_count == len(config.SEEDS)).all(), f"{name}_summary: {len(config.SEEDS)} seeds per config")
    hist = pd.read_csv(R / "training_history.csv")
    check(not hist.duplicated(["run_key", "epoch"]).any(), "training_history: no duplicate (run_key, epoch)")
    check((hist.groupby("run_key").epoch.count() == config.EPOCHS).all(), f"training_history: {config.EPOCHS} epochs per run")
    check(set(hist.run_key) == set(runs.run_key), "training_history covers exactly the runs in runs.csv")
    check(onp.isfinite(hist.select_dtypes("number").values).all(), "training_history: no NaN/Inf")
    for tag, nconf, nsamp in [("barren_plateau", len(config.BP_QUBITS) * len(config.BP_DEPTHS) * len(config.BP_COSTS), config.BP_SAMPLES),
                              ("barren_noise", len(config.BPN_DEPTHS) * len(config.BPN_NOISE), config.BPN_SAMPLES)]:
        s = pd.read_csv(R / f"{tag}_results.csv")
        check(len(s) == nconf and not s.duplicated(["n_qubits", "depth", "cost", "noise"]).any(),
              f"{tag}: {nconf} unique configs")
        check((s.n_samples == nsamp).all(), f"{tag}: {nsamp} samples per config")
        smp = pd.read_csv(R / f"{tag}_samples.csv")
        check(len(smp) == nconf * nsamp and onp.isfinite(smp.select_dtypes("number").values).all(),
              f"{tag}_samples: {nconf * nsamp} finite rows")
    rob = pd.read_csv(R / "robustness_results.csv")
    check(len(rob) == 2 * len(config.SEEDS) * len(config.INPUT_NOISE_SIGMAS) and rob.accuracy.between(0, 1).all(),
          "robustness: complete and in range")
    # Re-verify one stored result by retraining it from scratch with the same seed
    from training import train
    s = ex.spec("qnn", 4, 2, 0.0, seed=3)
    Xtr, Xte, ytr, yte = load_dataset(4, seed=3)
    w, summ, _ = train(ex.build_model(s), Xtr, ytr, Xte, yte, seed=3)
    saved = runs.set_index("run_key").loc[ex.run_key(s)]
    check(abs(summ["accuracy"] - saved.accuracy) < 1e-12 and abs(summ["loss"] - saved.loss) < 1e-9,
          f"re-training {ex.run_key(s)} reproduces saved accuracy/loss exactly")
    check(onp.allclose(w, onp.load(config.PARAMS_DIR / f"{ex.run_key(s)}.npy")), "re-trained params == saved params")
    print("AUDIT PASSED")


def run_all():
    check_data()
    check_models()
    check_simulators()
    smoke_train()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    run_all()
