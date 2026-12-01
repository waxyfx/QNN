"""pytest wrappers around the validation checks in checks.py.

The same checks run through `python main.py --experiment smoke` / `--experiment audit`;
this module exposes them to pytest so they can be run with `python -m pytest`.
"""
import checks


def test_data_pipeline():
    """Shapes, finiteness, fit-on-train-only scaling, determinism, majority baseline."""
    checks.check_data()


def test_models():
    """Parameter counts, output shapes, probability range, finite loss and gradients."""
    checks.check_models()


def test_simulators_and_noise_channel():
    """default.qubit == default.mixed at p = 0; depolarizing channel gives <Z> = 1 - 4p/3."""
    checks.check_simulators()


def test_smoke_training_is_reproducible():
    """Two-epoch training of MLP and QNN (noiseless and noisy); same seed -> identical result."""
    checks.smoke_train()


def test_stored_results_audit():
    """Completeness and validity of results/, plus bit-exact retraining of one stored run (~10 s)."""
    checks.audit_results()
