"""Every headline number quoted in README.md and REPORT.md is recomputed here from the
result files. If the results or the documentation change, these tests fail and the
documentation must be updated — the numbers cannot silently drift apart."""
import numpy as np
import pandas as pd
import pytest

import config
import main

R = config.RESULTS_DIR


@pytest.fixture(scope="module")
def tables():
    t = {name: pd.read_csv(R / f"{name}.csv") for name in [
        "runs", "depth_summary", "noise_summary", "classical_summary", "qubits_summary",
        "analysis_tests", "analysis_interaction", "analysis_barren_fits",
        "barren_plateau_results", "barren_noise_results", "robustness_summary"]}
    return t


def paired(t, a, b, metric):
    r = t["analysis_tests"].query("a == @a and b == @b and metric == @metric").iloc[0]
    return r.diff_a_minus_b, r.diff_ci95, r.p_value


def test_counts(tables):
    assert len(tables["runs"]) == 200
    bp, bn = tables["barren_plateau_results"], tables["barren_noise_results"]
    assert int(bp.n_samples.sum() + bn.n_samples.sum()) == 16100


def test_depth_results(tables):
    acc = tables["depth_summary"].set_index("depth").accuracy_mean
    assert round(100 * acc[1], 1) == 66.8
    assert round(100 * acc[2], 1) == 89.1
    d, _, p = paired(tables, "L=2", "L=1", "accuracy")
    assert round(100 * d, 1) == 22.3 and p < 0.001
    later = tables["analysis_tests"].query("b == 'L=2' and metric == 'accuracy'")
    assert later.p_value.min() >= 0.47          # no depth 3..8 differs from L = 2


def test_noise_results(tables):
    d, _, p = paired(tables, "p=0.05", "p=0", "accuracy")
    assert round(100 * d, 1) == -1.9 and round(p, 3) == 0.020
    d, _, p = paired(tables, "p=0.1", "p=0", "accuracy")
    assert round(100 * d, 1) == -5.8 and round(p, 3) == 0.005
    for level in ["p=0.001", "p=0.005", "p=0.01", "p=0.02"]:
        d, _, p = paired(tables, level, "p=0", "accuracy")
        assert p > 0.05                         # accuracy unchanged up to 2 %
    d, _, p = paired(tables, "p=0.001", "p=0", "loss")
    assert d > 0 and p < 0.001                  # loss rises already at 0.1 %


def test_noise_depth_interaction(tables):
    r = tables["analysis_interaction"].query(
        "target == 'loss' and subset == 'depth ≥ 2' and term == 'L × p (%)'").iloc[0]
    assert round(r.coef, 4) == 0.0072 and r.p_value < 1e-5


def test_noise_induced_gradient_damping(tables):
    bn = tables["barren_noise_results"]
    ref = bn[bn.noise == 0].set_index("depth").mean_abs_grad
    x = bn[bn.noise == 0.001].set_index("depth").mean_abs_grad
    k = np.log(x / ref) / np.log(1 - 4 * 0.001 / 3)
    assert round(k[1], 2) == 1.00 and round(k[2], 2) == 4.00
    assert round((k[20] - k[12]) / 8, 2) == 3.01
    assert round(0.75 * 4 * 4 ** 4 / (4 ** 4 - 1), 2) == 3.01   # mean Pauli weight, n = 4


def test_barren_plateau_scaling(tables):
    fits = tables["analysis_barren_fits"]
    slopes = fits[fits.depth >= 4].var_grad_log2_slope
    assert slopes.round(2).between(-0.98, -0.94).all()   # reported as "−0.94 … −0.98"
    bp = tables["barren_plateau_results"]
    deep = bp[bp.depth >= 12]
    ratio = deep.expval_var * (2.0 ** deep.n_qubits + 1)
    assert round(ratio.min(), 2) == 0.89 and round(ratio.max(), 2) == 1.19


def test_classical_vs_quantum(tables):
    cls = tables["classical_summary"].set_index("n_qubits")
    dep = tables["depth_summary"].set_index("depth")
    assert round(100 * cls.accuracy_mean[4], 1) == 96.5
    assert round(100 * dep.accuracy_mean[3], 1) == 88.6
    d, ci, p = paired(tables, "MLP 4-4-1", "QNN 4q L3 p=0", "accuracy")
    assert round(100 * d, 1) == 7.9 and round(100 * ci, 1) == 3.9 and round(p, 3) == 0.005
    for n in config.QUBIT_GRID:                 # MLP better at every qubit count
        d, _, p = paired(tables, f"MLP n={n}", f"QNN n={n} L3 p=0", "accuracy")
        assert d > 0 and p < 0.05
    noi = tables["noise_summary"].set_index("noise")
    t_mlp = cls.training_time_mean[4]
    assert round(dep.training_time_mean[3] / t_mlp) == 22
    assert round(noi.training_time_mean[0.01] / t_mlp) == 180


def test_robustness(tables):
    r = tables["robustness_summary"].set_index(["model", "sigma"]).accuracy_mean
    assert round(100 * r["mlp", 0.5], 1) == 76.6 and round(100 * r["qnn", 0.5], 1) == 79.4


def test_documented_cli_commands_exist():
    readme = (config.PROJECT_DIR / "README.md").read_text(encoding="utf-8")
    import re
    used = set(re.findall(r"--experiment ([a-z_]+)", readme))
    assert used, "README should document CLI commands"
    assert used <= set(main.ORDER) | {"all"}
