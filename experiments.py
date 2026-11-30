"""
experiments.py — все эксперименты.

Как устроено хранение результатов (это даёт продолжение после остановки и
отсутствие дублей):

  results/runs.csv              — ВСЕ обучения (одна строка = одна модель + один seed),
                                  только дописывается. Ключ run_key однозначно задаёт
                                  конфигурацию; если ключ уже есть — обучение пропускается.
  results/training_history.csv  — кривые обучения (по эпохам) для каждого run_key.
  results/params/<run_key>.npy  — обученные параметры.

  results/<exp>_results.csv     — строки runs.csv, относящиеся к эксперименту (по seed)
  results/<exp>_summary.csv     — mean / std / count по seed для каждой конфигурации
  (эти два файла каждый раз пересобираются из runs.csv, сами данные не теряются)

Одна и та же конфигурация может входить в несколько экспериментов
(например, 4 кубита / depth 3 / без шума — в B и в E): она обучается один раз.
"""
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as onp
import pandas as pd

import config
import metrics

RUNS_CSV = config.RESULTS_DIR / "runs.csv"
HISTORY_CSV = config.RESULTS_DIR / "training_history.csv"


# ======================================================================
# Описание одного обучения
# ======================================================================
def spec(model, n, depth=0, noise=0.0, mixed=False, seed=0):
    device = "classical" if model == "mlp" else (
        "default.mixed" if (noise > 0 or mixed) else "default.qubit")
    return dict(model=model, n_qubits=n, depth=depth, noise=float(noise),
                device=device, seed=seed)


def run_key(s):
    return f"{s['model']}_n{s['n_qubits']}_d{s['depth']}_p{s['noise']:g}_{s['device']}_s{s['seed']}"


def build_model(s):
    if s["model"] == "mlp":
        from classical_model import MLP
        return MLP(n_inputs=s["n_qubits"], n_hidden=config.MLP_HIDDEN)
    from quantum_model import QNN
    return QNN(n_qubits=s["n_qubits"], depth=s["depth"], noise=s["noise"],
               use_mixed=(s["device"] == "default.mixed"))


def cost_estimate(s):
    """Грубая относительная стоимость — чтобы сначала запускать самые долгие."""
    if s["model"] == "mlp":
        return 0
    base = 4 ** s["n_qubits"] if s["device"] == "default.mixed" else 2 ** s["n_qubits"]
    return base * (s["depth"] + 1)


# ======================================================================
# Списки конфигураций для экспериментов A–E
# ======================================================================
def experiment_specs(name):
    S = config.SEEDS
    if name == "classical":     # Experiment A
        return [spec("mlp", n, seed=s) for n in config.CLASSICAL_FEATURE_GRID for s in S]
    if name == "depth":         # Experiment B
        return [spec("qnn", config.BASE_QUBITS, d, 0.0, seed=s)
                for d in config.DEPTH_GRID for s in S]
    if name == "noise":         # Experiment C (все уровни на default.mixed, включая p=0)
        return [spec("qnn", config.BASE_QUBITS, config.BASE_DEPTH, p, mixed=True, seed=s)
                for p in config.NOISE_GRID for s in S]
    if name == "noise_depth":   # Experiment D
        # p = 0 берётся из default.qubit (Experiment B): математически это тот же
        # результат (проверено в checks.py), но в 5–10 раз дешевле.
        return [spec("qnn", config.BASE_QUBITS, d, p, seed=s)
                for d in config.DEPTH_GRID for p in config.NOISE_DEPTH_NOISE_GRID for s in S]
    if name == "qubits":        # Experiment E (без шума)
        return [spec("qnn", n, config.BASE_DEPTH, 0.0, seed=s)
                for n in config.QUBIT_GRID for s in S]
    raise ValueError(name)


TRAINING_EXPERIMENTS = ["classical", "depth", "qubits", "noise", "noise_depth"]


# ======================================================================
# Выполнение одного обучения (в отдельном процессе)
# ======================================================================
def run_one(s):
    from data import load_dataset, majority_baseline_accuracy
    from training import train

    X_tr, X_te, y_tr, y_te = load_dataset(n_features=s["n_qubits"], seed=s["seed"])
    model = build_model(s)
    w, summary, history = train(model, X_tr, y_tr, X_te, y_te, seed=s["seed"])

    key = run_key(s)
    config.PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    onp.save(config.PARAMS_DIR / f"{key}.npy", w)

    row = dict(run_key=key, **s, **summary,
               majority_baseline=majority_baseline_accuracy(y_tr, y_te))
    hist = [dict(run_key=key, **s, **h) for h in history]
    return row, hist


def _append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def completed_keys():
    if not RUNS_CSV.exists():
        return set()
    return set(pd.read_csv(RUNS_CSV)["run_key"])


def run_training_experiment(name, n_workers=config.N_WORKERS, log=print):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    specs = experiment_specs(name)
    done = completed_keys()
    todo = [s for s in specs if run_key(s) not in done]
    todo.sort(key=cost_estimate, reverse=True)
    log(f"[{name}] конфигураций: {len(specs)}, уже готово: {len(specs) - len(todo)}, "
        f"к запуску: {len(todo)}")
    t0 = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(run_one, s): s for s in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                row, hist = fut.result()
                _append_csv(RUNS_CSV, [row])        # сразу на диск → можно продолжить
                _append_csv(HISTORY_CSV, hist)
                log(f"[{name}] {i}/{len(todo)} {row['run_key']}: acc={row['accuracy']:.3f} "
                    f"loss={row['loss']:.3f} |g|={row['gradient_mean']:.2e} "
                    f"t={row['training_time']:.0f}s  (прошло {time.perf_counter() - t0:.0f}s)")
    write_experiment_tables(name)
    elapsed = time.perf_counter() - t0
    log(f"[{name}] готово за {elapsed:.0f} s")
    return elapsed


SUPERSEDED_CSV = config.RESULTS_DIR / "superseded_runs.csv"


def supersede(name, reason, log=print):
    """Переносит строки эксперимента из runs.csv в superseded_runs.csv (ничего не теряется),
    чтобы следующий запуск обучил их заново. Нужно, если замер времени был испорчен
    (например, компьютер уходил в сон во время обучения)."""
    keys = {run_key(s) for s in experiment_specs(name)}
    runs = pd.read_csv(RUNS_CSV)
    old = runs[runs.run_key.isin(keys)].assign(superseded_reason=reason)
    _append_csv(SUPERSEDED_CSV, old.to_dict("records"))
    runs[~runs.run_key.isin(keys)].to_csv(RUNS_CSV, index=False)
    hist = pd.read_csv(HISTORY_CSV)
    hist[~hist.run_key.isin(keys)].to_csv(HISTORY_CSV, index=False)
    log(f"[{name}] {len(old)} runs moved to {SUPERSEDED_CSV.name}: {reason}")


def compare_with_superseded(name, log=print):
    """Проверка воспроизводимости: метрики переобученных моделей vs заменённые строки."""
    if not SUPERSEDED_CSV.exists():
        return
    old = pd.read_csv(SUPERSEDED_CSV).drop_duplicates("run_key", keep="last").set_index("run_key")
    new = pd.read_csv(RUNS_CSV).set_index("run_key")
    keys = sorted({run_key(s) for s in experiment_specs(name)} & set(old.index) & set(new.index))
    if not keys:
        return
    cols = ["accuracy", "loss", "train_accuracy", "train_loss", "gradient_mean", "grad_init_mean"]
    diff = (new.loc[keys, cols] - old.loc[keys, cols]).abs().max()
    log(f"[{name}] reproducibility vs superseded runs ({len(keys)} runs), max |Δ|: "
        + ", ".join(f"{c}={v:.1e}" for c, v in diff.items()))


VALUE_COLS = ["accuracy", "loss", "train_accuracy", "train_loss", "gradient_mean",
              "gradient_std", "grad_init_mean", "training_time", "majority_baseline"]
GROUP_COLS = ["model", "n_qubits", "depth", "noise", "device", "n_params"]


def write_experiment_tables(name):
    runs = pd.read_csv(RUNS_CSV)
    keys = [run_key(s) for s in experiment_specs(name)]
    df = runs[runs["run_key"].isin(keys)].drop_duplicates("run_key")
    df.to_csv(config.RESULTS_DIR / f"{name}_results.csv", index=False)
    metrics.aggregate(df, GROUP_COLS, VALUE_COLS).to_csv(
        config.RESULTS_DIR / f"{name}_summary.csv", index=False)


# ======================================================================
# Barren plateau: градиенты при СЛУЧАЙНЫХ параметрах, без обучения
# ======================================================================
def _bp_config(args):
    """Один (n, depth, cost, noise): n_samples случайных (θ, x) → градиенты."""
    import pennylane as qml
    from pennylane import numpy as pnp
    from quantum_model import QNN

    n, depth, cost, noise, n_samples, mixed = args
    model = QNN(n, depth, noise=noise, cost=cost, use_mixed=mixed)
    rows = []
    t0 = time.perf_counter()
    for k in range(n_samples):
        # Один и тот же (θ, x) для local/global и для всех уровней шума →
        # сравнения парные.
        rng = onp.random.default_rng([12345, n, depth, k])
        w = pnp.array(rng.uniform(0, 2 * onp.pi, size=model.param_shape()), requires_grad=True)
        x = pnp.array(rng.uniform(0, onp.pi, size=(1, n)), requires_grad=False)
        f = lambda ww: pnp.sum(model.expval(ww, x))
        gfn = qml.grad(f)
        g = onp.asarray(gfn(w))
        rows.append(dict(n_qubits=n, depth=depth, cost=cost, noise=noise, sample=k,
                         expval=float(gfn.forward), grad_first=float(g[0, 0, 0]),
                         mean_abs_grad=float(onp.mean(onp.abs(g))),
                         mean_sq_grad=float(onp.mean(g ** 2))))
    return rows, time.perf_counter() - t0


def _bp_run(tag, configs, n_workers, log):
    samples_csv = config.RESULTS_DIR / f"{tag}_samples.csv"
    summary_csv = config.RESULTS_DIR / f"{tag}_results.csv"
    done = set()
    if summary_csv.exists():
        old = pd.read_csv(summary_csv)
        done = set(zip(old.n_qubits, old.depth, old.cost, old.noise.round(6)))
    todo = [c for c in configs if (c[0], c[1], c[2], round(c[3], 6)) not in done]
    todo.sort(key=lambda c: (4 ** c[0] if c[5] else 2 ** c[0]) * c[1], reverse=True)
    log(f"[{tag}] конфигураций: {len(configs)}, к запуску: {len(todo)}")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_bp_config, c) for c in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            rows, dt = fut.result()
            s = pd.DataFrame(rows)
            r0 = rows[0]
            # Var(∂C/∂θ) по всем параметрам и выборкам: E[g²] − (E[g])², E[g]≈0
            summary = dict(n_qubits=r0["n_qubits"], depth=r0["depth"], cost=r0["cost"],
                           noise=r0["noise"], n_samples=len(s),
                           mean_abs_grad=s.mean_abs_grad.mean(),
                           mean_abs_grad_sem=s.mean_abs_grad.std(ddof=1) / onp.sqrt(len(s)),
                           grad_var_all=s.mean_sq_grad.mean(),
                           grad_var_first=s.grad_first.var(ddof=1),
                           expval_var=s.expval.var(ddof=1),
                           seconds=dt)
            _append_csv(samples_csv, rows)
            _append_csv(summary_csv, [summary])
            log(f"[{tag}] {i}/{len(todo)} n={summary['n_qubits']} d={summary['depth']} "
                f"{summary['cost']} p={summary['noise']:g}: mean|g|={summary['mean_abs_grad']:.3e} "
                f"Var={summary['grad_var_all']:.3e} ({dt:.0f}s)")
    elapsed = time.perf_counter() - t0
    log(f"[{tag}] готово за {elapsed:.0f} s")
    return elapsed


def run_barren(n_workers=config.N_WORKERS, log=print, samples=config.BP_SAMPLES):
    configs = [(n, d, c, 0.0, samples, False)
               for n in config.BP_QUBITS for d in config.BP_DEPTHS for c in config.BP_COSTS]
    return _bp_run("barren_plateau", configs, n_workers, log)


def run_barren_noise(n_workers=config.N_WORKERS, log=print, samples=config.BPN_SAMPLES):
    configs = [(config.BPN_QUBITS, d, "local", p, samples, True)
               for d in config.BPN_DEPTHS for p in config.BPN_NOISE]
    return _bp_run("barren_noise", configs, n_workers, log)


# ======================================================================
# Устойчивость к шуму во входных данных: одинаковый тест для QNN и MLP
# ======================================================================
def run_robustness(log=print):
    from data import load_dataset
    from pennylane import numpy as pnp

    t0 = time.perf_counter()
    rows = []
    models = [spec("mlp", config.BASE_QUBITS), spec("qnn", config.BASE_QUBITS, config.BASE_DEPTH)]
    for base in models:
        for seed in config.SEEDS:
            s = dict(base, seed=seed)
            path = config.PARAMS_DIR / f"{run_key(s)}.npy"
            if not path.exists():
                raise FileNotFoundError(f"Нет обученной модели {path.name}: сначала "
                                        f"запустите эксперименты classical и depth")
            w = pnp.array(onp.load(path), requires_grad=False)
            model = build_model(s)
            _, X_te, _, y_te = load_dataset(n_features=s["n_qubits"], seed=seed)
            for sigma in config.INPUT_NOISE_SIGMAS:
                rng = onp.random.default_rng([777, seed, int(sigma * 1000)])
                accs = []
                reps = 1 if sigma == 0 else config.INPUT_NOISE_REPEATS
                for _ in range(reps):
                    Xn = onp.clip(X_te + rng.normal(0, sigma, X_te.shape), 0, onp.pi)
                    p = model.forward(w, pnp.array(Xn, requires_grad=False))
                    accs.append(metrics.accuracy(p, y_te))
                rows.append(dict(model=s["model"], seed=seed, sigma=sigma,
                                 accuracy=float(onp.mean(accs)), repeats=reps))
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "robustness_results.csv", index=False)
    metrics.aggregate(df, ["model", "sigma"], ["accuracy"]).to_csv(
        config.RESULTS_DIR / "robustness_summary.csv", index=False)
    elapsed = time.perf_counter() - t0
    log(f"[robustness] готово за {elapsed:.0f} s")
    return elapsed


# ======================================================================
# Снимок окружения
# ======================================================================
def save_environment():
    import pennylane, sklearn, matplotlib, scipy
    cpu = platform.processor()
    try:
        import subprocess
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip() or cpu
    except Exception:
        pass
    env = dict(
        python=sys.version, os=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
        pennylane=pennylane.__version__, numpy=onp.__version__, pandas=pd.__version__,
        scikit_learn=sklearn.__version__, matplotlib=matplotlib.__version__,
        scipy=scipy.__version__,
        # пути — относительно проекта, чтобы не публиковать локальную структуру папок
        config={k: (v.relative_to(config.PROJECT_DIR).as_posix() or "." if hasattr(v, "parts") else v)
                for k, v in vars(config).items() if k.isupper()},
    )
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)
    return env
