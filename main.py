"""
main.py — точка входа.

    python main.py --experiment smoke         # проверки + быстрый smoke test
    python main.py --experiment classical     # A: MLP
    python main.py --experiment depth         # B: глубина (4 кубита, без шума)
    python main.py --experiment noise         # C: шум (4 кубита, depth 3)
    python main.py --experiment noise_depth   # D: шум × глубина
    python main.py --experiment qubits        # E: число кубитов (без шума)
    python main.py --experiment barren        # barren plateau (без обучения)
    python main.py --experiment barren_noise  # градиенты при шуме (без обучения)
    python main.py --experiment robustness    # шум во входных данных, MLP vs QNN
    python main.py --experiment audit         # аудит CSV: NaN/Inf, дубли, покрытие плана, воспроизводимость
    python main.py --experiment analysis      # статистика (t-тесты, CI, подгонки) из CSV
    python main.py --experiment plots         # только графики из готовых CSV
    python main.py --experiment all           # всё по порядку

Повторный запуск продолжает с места остановки: готовые конфигурации пропускаются.
"""
import os

# Каждый процесс-воркер должен использовать 1 поток BLAS, иначе 6 процессов ×
# N потоков начнут мешать друг другу. Должно стоять ДО импорта numpy.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
import time

import config

ORDER = ["smoke", "classical", "depth", "qubits", "barren", "noise", "noise_depth",
         "barren_noise", "robustness", "audit", "analysis", "plots"]


def run(name, workers):
    import experiments as ex
    if name == "smoke":
        import checks
        t = time.perf_counter()
        checks.run_all()
        return time.perf_counter() - t
    if name in ex.TRAINING_EXPERIMENTS:
        return ex.run_training_experiment(name, n_workers=workers)
    if name == "barren":
        return ex.run_barren(n_workers=workers)
    if name == "barren_noise":
        return ex.run_barren_noise(n_workers=workers)
    if name == "robustness":
        return ex.run_robustness()
    if name == "audit":
        import checks
        t = time.perf_counter()
        checks.audit_results()
        return time.perf_counter() - t
    if name == "analysis":
        import analysis
        t = time.perf_counter()
        analysis.main()
        return time.perf_counter() - t
    if name == "plots":
        import plots
        t = time.perf_counter()
        plots.make_all()
        return time.perf_counter() - t
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description="QNN noise/depth research")
    parser.add_argument("--experiment", default="all", choices=ORDER + ["all"])
    parser.add_argument("--workers", type=int, default=config.N_WORKERS)
    parser.add_argument("--rerun", metavar="REASON", default=None,
                        help="обучить эксперимент заново; старые строки сохраняются в "
                             "results/superseded_runs.csv с указанной причиной")
    args = parser.parse_args()

    import experiments as ex
    ex.save_environment()
    names = ORDER if args.experiment == "all" else [args.experiment]
    if args.rerun:
        if args.experiment not in ex.TRAINING_EXPERIMENTS:
            parser.error("--rerun работает только для обучающих экспериментов")
        ex.supersede(args.experiment, args.rerun)

    timing_path = config.RESULTS_DIR / "timings.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for name in names:
        print(f"\n===== {name} =====", flush=True)
        elapsed = run(name, args.workers)
        timings.setdefault(name, []).append(round(elapsed, 1))
        timing_path.write_text(json.dumps(timings, indent=2))
        if args.rerun:
            ex.compare_with_superseded(name)
            if name == "noise":     # точки d=3 эксперимента D берутся из C
                ex.write_experiment_tables("noise_depth")


if __name__ == "__main__":
    main()
