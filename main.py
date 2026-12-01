"""
main.py — command-line entry point.

    python main.py --experiment smoke         # validation checks + quick smoke training
    python main.py --experiment classical     # A: classical MLP baseline
    python main.py --experiment depth         # B: circuit depth (4 qubits, noiseless)
    python main.py --experiment noise         # C: noise level (4 qubits, depth 3)
    python main.py --experiment noise_depth   # D: noise × depth grid
    python main.py --experiment qubits        # E: number of qubits (noiseless)
    python main.py --experiment barren        # barren-plateau scaling (no training)
    python main.py --experiment barren_noise  # gradients under noise (no training)
    python main.py --experiment robustness    # input-noise robustness, MLP vs QNN
    python main.py --experiment audit         # audit of result files (NaN/Inf, duplicates, coverage, reproducibility)
    python main.py --experiment analysis      # statistics (t-tests, CIs, fits) from the CSV files
    python main.py --experiment plots         # figures from the CSV files
    python main.py --experiment all           # everything, in order

Re-running resumes where it stopped: finished configurations are skipped.
"""
import os

# Every worker process must use a single BLAS thread; otherwise 6 processes × N threads
# compete for the CPU. This has to be set BEFORE numpy is imported.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
import time

import config

ORDER = ["smoke", "classical", "depth", "qubits", "barren", "noise", "noise_depth",
         "barren_noise", "robustness", "audit", "analysis", "plots"]

# Only steps that produce research results are timed in results/timings.json;
# utility steps (checks, analysis, plotting) would otherwise modify a tracked file on every run.
TIMED_STEPS = {"classical", "depth", "qubits", "barren", "noise", "noise_depth",
               "barren_noise", "robustness"}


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
    parser = argparse.ArgumentParser(description="QNN noise / circuit-depth research")
    parser.add_argument("--experiment", default="all", choices=ORDER + ["all"])
    parser.add_argument("--workers", type=int, default=config.N_WORKERS)
    parser.add_argument("--rerun", metavar="REASON", default=None,
                        help="retrain a training experiment from scratch; the old rows are kept in "
                             "results/superseded_runs.csv together with REASON")
    args = parser.parse_args()

    import experiments as ex
    ex.save_environment()
    names = ORDER if args.experiment == "all" else [args.experiment]
    if args.rerun:
        if args.experiment not in ex.TRAINING_EXPERIMENTS:
            parser.error("--rerun only applies to training experiments")
        ex.supersede(args.experiment, args.rerun)

    timing_path = config.RESULTS_DIR / "timings.json"
    timings = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for name in names:
        print(f"\n===== {name} =====", flush=True)
        elapsed = run(name, args.workers)
        print(f"[{name}] wall time {elapsed:.1f} s", flush=True)
        if name in TIMED_STEPS:
            timings.setdefault(name, []).append(round(elapsed, 1))
            timing_path.write_text(json.dumps(timings, indent=2))
        if args.rerun:
            ex.compare_with_superseded(name)
            if name == "noise":     # the L = 3 cells of experiment D are taken from C
                ex.write_experiment_tables("noise_depth")


if __name__ == "__main__":
    main()
