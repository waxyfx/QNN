# Quantum Noise, Circuit Depth and Trainability of a Variational Quantum Classifier

**A reproducible simulation study of how depolarizing noise, circuit depth and qubit count affect the training of a quantum neural network (QNN), compared with a parameter-matched classical neural network.**

**Author:** Milis Serik, independent researcher

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24864892.svg)](https://doi.org/10.5281/zenodo.24864892)
[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-blue)](Research_Paper_QNN_Noise_and_Circuit_Depth.pdf)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue)](requirements-lock.txt)
[![PennyLane 0.45.1](https://img.shields.io/badge/PennyLane-0.45.1-blue)](requirements.txt)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Paper, figures, data: CC BY 4.0](https://img.shields.io/badge/paper%20%26%20data-CC%20BY%204.0-green)](LICENSE-CC-BY-4.0.md)

> **Scope.** All results come from exact classical simulation (PennyLane) on a laptop CPU. No quantum hardware was used, and nothing here demonstrates a quantum advantage.

**Contents:** [Overview](#research-overview) · [Key findings](#key-findings) · [Results](#results) · [Setup](#experimental-setup) · [Pipeline](#pipeline) · [Installation](#installation) · [Reproducing](#reproducing-the-experiments) · [Structure](#repository-structure) · [Limitations](#limitations) · [Citation](#citation)

---

## Research overview

Variational quantum classifiers are trained like neural networks: a parameterized circuit produces an expectation value, and a classical optimizer adjusts the circuit's rotation angles. Two obstacles are widely discussed: hardware **noise**, which contracts the quantum state and suppresses the model's output and gradients, and **barren plateaus**, in which gradients vanish exponentially as circuits grow. This project measures, rather than assumes, how these effects play out on a real binary classification task.

**Main research question.** How do increasing circuit depth and quantum noise affect a QNN's ability to learn?

**Sub-questions.**
1. At which noise level does performance start to degrade substantially?
2. How does the number of qubits affect training?
3. How does depth affect gradient magnitude?
4. Are there signs of vanishing gradients or barren plateaus?
5. Is there an optimal depth range beyond which more depth hurts?
6. How robust is the QNN to noise compared with a classical neural network?

**What was implemented.** A hardware-efficient QNN in PennyLane, a classical MLP with a matched parameter count, one shared training loop for both, density-matrix noise simulation, and eight experiments: 200 training runs (5 seeds per configuration) and 16 100 gradient samples at random parameters. Every number in this README is read from the CSV files in [`results/`](results/) and is checked automatically by [`tests/test_reported_numbers.py`](tests/test_reported_numbers.py).

## Key findings

Mean ± standard deviation over 5 seeds; *p*-values from paired *t*-tests over seeds. "pp" = percentage points.

| Question | Observation |
|---|---|
| **Depth** | One layer barely learns: 66.8 % test accuracy, versus a 63.2 % majority-class baseline. Two layers reach 89.1 % (+22.3 pp, *p* = 2·10⁻⁴). Depths 3–8 are not significantly different from depth 2 (all *p* ≥ 0.48). |
| **Noise level** (4 qubits, depth 3) | Accuracy is unchanged up to *p* = 2 % depolarizing noise per qubit per layer. It is 1.9 pp lower at 5 % (*p* = 0.020) and 5.8 pp lower at 10 % (*p* = 0.005). Test loss rises significantly from *p* = 0.1 %. |
| **Noise × depth** | The noise penalty grows with depth: +0.0072 nats of test loss per layer per percent of noise (OLS with seed fixed effects, depths ≥ 2; classical standard errors). |
| **Gradients under noise** | At random parameters, gradients shrink as (1 − 4*p*/3)<sup>*k*</sup> with *k* = 1 at depth 1, *k* = 4 at depth 2, and *k* growing by 3.01 per layer at large depth. This matches the mean Pauli weight on 4 qubits, 3.01, consistent with the noise-induced barren-plateau mechanism of Wang et al. (2021). |
| **Qubits / barren plateaus** (noiseless) | Gradient variance decreases with qubit count, roughly as 2<sup>−0.95*n*</sup> (fitted log₂-slopes −0.94 to −0.98 for depth ≥ 4, *n* = 2–8). The cost variance matches the Haar-random value 1/(2ⁿ+1) within a factor of 0.89–1.19 for depth ≥ 12. This is **consistent with** barren-plateau theory, but four values of *n* are not enough to demonstrate one. Test accuracy does not change with *n* (88.2–88.8 %). |
| **Classical baseline** | A 25-parameter MLP beats the 24-parameter QNN at every qubit count: 96.5 % vs 88.6 % for 4 features (Δ = 7.9 ± 3.9 pp, 95 % CI, *p* = 0.005). It trains 22× faster than the state-vector simulation and 180× faster than the noisy density-matrix simulation. **No quantum advantage was observed.** |
| **Input-noise robustness** | Under identical Gaussian noise on the inputs, the QNN loses less accuracy than the MLP (σ = 0.5 rad: 79.4 % vs 76.6 %). We attribute this to its smoother, lower-capacity function class, not to a quantum effect. |

The full analysis, statistical tests and discussion are in the [paper (PDF)](Research_Paper_QNN_Noise_and_Circuit_Depth.pdf); its editable source is [REPORT.md](REPORT.md).

## Results

### Accuracy saturates after two layers

![Test and train accuracy versus circuit depth for the noiseless 4-qubit QNN, with the MLP and the majority baseline](plots/accuracy_vs_depth.png)

*Mean ± std over 5 seeds. Orange line and band: MLP 4-4-1. Dashed grey line: majority-class baseline (63.2 %).*

### Noise hurts in proportion to depth

![Heatmap of mean test loss for every combination of depth (1–8) and depolarizing noise (0–2 %)](plots/noise_depth_loss_heatmap.png)

*Mean test loss (nats) for every depth × noise combination, 4 qubits, 5 seeds per cell. At p = 0 the deepest circuit has the lowest loss; at p = 2 % it has the highest loss among the circuits that learn (L ≥ 2).*

### Noise-induced gradient decay follows the Pauli-weight prediction

![Left: ratio of noisy to noiseless gradient magnitude versus depth; right: effective number of damping factors versus depth with reference lines](plots/gradient_vs_noise_depth_random.png)

*Random parameters, 4 qubits, local cost, 100 samples per point. Right panel: the measured k<sub>eff</sub> follows the k = 3.01·L line, the mean weight of a random Pauli string on 4 qubits, rather than the single-qubit bound k = L.*

### The classical baseline is more accurate and faster

![Per-seed test accuracy, test loss and training time for the MLP and the QNN with and without noise](plots/classical_vs_quantum_accuracy.png)

*Dots are individual seeds; diamonds are mean ± std. Training time is wall-clock simulation time on a CPU (log scale).*

All 22 figures (PNG and PDF) are in [`plots/`](plots/).

## Experimental setup

| Component | Description |
|---|---|
| **Dataset** | Breast Cancer Wisconsin (Diagnostic), shipped with scikit-learn: 569 samples, 30 features, 62.7 % benign. Stratified 80/20 split (455 / 114) per seed → standardization → PCA to *n* components → min–max scaling to [0, π]. All transformations are fitted on the training set only (checked automatically). |
| **QNN** | Angle encoding RY(*x*ᵢ), then *L* layers of [RY(θ), RZ(θ) on every qubit → ring of CNOTs → optional noise], read-out ⟨Z₀⟩, *p*(y = 1) = (1 + ⟨Z₀⟩)/2. Parameters: *n* × *L* × 2, initialized uniformly in [0, 2π). Exact expectation values (no shot noise). |
| **Classical baseline** | MLP *n* → 4 (tanh) → 1 (sigmoid), Xavier initialization. 25 parameters for *n* = 4, versus 24 for the QNN with *n* = 4, *L* = 3. |
| **Training** (identical for both) | One shared loop: binary cross-entropy, Adam (lr 0.05, β = 0.9 / 0.999), 30 epochs, batch size 32, seeds 0–4. A seed fixes the split, the initialization and the batch order, so every model comparison is paired. |
| **Noise model** | PennyLane `default.mixed` (density matrix); `DepolarizingChannel(p)` on every qubit after every layer; encoding and read-out are noiseless. *p* is a parameter of this mathematical model, **not** the error rate of a real processor. |
| **Circuit depth** | *L* ∈ {1, 2, 3, 4, 6, 8} for training; *L* up to 20 for gradient-scaling studies. |
| **Qubit count** | *n* ∈ {2, 4, 6, 8} without noise. Noisy experiments use *n* = 4 only: density-matrix simulation scales as 4ⁿ, and one noisy training run would take ~45 min at *n* = 6 and many hours at *n* = 8. |
| **Evaluation** | Test accuracy and BCE loss; gradient magnitude at initialization and during training; mean, std and 95 % CI over 5 seeds; paired *t*-tests; OLS for the noise × depth interaction; log-linear fits for exponential scaling. "Substantial degradation" was pre-specified as a ≥ 2 pp accuracy drop with paired *p* < 0.05. |

**What could not be made identical for the two models.** The initialization differs (angles are periodic, so the QNN uses a uniform distribution; the MLP uses Xavier). The MLP has a bias and a free logit scale, while the QNN output (1 + ⟨Z₀⟩)/2 has none. Depolarizing noise exists only for the QNN, so noise sensitivity is additionally compared with identical Gaussian noise on the *inputs*. QNN training time is simulation time on a CPU.

### Experiments

| ID | Command | What it does | Runs / samples | Wall time* |
|---|---|---|---|---|
| A | `classical` | MLP, *n* = 2, 4, 6, 8 | 20 runs | 8 s |
| B | `depth` | QNN, 4 qubits, *L* = 1–8, noiseless | 30 runs | 110 s |
| C | `noise` | QNN, 4 qubits, *L* = 3, *p* = 0–10 % | 35 runs | 757 s |
| D | `noise_depth` | *L* = 1–8 × *p* = 0–2 % | 150 runs (100 new) | 3 236 s |
| E | `qubits` | QNN, *n* = 2–8, *L* = 3, noiseless | 20 runs (15 new) | 84 s |
| BP | `barren` | gradients at random θ, *n* = 2–8 × *L* = 1–20 × local/global cost | 56 × 200 samples | 215 s |
| BPN | `barren_noise` | gradients at random θ under noise, *n* = 4 | 49 × 100 samples | 153 s |
| R | `robustness` | trained MLP vs QNN under Gaussian input noise | 60 × 20 draws | 8 s |

\*AMD Ryzen 5 5600H, 6 worker processes, mains power. Overlapping configurations are trained once and shared between experiments.

## Pipeline

```mermaid
flowchart LR
    A["Breast Cancer<br/>Wisconsin (569 × 30)"] --> B["Stratified split<br/>80 / 20 per seed"]
    B --> C["StandardScaler → PCA(n)<br/>→ scale to [0, π]<br/>(fit on train only)"]
    C --> D["QNN<br/>RY(x) → L × [RY, RZ, CNOT ring, noise]<br/>→ ⟨Z₀⟩"]
    C --> E["MLP<br/>n → 4 tanh → 1 sigmoid"]
    D --> F["Shared training loop<br/>BCE · Adam · 30 epochs · 5 seeds"]
    E --> F
    F --> G["results/*.csv<br/>runs, histories, gradients"]
    G --> H["analysis.py<br/>paired t-tests, CIs, OLS, fits"]
    G --> I["plots.py<br/>22 figures"]
    H --> J["REPORT.md → PDF paper"]
    I --> J
```

![Circuit diagram of one QNN layer for four qubits](plots/circuit_diagram.png)

*One layer (L = 1) of the QNN for n = 4, drawn by PennyLane from the code used in the experiments.*

## Installation

Python 3.14.0 on Windows 11 is the only tested configuration. The pinned versions of NumPy (2.5.5) and SciPy (1.18.1) require **Python ≥ 3.12**; 3.12 and 3.13 should work but have not been verified.

```bash
git clone https://github.com/waxyfx/QNN.git
cd QNN
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt          # direct dependencies, pinned
# or, for the exact environment used for the results (all 38 packages pinned):
pip install -r requirements-lock.txt
```

> **Windows note.** Create the virtual environment on a short path. If the path exceeds 260 characters, Pillow (a matplotlib dependency) fails with `ImportError: DLL load failed … _imaging`.

## Quick start

```bash
python main.py --experiment smoke      # validation checks + 2-epoch smoke training (~10 s)
python main.py --experiment audit      # verify the stored results; retrains one run bit-exactly (~10 s)
python main.py --experiment analysis   # recompute all statistics from results/ (~5 s)
python main.py --experiment plots      # regenerate all figures from results/ (~10 s)
```

The repository already contains every result, so the analysis, figures and paper can be regenerated without re-running any experiment.

## Reproducing the experiments

```bash
python main.py --experiment all        # every experiment, in order (~1.5 h on 6 cores)
python main.py --experiment noise      # a single experiment; see the table above for names
python main.py --experiment all --workers 4
```

- **Resumable.** Each training run is appended to `results/runs.csv` as soon as it finishes; a restarted command skips completed configurations.
- **Re-running an experiment** (for example, after a corrupted timing measurement): `python main.py --experiment noise --rerun "reason"`. The previous rows are moved, not deleted, to `results/superseded_runs.csv` with the reason, and the new results are compared with them.
- **Determinism.** A fixed seed gives bit-identical results; one BLAS thread is used per worker. Retraining all 35 runs of experiment C, and a fresh install from `requirements.txt` that retrained experiments A and B (50 runs), reproduced every stored metric with a difference of exactly 0.
- **Tests.** `pip install -r requirements-dev.txt`, then `python -m pytest` (~15 s). The suite runs the validation checks, the audit, and recomputes every headline number quoted in this README and in the paper.
- **Paper.** `pip install -r requirements-paper.txt`, then `python build_paper.py` rebuilds the PDF from `REPORT.md`. This requires a Chromium-based browser (Microsoft Edge, Google Chrome or Chromium) for headless printing.

> **Run log.** The first execution of experiment C coincided with the laptop running on battery and entering Modern Standby. Its accuracy and loss were unaffected, but its training times were not valid. The experiment was re-run with `--rerun`; the superseded rows are kept in `results/superseded_runs.csv`, and the run logs are in `results/logs/`.

## Repository structure

```
QNN/
├── README.md                     this page
├── REPORT.md                     paper source (Markdown)
├── Research_Paper_QNN_Noise_and_Circuit_Depth.pdf
├── CITATION.cff                  citation metadata
├── LICENSE                       MIT (code)
├── LICENSE-CC-BY-4.0.md          CC BY 4.0 (paper, figures, data)
├── requirements.txt              direct dependencies (pinned)
├── requirements-lock.txt         full environment used for the results
├── requirements-dev.txt          + pytest
├── requirements-paper.txt        + Markdown (PDF build)
│
├── main.py                       command-line entry point
├── config.py                     all experimental parameters
├── data.py                       dataset loading and preprocessing
├── quantum_model.py              QNN (PennyLane)
├── classical_model.py            MLP baseline
├── training.py                   shared training loop and Adam
├── metrics.py                    loss, accuracy, statistics
├── experiments.py                experiments A–E, BP, BPN, R; resume and --rerun
├── analysis.py                   statistical analysis
├── plots.py                      figures
├── checks.py                     validation checks and result audit
├── build_paper.py                REPORT.md → PDF
│
├── tests/                        pytest suite (checks + reported numbers)
├── results/
│   ├── runs.csv                  one row per training run (200 runs)
│   ├── training_history.csv      per-epoch learning curves
│   ├── <experiment>_results.csv  per-seed rows of each experiment
│   ├── <experiment>_summary.csv  mean / std / count / 95 % CI per configuration
│   ├── barren_*_samples.csv      per-sample gradients (16 100 samples)
│   ├── analysis_*.csv, analysis_summary.txt   statistical tests and fits
│   ├── superseded_runs.csv       rows replaced by --rerun (with reason)
│   ├── params/                   trained parameters (.npy)
│   ├── logs/                     console logs of the runs
│   └── environment.json, timings.json
└── plots/                        22 figures, PNG and PDF
```

The modules are kept as a flat set of scripts in the repository root. They import each other directly (`import config`) and are run as `python main.py`. Moving them into a package would change every import and command without changing what the code does.

## Limitations

- **Simulation, not hardware.** Circuits are simulated exactly; real devices add shot noise, read-out errors, crosstalk and drift. Training times are simulation times.
- **Simplified noise model.** One single-qubit depolarizing channel per qubit per layer. Real noise is gate-dependent (two-qubit gates are typically much noisier), includes amplitude damping and dephasing, and can be correlated.
- **Few qubits.** Noisy experiments use 4 qubits; noiseless ones use at most 8. Barren-plateau scaling rests on four values of *n* and cannot establish asymptotic behaviour.
- **One small, easy dataset.** 114 test samples (1 sample = 0.88 pp); the task is nearly linearly separable. Because PCA keeps *n* components, "more qubits" also means "more input features", which confounds the qubit experiment.
- **Five seeds.** Confidence intervals are wide (±2–5 pp for accuracy); tests have low power; there is no correction for multiple comparisons. The OLS interaction model uses classical standard errors, so its *p*-values are indicative.
- **Fixed design choices.** One ansatz, one encoding, one learning rate and one epoch budget for every configuration; no per-model hyper-parameter tuning.
- **Pre-specified, not pre-registered.** Hypotheses and the noise-degradation criterion were written before the corresponding results were seen, but there is no public time-stamped record of them.

## Future research directions

- Data re-uploading, to raise the frequency content of the QNN's function class, which plausibly limits accuracy here.
- Gate-level and hardware-calibrated noise models with shot noise.
- Trajectory or tensor-network simulation, to extend noisy experiments beyond 4 qubits.
- Ansätze with genuinely local light cones, to test the local-cost prediction of Cerezo et al. (2021).
- Harder, non-linearly-separable datasets, and per-model hyper-parameter tuning.

## Citation

If you use this code or these results, please cite the archived version on Zenodo. Citation metadata is in [`CITATION.cff`](CITATION.cff), and GitHub's "Cite this repository" button uses it.

- **Version 1.0.0:** [doi:10.5281/zenodo.24864893](https://doi.org/10.5281/zenodo.24864893)
- **All versions** (always resolves to the latest): [doi:10.5281/zenodo.24864892](https://doi.org/10.5281/zenodo.24864892)

```bibtex
@software{serik_qnn_2026,
  author    = {Serik, Milis},
  title     = {Quantum Noise, Circuit Depth and Trainability of a Variational Quantum Classifier},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24864893},
  url       = {https://doi.org/10.5281/zenodo.24864893}
}
```

**Key references.** McClean et al., *Nat. Commun.* 9, 4812 (2018), [doi:10.1038/s41467-018-07090-4](https://doi.org/10.1038/s41467-018-07090-4) · Cerezo et al., *Nat. Commun.* 12, 1791 (2021), [doi:10.1038/s41467-021-21728-w](https://doi.org/10.1038/s41467-021-21728-w) · Wang et al., *Nat. Commun.* 12, 6961 (2021), [doi:10.1038/s41467-021-27045-6](https://doi.org/10.1038/s41467-021-27045-6). The full bibliography is in the paper.

## AI assistance

The author defined the research questions, the experimental factors and their ranges, the baseline and the statistical and integrity requirements, and directed the work in stages. The code, experiments, analysis, figures and manuscript were produced with the assistance of an AI system (Claude, Anthropic) under the author's direction. All numbers are produced by the code in this repository, and `tests/test_reported_numbers.py` recomputes every reported value from the stored results. See the "AI Assistance Disclosure" section of the paper.

## License

Code is released under the [MIT License](LICENSE). The paper, figures and result data (`REPORT.md`, the PDF, `plots/`, `results/`) are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Both permit reuse, including commercial reuse, provided the original is credited.
