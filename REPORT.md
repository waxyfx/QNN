# Depolarizing Noise, Circuit Depth and Qubit Count in the Training of a Variational Quantum Classifier: A Reproducible Simulation Study

<div align="center"><b>Milis Serik</b><br>Independent researcher<br><br>DOI: https://doi.org/10.5281/zenodo.24864893 · Version 1.0.0<br>Code and data: https://github.com/waxyfx/QNN</div>

**Keywords:** quantum machine learning; variational quantum circuits; quantum neural networks; barren plateaus; noise-induced barren plateaus; depolarizing noise; trainability; classical baseline

*All results were produced by classical simulation (PennyLane 0.45.1) on a laptop CPU. No quantum hardware was used. Every number in this document is read from the CSV files in `results/`; every figure is generated from those files by `plots.py`.*

---

## Abstract

**Problem.** Variational quantum classifiers (often called quantum neural networks, QNNs) are leading candidates for near-term quantum machine learning, but their training can be hindered by hardware noise and by vanishing gradients (barren plateaus). How circuit depth, noise strength and register size interact on a concrete learning task is less often measured than it is asserted.
**Method.** We trained a hardware-efficient QNN (angle encoding, *L* layers of RY–RZ rotations and a ring of CNOTs, read-out ⟨Z₀⟩) on the Breast Cancer Wisconsin dataset reduced by PCA to *n* features, and compared it with a classical multilayer perceptron (MLP) with a matching parameter count (25 vs 24), the same data splits, loss, optimizer, learning rate, epochs and batch size. Depolarizing noise was simulated with density matrices.
**Experiment.** 200 training runs (5 seeds per configuration) covered depth *L* ∈ {1,…,8}, noise *p* ∈ [0, 10 %], and *n* ∈ {2, 4, 6, 8}; 16 100 additional gradient samples at random parameters probed barren-plateau scaling for *n* ≤ 8 and *L* ≤ 20.
**Main results.** Test accuracy rose from 66.8 % (*L* = 1, barely above the 63.2 % majority baseline) to 89.1 % (*L* = 2) and then stayed flat up to *L* = 8; no depth in this range was better or worse than *L* = 2 with statistical significance. Accuracy was unaffected by *p* ≤ 2 %, fell by 1.9 percentage points (pp) at 5 % and by 5.8 pp at 10 %. Test loss rose significantly already at *p* = 0.1 %, and its increase grew with depth (noise × depth interaction +0.0072 nats per layer per percent of noise, *p* < 10⁻⁵). Gradients at random parameters decayed as (1 − 4*p*/3)<sup>*k*</sup>, with *k* growing by ≈ 3.0 per layer—the mean Pauli weight on four qubits—which is the quantitative signature of the noise-induced barren-plateau mechanism. Without noise, gradient variance fell as ≈ 2<sup>−0.95*n*</sup> for both the "local" and the global cost, and the cost variance matched the Haar value 1/(2ⁿ + 1) within a factor 0.89–1.19 for *L* ≥ 12. The MLP outperformed the QNN in every configuration (96.5 % vs 88.6 %, Δ = 7.9 ± 3.9 pp, *p* = 0.005).
**Conclusion.** On this task, moderate depth (two layers) is sufficient, additional depth brings no measurable accuracy gain, and under noise it increases loss and suppresses gradients in proportion to depth × noise. The gradient scaling we observe is consistent with barren-plateau theory over the small range we could simulate, but it does not prove asymptotic behaviour. We find no evidence of a quantum advantage.

---

## 1. Introduction

Quantum machine learning (QML) asks whether parameterized quantum circuits can serve as trainable models [1, 4]. In the variational paradigm, a quantum circuit with tunable rotation angles produces an expectation value, a classical optimizer updates the angles, and the loop repeats [1, 5]. Such hybrid models are attractive for noisy intermediate-scale quantum (NISQ) devices [2] because they use short circuits and delegate optimization to classical hardware.

Two obstacles are widely discussed.

1. **Noise.** Physical qubits decohere. Each noisy operation contracts the quantum state towards the maximally mixed state, so the model output and its gradients shrink. Wang et al. proved that for local Pauli noise the gradient vanishes exponentially in circuit depth—a *noise-induced barren plateau* (NIBP) [8].
2. **Trainability.** Even without noise, McClean et al. showed that for sufficiently random circuits (unitary 2-designs) the variance of the gradient decays exponentially with the number of qubits—a *barren plateau* (BP) [6]. Cerezo et al. showed that whether shallow circuits suffer from BPs depends on the cost function: global observables do, local ones need not [7].

Both effects push against the intuition that a deeper circuit is a more expressive and therefore better model. The aim of this study is to *measure*—rather than assume—how depth, noise and qubit count change accuracy, loss and gradient magnitude for a concrete binary classification task, and to compare the QNN honestly with a classical neural network of the same size.

## 2. Related Work

**Variational classifiers.** Mitarai et al. introduced quantum circuit learning with angle-encoded inputs and gradient-based training [4]; Schuld et al. formulated circuit-centric classifiers [5]; Havlíček et al. demonstrated quantum feature-space classifiers on hardware [3]. Cerezo et al. review variational quantum algorithms, including their trainability problems [1].

**Expressivity of encodings.** Schuld, Sweke and Meyer showed that a model whose inputs are encoded once by Pauli rotations is a trigonometric polynomial of degree one in each input, regardless of the trainable part [9]. This limits what a single-encoding QNN can represent and is relevant to the accuracy ceiling we observe.

**Barren plateaus.** McClean et al. [6] established exponential concentration of gradients for 2-design circuits; Cerezo et al. [7] related the effect to the locality of the cost; Holmes et al. connected it to ansatz expressibility [10]; Sim et al. introduced expressibility measures for parameterized circuits [11]. Wang et al. [8] proved that local Pauli noise causes gradients to decay exponentially with depth, independently of the parameter initialization.

**Gap addressed here.** These results are mainly theoretical or use synthetic cost functions. We provide an end-to-end, seed-replicated measurement on a real dataset that ties all three factors (depth, noise, qubits) to both trainability metrics (gradients) and task metrics (accuracy, loss), with a matched classical baseline, and we release every intermediate result.

## 3. Theoretical Background

### 3.1 Quantum neural networks

A QNN with *n* qubits maps an input **x** to

$$f_{\theta}(\mathbf{x}) = \langle 0|^{\otimes n}\, S(\mathbf{x})^{\dagger}\, U(\theta)^{\dagger}\, O\, U(\theta)\, S(\mathbf{x})\, |0\rangle^{\otimes n}$$

where *S*(**x**) encodes the data, *U*(θ) is the trainable circuit, and *O* is a measured observable with eigenvalues ±1. For binary classification we use *O* = *Z*₀ and the class-1 probability

$$p_{\theta}(y=1\,|\,\mathbf{x}) = \frac{1 + f_{\theta}(\mathbf{x})}{2}.$$

Training minimizes the binary cross-entropy

$$\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\left[\,y_i \log p_{\theta}(\mathbf{x}_i) + (1-y_i)\log\left(1-p_{\theta}(\mathbf{x}_i)\right)\right].$$

On hardware, ∂*f*/∂θ is estimated with the parameter-shift rule [4]; in simulation it can be computed exactly by automatic differentiation, as done here.

### 3.2 Variational quantum circuits

The trainable part is a stack of *L* identical layers ("depth"), each made of single-qubit rotations with free angles followed by entangling gates. With one round of RY(*xᵢ*) encoding, *f*<sub>θ</sub> is a degree-1 trigonometric polynomial in each *xᵢ* [9]: deeper *U*(θ) re-mixes the same Fourier components but does not add new frequencies.

### 3.3 Depolarizing noise

The single-qubit depolarizing channel with error probability *p* is

$$\mathcal{D}_{p}(\rho) = (1-p)\,\rho + \frac{p}{3}\left(X\rho X + Y\rho Y + Z\rho Z\right).$$

In the Heisenberg picture it leaves the identity unchanged and damps every non-identity Pauli operator by the same factor:

$$\mathcal{D}_{p}^{\dagger}(P) = \left(1 - \frac{4p}{3}\right) P, \qquad P \in \{X, Y, Z\}.$$

A Pauli string of weight *w* passing through one layer of single-qubit channels is therefore damped by (1 − 4*p*/3)<sup>*w*</sup>. Propagating the measured observable backwards through *L* noisy layers multiplies its components by one such factor per layer and per qubit on which they act; this is the mechanism behind the NIBP bound of Wang et al. [8]. If the circuit scrambles the observable into a uniformly random Pauli string on *n* qubits, the mean weight per layer is

$$\bar{w}(n) = \frac{3n}{4}\cdot\frac{4^{n}}{4^{n}-1},$$

which equals 3.01 for *n* = 4. We use this as a reference rate for the measured gradient damping.

### 3.4 Barren plateaus

If the ensemble {*U*(θ)} forms a unitary 2-design, then E[∂*C*] = 0 and Var[∂*C*] vanishes exponentially in *n* [6]. For a Haar-random unitary and a traceless observable with *O*² = *I*, the cost itself concentrates as

$$\mathrm{Var}_{U}\left[\langle O \rangle\right] = \frac{1}{2^{n}+1}.$$

Cerezo et al. [7] proved that for shallow (*L* = O(log *n*)) circuits a local cost avoids exponential decay, whereas a global cost does not. "Local" must be judged after the observable has been propagated through the entangling gates: a ring of CNOTs can turn a single-qubit observable into a high-weight one within one layer (Section 9.4).

## 4. Research Questions and Hypotheses

**Main research question.** How do increasing circuit depth and quantum noise affect a QNN's ability to learn?

Sub-questions: (Q1) At which noise level does performance start to degrade substantially? (Q2) How does the number of qubits affect training? (Q3) How does depth affect gradient magnitude? (Q4) Are there signs of vanishing gradients or barren plateaus? (Q5) Is there an optimal depth range beyond which more depth hurts? (Q6) How robust is the QNN to noise compared with a classical neural network?

The hypotheses below were written in the project notes before any experiment was run and were not changed afterwards. They were not formally pre-registered: no time-stamped public record of them exists, so this statement cannot be independently verified.

**Table 1.** Pre-specified hypotheses and their falsification criteria.

| | Hypothesis | Falsified if |
|---|---|---|
| H1 | Accuracy increases from *L* = 1 to a moderate depth and then plateaus; mean \|∇\| decreases with depth | accuracy rises monotonically up to *L* = 8, or \|∇\| does not decrease |
| H2 | Accuracy is essentially unchanged for *p* ≤ 0.5 % and drops noticeably for *p* ≥ 2–5 %; \|∇\| decays roughly as (1 − 4*p*/3)<sup>*L*</sup> | no dependence on *p*, or decay inconsistent with this form |
| H3 | The deeper the circuit, the more noise hurts | deep and shallow circuits degrade equally at *p* = 1 % |
| H4 | Var(∂*C*/∂θ) decreases with *n*; for a local cost at small depth the decrease is weak, not exponential | (existence check) |
| H5 | An MLP with the same number of parameters achieves accuracy at least as high as the QNN and trains much faster | the QNN is significantly better across seeds |

## 5. Methodology

### 5.1 Dataset and preprocessing

We use the Breast Cancer Wisconsin (Diagnostic) dataset [12] as distributed with scikit-learn [15]: 569 samples, 30 real-valued features, 212 malignant and 357 benign cases (62.7 % class 1). It was chosen because it is real (not synthetic), small enough for density-matrix simulation, and its 30 features can be compressed by PCA to exactly *n* components—one per qubit—which makes the qubit-count experiment meaningful.

For each seed: stratified 80/20 split (455 train / 114 test) → standardization → PCA to *n* components → min–max scaling to [0, π] (test values clipped to [0, π]). **All transformations are fitted on the training set only.** An automated check confirms that each training feature spans exactly [0, π], which can only hold if the scaler never saw the test set. The interval [0, π] is used because RY(*x*)|0⟩ = cos(*x*/2)|0⟩ + sin(*x*/2)|1⟩ is one-to-one on it.

**Majority-class baseline.** Always predicting class 1 gives 63.16 % test accuracy for every seed (identical across seeds because of stratification). A model near this value has learned nothing.

### 5.2 QNN architecture

![Figure 1. One layer (L = 1) of the QNN for n = 4, drawn by PennyLane from the code used in the experiments. The block RY(θ)–RZ(θ)–CNOT ring–depolarizing channel D_p is repeated L times; the encoding RY(xᵢ) appears once; the read-out is ⟨Z₀⟩. The number of trainable parameters is n × L × 2 (verified programmatically for every run). Parameters are initialized uniformly between 0 and 2π. Expectation values are exact (no shot noise).](plots/circuit_diagram.png)

### 5.3 Classical baseline

An MLP *n* → 4 (tanh) → 1 (sigmoid). For *n* = 4 it has 4·4 + 4 + 4 + 1 = 25 parameters versus 24 for the QNN with *n* = 4, *L* = 3. Weights use Xavier initialization N(0, 1/fan-in); biases start at zero.

### 5.4 Training protocol (identical for both models)

Both models are trained by the same function (`training.py`): binary cross-entropy (probabilities clipped to [10⁻⁷, 1 − 10⁻⁷]), Adam [14] (learning rate 0.05, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸; a single hand-written implementation shared by both models), 30 epochs, batch size 32 (15 steps per epoch, 450 steps in total), seeds 0–4. A seed fixes the data split, the initial parameters and the mini-batch order, so for a given seed the MLP and the QNN see exactly the same data, and every model comparison is paired.

**Elements that could not be made identical.** (i) Initialization: angles are periodic, so the QNN uses U[0, 2π); the MLP uses Xavier. (ii) Output head: the MLP has a bias and an unconstrained logit scale; the QNN output (1 + ⟨Z₀⟩)/2 has no trainable scale. (iii) Hardware noise exists only for the QNN; to compare noise sensitivity fairly, both models were also exposed to identical Gaussian noise on their *inputs* (Section 7.7). (iv) QNN training time is the time to *simulate* the circuit on a CPU and says nothing about a physical device.

### 5.5 Noise model

Noisy circuits are simulated with PennyLane's `default.mixed` device (density matrices, 4ⁿ entries). A `DepolarizingChannel(p)` acts on **every qubit after every layer** (after the CNOT ring); encoding and read-out are noiseless. *p* is a parameter of this mathematical model and **does not correspond to the error rate of any particular processor**; real devices also exhibit amplitude damping (T₁), dephasing (T₂), read-out errors, correlated errors, and two-qubit gate errors that are typically much larger than single-qubit ones. Noiseless runs use `default.qubit` (state vector). At *p* = 0 the two simulators agree to 5·10⁻¹⁶ in outputs and gradients, and 35 retrained noise runs reproduced the earlier results exactly (Section 6.3).

### 5.6 Metrics

* Test accuracy and test BCE (nats) after 30 epochs; train accuracy and train BCE.
* `grad_init` = mean over parameters of |∂ℒ/∂θₖ| at initialization, computed on the full training set—a trajectory-independent measure of trainability.
* `gradient_mean` = mean over the 450 training steps of the same quantity computed on each mini-batch.
* Training time: wall-clock seconds, including per-epoch test evaluation, measured while six runs executed in parallel (one per CPU core).
* Barren-plateau experiments (no training): for random θ ~ U[0, 2π) and random **x** ~ U[0, π]ⁿ, the cost *C* = ⟨Z₀⟩ ("local") or *C* = ⟨Z₀Z₁⋯Z<sub>n−1</sub>⟩ ("global"); we report Var(*C*), mean |∂*C*/∂θ| and Var(∂*C*/∂θ) pooled over all parameters and samples (since E[∂*C*] ≈ 0, Var ≈ E[(∂*C*)²]).

### 5.7 Statistical analysis

For every configuration we report the mean, the sample standard deviation (ddof = 1) over 5 seeds and the half-width of the 95 % confidence interval of the mean, *t*₀.₉₇₅,₄ · s/√5 = 1.24 s. This interval assumes approximately normal per-seed outcomes, which cannot be verified with five samples; it should be read as indicative. Model and configuration comparisons use paired *t*-tests over seeds (same split for both arms). With five pairs the tests have low power: *p* ≥ 0.05 means "no difference detected", not "no difference". **Substantial degradation** due to noise was defined as a drop of the mean test accuracy by at least 2 pp relative to *p* = 0 **and** a paired *p* < 0.05. This criterion was written into the analysis code while experiment C was still running; at that time only a few runs at *p* ≤ 0.5 % had completed (none at the levels where degradation later appeared), and it was not formally pre-registered. The noise × depth interaction is estimated by ordinary least squares, *y* = *b*₀ + *b*₁*L* + *b*₂*p* + *b*₃*L*·*p* + seed fixed effects, with classical standard errors (independent, homoscedastic residuals assumed); its *p*-values are therefore indicative. Exponential scaling is assessed by linear regression of log(*y*) on *n*.

## 6. Experimental Setup

### 6.1 Experiments

**Table 2.** Experiment grid. All training experiments use 5 seeds; times are wall-clock with 6 parallel worker processes.

| ID | Purpose | Configurations | Simulator | Runs / samples | Wall time |
|---|---|---|---|---|---|
| A | Classical baseline | MLP, *n* ∈ {2,4,6,8} | — | 20 runs | 8 s |
| B | Depth | *n* = 4, *L* ∈ {1,2,3,4,6,8}, *p* = 0 | default.qubit | 30 runs | 110 s |
| C | Noise | *n* = 4, *L* = 3, *p* ∈ {0, 0.1, 0.5, 1, 2, 5, 10} % | default.mixed | 35 runs | 757 s* |
| D | Noise × depth | *n* = 4, *L* ∈ {1,…,8} × *p* ∈ {0, 0.1, 0.5, 1, 2} % | mixed (*p* = 0: qubit) | 150 (100 new) | 3 236 s |
| E | Qubits | *n* ∈ {2,4,6,8}, *L* = 3, *p* = 0 | default.qubit | 20 (15 new) | 84 s |
| BP | Barren plateau | *n* ∈ {2,4,6,8} × *L* ∈ {1,2,4,8,12,16,20} × {local, global} | default.qubit | 56 × 200 samples | 215 s |
| BPN | Noisy gradients | *n* = 4, *L* ∈ {1,…,20} × *p* ∈ {0,…,10} % | default.mixed | 49 × 100 samples | 153 s |
| R | Input-noise robustness | trained MLP and QNN (*n* = 4, *L* = 3), σ ∈ {0,…,0.5} | default.qubit | 60 evaluations × 20 draws | 8 s |

\*The first execution of C took 17 334 s because the laptop entered Modern Standby and ran on battery during it; its timings were invalid. The experiment was re-run on mains power; the superseded rows are kept in `results/superseded_runs.csv`. Overlapping configurations (e.g. *n* = 4, *L* = 3, *p* = 0 in B and E) are trained once and shared.

### 6.2 Computational constraints

Density-matrix simulation costs O(4ⁿ) memory per sample instead of O(2ⁿ). A benchmark of one training step (batch of 32, forward + backward) took 0.40 s for *n* = 4, *L* = 3 with noise, 5.9 s for *n* = 6, *L* = 3, and did not finish within several minutes for *n* = 8. A single noisy training run would therefore take ~45 min at *n* = 6 and many hours at *n* = 8. **Noisy experiments were consequently restricted to *n* = 4**; the qubit-count experiment E was run noiselessly for *n* = 2–8. This is a computational limitation, not a choice based on results.

### 6.3 Software, hardware and reproducibility

Python 3.14.0, PennyLane 0.45.1 [13], NumPy 2.5.5, scikit-learn 1.9.1, pandas 3.1.1, SciPy 1.18.1, autograd 1.8.0, matplotlib 3.11.2; Windows 11 Pro 10.0.26200; AMD Ryzen 5 5600H (6 cores / 12 threads); one BLAS thread per worker. Automated checks (`checks.py`) verify data shapes, absence of NaN/Inf, parameter counts, probability ranges, simulator equivalence, the depolarizing channel (⟨Z⟩ = 1 − 4*p*/3 on |0⟩), and bit-exact reproducibility for a fixed seed. Re-running experiment C reproduced all 35 runs with a maximum absolute difference of exactly 0 in accuracy, loss and gradients.

## 7. Results

This section reports **observations** only; statistical tests follow in Section 8 and interpretation in Section 9.

### 7.1 Overview

**Table 3.** Main results (mean ± sample std over 5 seeds; "CI" is the 95 % CI half-width of the mean accuracy). Gradient = mean |∂ℒ/∂θ| at initialization. Time in seconds (6 parallel workers).

| Model | *n* | *L* | *p* | Params | Test accuracy | CI | Test loss | Gradient | Time |
|---|---|---|---|---|---|---|---|---|---|
| Majority class | — | — | — | 0 | 63.2 % | — | — | — | — |
| MLP | 2 | — | — | 17 | 94.7 ± 1.1 % | 1.3 | 0.149 ± 0.052 | 0.078 | 0.8 |
| MLP | 4 | — | — | 25 | **96.5 ± 1.5 %** | 1.9 | **0.096 ± 0.032** | 0.033 | 0.8 |
| MLP | 6 | — | — | 33 | 96.8 ± 1.3 % | 1.7 | 0.089 ± 0.036 | 0.094 | 0.8 |
| MLP | 8 | — | — | 41 | 97.2 ± 1.4 % | 1.8 | 0.087 ± 0.031 | 0.042 | 0.7 |
| QNN | 4 | 1 | 0 | 8 | 66.8 ± 3.5 % | 4.3 | 0.616 ± 0.019 | 0.021 | 6.9 |
| QNN | 4 | 2 | 0 | 16 | 89.1 ± 1.5 % | 1.8 | 0.374 ± 0.019 | 0.052 | 12.0 |
| QNN | 4 | 3 | 0 | 24 | **88.6 ± 2.3 %** | 2.9 | **0.360 ± 0.017** | 0.035 | 16.4 |
| QNN | 4 | 4 | 0 | 32 | 88.8 ± 3.8 % | 4.7 | 0.357 ± 0.019 | 0.029 | 20.9 |
| QNN | 4 | 6 | 0 | 48 | 90.2 ± 4.2 % | 5.3 | 0.354 ± 0.014 | 0.041 | 29.9 |
| QNN | 4 | 8 | 0 | 64 | 90.2 ± 3.9 % | 4.8 | 0.351 ± 0.014 | 0.059 | 39.0 |
| QNN | 2 | 3 | 0 | 12 | 88.6 ± 2.1 % | 2.6 | 0.362 ± 0.018 | 0.053 | 8.1 |
| QNN | 6 | 3 | 0 | 36 | 88.8 ± 4.2 % | 5.2 | 0.364 ± 0.010 | 0.016 | 25.6 |
| QNN | 8 | 3 | 0 | 48 | 88.2 ± 1.8 % | 2.3 | 0.375 ± 0.024 | 0.009 | 54.0 |
| QNN | 4 | 3 | 0.1 % | 24 | 88.4 ± 2.4 % | 3.0 | 0.362 ± 0.016 | 0.035 | 130.8 |
| QNN | 4 | 3 | 0.5 % | 24 | 87.9 ± 3.1 % | 3.8 | 0.372 ± 0.016 | 0.033 | 135.6 |
| QNN | 4 | 3 | 1 % | 24 | 88.6 ± 2.2 % | 2.7 | 0.383 ± 0.016 | 0.031 | 135.9 |
| QNN | 4 | 3 | 2 % | 24 | 88.8 ± 2.5 % | 3.1 | 0.406 ± 0.016 | 0.028 | 131.1 |
| QNN | 4 | 3 | 5 % | 24 | 86.7 ± 2.5 % | 3.1 | 0.453 ± 0.009 | 0.020 | 132.2 |
| QNN | 4 | 3 | 10 % | 24 | 82.8 ± 1.9 % | 2.4 | 0.530 ± 0.014 | 0.012 | 114.6 |

The noisy rows were simulated with `default.mixed`; the same configuration at *p* = 0 on `default.mixed` gives identical accuracy and loss and takes 93.2 s.

### 7.2 Circuit depth (experiment B)

![Figure 2. Test and train accuracy versus circuit depth for the noiseless 4-qubit QNN (mean ± std over 5 seeds). Orange line and band: MLP 4-4-1 (mean ± std). Dashed grey: majority-class baseline.](plots/accuracy_vs_depth.png)

* *L* = 1 reaches only 66.8 % test accuracy (train 66.0 %), 3.5 pp above the majority baseline.
* From *L* = 2 onward, test accuracy lies between 88.6 % and 90.2 %; train accuracy between 86.5 % and 88.7 %. Test accuracy exceeds train accuracy at every depth.
* Test loss decreases slowly and monotonically after *L* = 2: 0.374 → 0.360 → 0.357 → 0.354 → 0.351 (Figure 3).
* The seed-to-seed spread of accuracy grows with depth (std 1.5 pp at *L* = 2, 3.9–4.2 pp at *L* = 6–8).
* The initial gradient magnitude does not decrease with depth: 0.021, 0.052, 0.035, 0.029, 0.041, 0.059 for *L* = 1, 2, 3, 4, 6, 8 (Figure 4).
* Training time grows linearly with depth: 6.9 s at *L* = 1 to 39.0 s at *L* = 8 (Figure 5).

![Figure 3. Test and final train loss (binary cross-entropy, nats) versus depth, noiseless 4-qubit QNN.](plots/loss_vs_depth.png)

![Figure 4. Mean absolute gradient of the training loss versus depth: at initialization on the full training set (blue) and averaged over all training steps (green). Log scale.](plots/gradient_vs_depth.png)

![Figure 5. Wall-clock training time versus depth for the noiseless state-vector simulator and the density-matrix simulator with p = 1 % (6 runs in parallel).](plots/training_time_vs_depth.png)

### 7.3 Noise level (experiment C)

![Figure 6. Test accuracy versus depolarizing probability p for the 4-qubit, depth-3 QNN (mean ± std over 5 seeds), with the MLP and the majority baseline for reference.](plots/accuracy_vs_noise.png)

* Mean test accuracy is 88.6 % at *p* = 0 and stays within 87.9–88.8 % up to *p* = 2 %. It falls to 86.7 % at *p* = 5 % and 82.8 % at *p* = 10 %.
* Test loss increases monotonically with *p* at every level: 0.360, 0.362, 0.372, 0.383, 0.406, 0.453, 0.530 (Figure 7). Even at *p* = 10 % it remains below ln 2 = 0.693 (an uninformative predictor).
* The initial gradient decreases monotonically: 0.0353 → 0.0119 from *p* = 0 to 10 %, a factor of 3.0; the gradient averaged over training decreases from 0.0139 to 0.0054 (Figure 8).

![Figure 7. Test loss and final train loss versus noise level (4 qubits, L = 3). Dotted line: ln 2, the loss of a constant prediction p = 0.5.](plots/loss_vs_noise.png)

![Figure 8. Mean absolute gradient versus noise level (4 qubits, L = 3): at initialization (blue) and averaged over training (green). Log scale.](plots/gradient_vs_noise.png)

### 7.4 Noise × depth (experiment D)

![Figure 9. Mean test accuracy for every combination of depth and noise (4 qubits, 5 seeds per cell). The colour scale is fitted to L ≥ 2; the L = 1 row is off-scale.](plots/noise_depth_heatmap.png)

![Figure 10. Mean test loss (nats) for every combination of depth and noise.](plots/noise_depth_loss_heatmap.png)

* At *L* ≤ 4, accuracy varies by at most 1.1 pp across *p* ∈ [0, 2 %]. At *L* = 8 it falls from 90.2 % (*p* = 0) to 86.7 % (*p* = 2 %); at *L* = 6 from 90.2 % to 87.4 %.
* The loss increase from *p* = 0 to *p* = 2 % grows with depth: −0.001 (*L* = 1), +0.025 (*L* = 2), +0.046 (*L* = 3), +0.057 (*L* = 4), +0.087 (*L* = 6), +0.114 (*L* = 8) (Figure 10).
* At *p* = 0 the deepest circuit has the lowest loss (0.351, *L* = 8); at *p* = 2 % the deepest circuit has the highest loss among *L* ≥ 2 (0.465), and the minimum moves to *L* = 2 (0.399).
* The initial gradient at *p* = 2 % relative to *p* = 0 is 0.95, 0.82, 0.78, 0.73, 0.65, 0.49 for *L* = 1, 2, 3, 4, 6, 8 (Figure 11).

![Figure 11. Mean absolute gradient at initialization (log10, colour) for every combination of depth and noise.](plots/noise_depth_gradient_heatmap.png)

### 7.5 Gradients at random parameters under noise (experiment BPN)

![Figure 12. Left: ratio of the mean absolute gradient with noise to that without noise, versus depth, for random parameters (4 qubits, local cost, 100 samples per point). Right: effective number of damping factors k_eff defined by ratio = (1 − 4p/3)^k_eff, with reference lines k = L, k = 4L and k = 3.01·L.](plots/gradient_vs_noise_depth_random.png)

* At *p* = 10 % the gradient ratio falls from 0.87 (*L* = 1) to 0.046 (*L* = 8) and 3·10⁻⁴ (*L* = 20).
* *k*<sub>eff</sub> is exactly 1.000 at *L* = 1 and 4.000 at *L* = 2 for every *p*. For larger depths it is 10.0–10.2 (*L* = 4), 21.5–22.1 (*L* = 8), 33.5–34.3 (*L* = 12), 45.2–46.4 (*L* = 16) and 56.8–58.4 (*L* = 20); between *L* = 12 and *L* = 20 it grows by 3.01 per layer at *p* = 0.1 %.
* *k*<sub>eff</sub> is nearly independent of *p* (it varies by < 3 % between *p* = 0.1 % and 10 %).

### 7.6 Number of qubits (experiment E) and barren-plateau scaling (experiment BP)

![Figure 13. Test accuracy versus number of qubits (= number of PCA features) for the noiseless QNN with L = 3 and for the MLP n-4-1 (mean ± std over 5 seeds).](plots/accuracy_vs_qubits.png)

* QNN accuracy is flat in *n*: 88.6, 88.6, 88.8, 88.2 % for *n* = 2, 4, 6, 8. MLP accuracy increases slightly from 94.7 % to 97.2 %.
* The initial gradient of the trained model decreases with *n*: 0.053, 0.035, 0.016, 0.009, i.e. by a factor of 0.54 per two additional qubits (log-linear fit *R*² = 0.985; Figure 14).
* Training time grows from 8.1 s (*n* = 2) to 54.0 s (*n* = 8) (Appendix, Figure A2).

![Figure 14. Mean absolute gradient of the training loss versus number of qubits (L = 3, noiseless), at initialization and averaged over training. Log scale.](plots/gradient_vs_qubits.png)

![Figure 15. Variance of ∂C/∂θ over all parameters and 200 random (θ, x) samples versus number of qubits, for depths L = 1–20; local cost ⟨Z₀⟩ (left) and global cost ⟨Z₀Z₁⋯Z₍ₙ₋₁₎⟩ (right). Log scale.](plots/gradient_vs_qubits_barren.png)

* For every depth ≥ 2 and both costs, Var(∂*C*/∂θ) decreases by ≈ 3–4 × per two qubits; for *L* ≥ 4 the log₂-slope is between −0.94 and −0.98 per qubit (*R*² ≥ 0.999). For *L* = 1 the slopes are −0.82 (local) and −0.51 (global) (Table 7).
* For *L* ≥ 4 the local and global costs give practically the same variance (e.g. *n* = 8, *L* = 20: 1.91·10⁻³ vs 1.89·10⁻³).
* At fixed *n*, gradient magnitude does **not** decrease with depth; it *increases* from *L* = 1 or 2 and saturates after *L* ≈ 8–12 (Figure 16). For *n* = 8 (local cost) mean |∂*C*/∂θ| goes from 0.019 (*L* = 1) to 0.034 (*L* = 20).
* Var(*C*) for *L* ≥ 12 equals the Haar value 1/(2ⁿ + 1) within a factor 0.89–1.19 (mean 1.03) for all *n* and both costs (Figure 17). For the local cost at *L* = 1, Var(*C*) = 0.562, 0.112, 0.030, 0.0075 for *n* = 2, 4, 6, 8, close to 2<sup>−(n−1)</sup> = 0.5, 0.125, 0.031, 0.0078.

![Figure 16. Mean absolute gradient (± standard error of the mean over 200 samples) versus depth at random parameters, for n = 2–8. Log scale.](plots/gradient_vs_depth_barren.png)

![Figure 17. Variance of the local cost over random parameters and inputs versus n. Dashed: Haar-random value 1/(2ⁿ + 1). Dotted: analytic value (1/2)ⁿ⁻¹ for L = 1.](plots/cost_concentration_barren.png)

### 7.7 Classical vs quantum, and robustness to input noise

![Figure 18. MLP 4-4-1 versus QNN (4 qubits, L = 3) without noise and with p = 1 %: test accuracy, test loss and training time (log scale). Dots: individual seeds; diamonds: mean ± std.](plots/classical_vs_quantum_accuracy.png)

* For every seed the MLP has higher test accuracy and lower test loss than the QNN. It trains about 22 × faster than the noiseless state-vector simulation and about 120–180 × faster than the noisy density-matrix simulation.
* With Gaussian noise of standard deviation σ (radians) added to the test inputs (and clipped to [0, π]), the MLP's accuracy falls from 96.5 % to 76.6 % at σ = 0.5, the QNN's from 88.6 % to 79.4 % (Figure 19, Table 4). The two curves cross between σ = 0.2 and 0.3.

![Figure 19. Test accuracy under Gaussian input noise of standard deviation σ (radians) applied identically to both models (mean ± std over 5 seeds; 20 noise draws per seed).](plots/robustness_input_noise.png)

**Table 4.** Accuracy under input noise (mean ± std over 5 seeds) and drop relative to σ = 0.

| σ (rad) | MLP accuracy | MLP drop | QNN accuracy | QNN drop | Paired *p* (drops) |
|---|---|---|---|---|---|
| 0 | 96.5 ± 1.5 % | — | 88.6 ± 2.3 % | — | — |
| 0.05 | 96.0 ± 1.1 % | 0.5 pp | 88.5 ± 2.7 % | 0.1 pp | 0.45 |
| 0.1 | 94.7 ± 0.9 % | 1.8 pp | 88.1 ± 2.8 % | 0.5 pp | 0.084 |
| 0.2 | 90.9 ± 1.5 % | 5.6 pp | 86.9 ± 2.2 % | 1.7 pp | 0.012 |
| 0.3 | 84.6 ± 2.2 % | 11.9 pp | 85.0 ± 1.6 % | 3.6 pp | 0.002 |
| 0.5 | 76.6 ± 1.6 % | 19.9 pp | 79.4 ± 1.3 % | 9.2 pp | 0.002 |

### 7.8 Training dynamics

![Figure 20. Test loss and test accuracy during training (mean ± std over 5 seeds) for the MLP and the 4-qubit depth-3 QNN at four noise levels.](plots/training_curves.png)

The MLP's test loss falls below 0.15 within three epochs. QNN losses settle within about five epochs at a level that increases with *p* (≈ 0.36, 0.38, 0.45, 0.53 for *p* = 0, 1, 5, 10 %) and do not decrease further over the remaining 25 epochs.

## 8. Statistical Analysis

All tests are paired over the five seeds; Δ is the mean difference and "CI" the 95 % CI half-width of Δ.

**Table 5.** Effect of noise relative to *p* = 0 (4 qubits, *L* = 3, `default.mixed`).

| *p* | Δ accuracy (pp) | CI (pp) | *p*-value | Δ loss (nats) | *p*-value | Δ grad_init | *p*-value | Substantial? |
|---|---|---|---|---|---|---|---|---|
| 0.1 % | −0.18 | 0.49 | 0.37 | +0.0025 | 6·10⁻⁴ | −0.0005 | 0.047 | no |
| 0.5 % | −0.70 | 1.95 | 0.37 | +0.0119 | 3·10⁻⁴ | −0.0023 | 0.037 | no |
| 1 % | 0.00 | 1.54 | 1.00 | +0.0234 | 2·10⁻⁴ | −0.0043 | 0.032 | no |
| 2 % | +0.18 | 1.79 | 0.80 | +0.0460 | 2·10⁻⁴ | −0.0078 | 0.023 | no |
| 5 % | −1.93 | 1.42 | 0.020 | +0.0929 | 4·10⁻⁴ | −0.0152 | 0.012 | no (Δ < 2 pp) |
| 10 % | −5.79 | 2.94 | 0.005 | +0.1705 | 1·10⁻⁴ | −0.0234 | 0.006 | **yes** |

*Observation.* The loss and the gradient react significantly to every noise level tested, but accuracy does not change detectably up to 2 %. At 5 % the accuracy drop is significant but just below the pre-specified 2 pp threshold; 10 % is the first level meeting the "substantial degradation" criterion.

**Depth (experiment B).** *L* = 2 vs *L* = 1: Δ accuracy = +22.3 ± 4.8 pp, *p* = 2·10⁻⁴. No other adjacent pair differs significantly (*p* = 0.49–1.00), and no depth from 3 to 8 differs from *L* = 2 in accuracy (*p* ≥ 0.48). Test loss at *L* = 6 and 8 is lower than at *L* = 2 by 0.020 and 0.024 nats (*p* = 0.034 and 0.030).

**Table 6.** Noise × depth interaction (experiment D, 150 runs): OLS with seed fixed effects and classical standard errors; *p* in percent. The *L* ≥ 2 subset excludes the non-learning *L* = 1 circuits. *p*-values are indicative (see Section 5.7).

| Outcome | Subset | *b*₃ (L × p) | 95 % CI | *p*-value | *R*² |
|---|---|---|---|---|---|
| Accuracy | all *L* | −0.0027 | [−0.0095, 0.0042] | 0.44 | 0.34 |
| Accuracy | *L* ≥ 2 | −0.0030 | [−0.0054, −0.0007] | 0.012 | 0.61 |
| Loss (nats) | all *L* | +0.0079 | [+0.0007, +0.0150] | 0.032 | 0.32 |
| Loss (nats) | *L* ≥ 2 | +0.0072 | [+0.0063, +0.0082] | < 10⁻⁵ | 0.92 |
| log₁₀ grad_init | all *L* | −0.0180 | [−0.0343, −0.0017] | 0.031 | 0.30 |
| log₁₀ grad_init | *L* ≥ 2 | −0.0180 | [−0.0362, +0.0003] | 0.054 | 0.32 |

*Observation.* For circuits that learn (*L* ≥ 2), each additional layer increases the loss penalty of one percent of depolarizing noise by 0.0072 nats and reduces accuracy by 0.30 pp; both interactions are significant. The main effect of noise alone (*b*₂) is not significant once the interaction is included (e.g. loss: −0.0006, *p* = 0.81), i.e. the noise penalty is almost entirely proportional to depth.

**Table 7.** Barren-plateau scaling: slope of log₂ Var(∂*C*/∂θ) and log₂ Var(*C*) versus *n* (4 points, *n* = 2–8) and ratio of Var(*C*) to the Haar value at *n* = 8.

| *L* | local: slope Var(∂C) | local: slope Var(C) | local: Var(C)/Haar (n=8) | global: slope Var(∂C) | global: slope Var(C) | global: Var(C)/Haar (n=8) |
|---|---|---|---|---|---|---|
| 1 | −0.82 | −1.03 | 1.92 | −0.51 | −0.49 | 16.8 |
| 2 | −0.92 | −1.03 | 1.03 | −0.86 | −0.86 | 2.26 |
| 4 | −0.94 | −0.91 | 1.04 | −0.98 | −0.93 | 1.03 |
| 8 | −0.96 | −0.91 | 1.12 | −0.97 | −0.97 | 0.93 |
| 12 | −0.96 | −0.96 | 0.90 | −0.96 | −0.94 | 1.09 |
| 16 | −0.95 | −0.96 | 1.11 | −0.96 | −0.96 | 1.03 |
| 20 | −0.96 | −0.93 | 1.19 | −0.96 | −0.96 | 1.00 |

All *R*² ≥ 0.991. A slope of −1 corresponds to Var ∝ 2⁻ⁿ.

**Classical vs quantum.** MLP vs QNN (*n* = 4, *L* = 3, *p* = 0): Δ accuracy = +7.9 ± 3.9 pp (*p* = 0.005), Δ loss = −0.263 ± 0.027 nats (*p* < 10⁻⁴). The MLP is more accurate at every *n*: +6.1 pp (*n* = 2, *p* = 6·10⁻⁴), +7.9 pp (*n* = 4), +8.1 pp (*n* = 6, *p* = 0.013), +8.9 pp (*n* = 8, *p* = 3·10⁻⁴). For input noise σ ≥ 0.2 the QNN's accuracy *drop* is significantly smaller than the MLP's (Table 4).

## 9. Discussion

For each result we separate *observation* (what the data show), *interpretation* (a possible explanation) and the *verdict* on the pre-specified hypothesis, followed by alternative explanations.

### 9.1 Depth: one extra layer matters, the rest do not (H1)

*Observation.* Going from one to two layers raises accuracy by 22 pp; beyond two layers accuracy is flat within seed noise, loss improves by only 0.02 nats, and the spread between seeds increases.
*Interpretation.* With *L* = 1 the CNOT ring maps the read-out *Z*₀ (in the Heisenberg picture) onto *Z*₁*Z*₂*Z*₃, so the model output is a product of cosines of the other three features and does not depend on feature 0 at all; the gradient of every qubit-0 parameter is identically zero (our samples give Var(∂*C*/∂θ₀) ≈ 10⁻³³). Such a product is a poor classifier, which explains the near-baseline accuracy. From *L* = 2 the circuit can form general degree-1 trigonometric polynomials of all features. Because the encoding is applied only once, extra layers cannot raise the frequency content of the model [9], which is a plausible reason why accuracy saturates around 89 % while the MLP reaches 96.5 %. The QNN's train accuracy is *below* its test accuracy at every depth, so the plateau reflects under-fitting (limited model class), not over-fitting.
*Verdict.* **H1 was partially supported.** The accuracy part (rise, then plateau) was supported. The gradient part was **not supported**: without noise, gradient magnitude did not decrease with depth for *L* ≤ 8 (trained model) or *L* ≤ 20 (random parameters); it increased and saturated.
*Alternatives.* The test set has only 114 samples (one sample = 0.88 pp), so differences of 1–2 pp between depths are within resolution. Thirty epochs with a fixed learning rate may be insufficient for deeper circuits to exploit their extra parameters; we did not tune hyper-parameters per depth, deliberately, to keep the comparison controlled.

**Answer to Q5 (optimal depth).** Without noise, any *L* ≥ 2 performs equally well in accuracy, with *L* = 2 being the cheapest. With noise, the optimum moves to shallow circuits: at *p* = 2 % the loss is minimal at *L* = 2 (0.399 vs 0.465 at *L* = 8) and accuracy at *L* = 8 is 1.4 pp lower than at *L* = 2. More depth therefore does not help on this task and becomes harmful once noise is present.

### 9.2 Noise: loss and gradients degrade before accuracy (H2, Q1)

*Observation.* Every noise level, down to 0.1 %, significantly raises the loss and lowers the gradient, yet accuracy is unchanged up to 2 % and is substantially lower only at 10 %.
*Interpretation.* Depolarizing noise contracts ⟨*Z*₀⟩ towards zero, i.e. the predicted probabilities towards 0.5. The ranking of samples, and therefore most decisions *p* ≥ 0.5, survives a moderate contraction; accuracy changes only once the contraction is strong enough to flip borderline samples or to prevent the optimizer from finding a good solution. The loss, which penalizes lack of confidence, reacts immediately.
*Verdict.* **H2 was partially supported.** Accuracy was insensitive to small noise as predicted, but the degradation set in later than predicted (significant at 5 %, substantial only at 10 %, rather than "noticeable at 2–5 %"). The functional form of gradient decay was confirmed only in a modified version: gradients decay exponentially in *L* with base (1 − 4*p*/3), but with roughly three damping factors per layer rather than one (Section 9.3).
*Alternatives.* The threshold depends on our noise placement (after each layer, not after each gate), on the absence of read-out and two-qubit-gate errors, and on the dataset's large class margin; on real hardware or a harder task the threshold would likely be lower.

### 9.3 Noise × depth: the penalty is proportional to depth (H3)

*Observation.* The interaction coefficient is significant for loss (*p* < 10⁻⁵) and accuracy (*p* = 0.012) when *L* ≥ 2, and the noise main effect vanishes once the interaction is included. For random parameters, the gradient ratio follows (1 − 4*p*/3)<sup>*k*</sup> with *k*<sub>eff</sub> = 1 at *L* = 1, 4 at *L* = 2, and a slope of 3.01 per layer at large depth, independently of *p*.
*Interpretation.* This matches the Heisenberg-picture mechanism behind the NIBP theorem of Wang et al. [8] quantitatively. At *L* = 1 only the measured qubit is damped once (*k* = 1). At *L* = 2 the second layer damps *Z*₀ once and, after the CNOT ring maps it to the weight-3 string *Z*₁*Z*₂*Z*₃, the first layer damps it three more times (*k* = 1 + 3 = 4). In deep layers the observable is scrambled into random Pauli strings with mean weight w̄(4) = 3.01, which is exactly the slope we measured. The trained-model gradients show the same exponential dependence on *L*·*p* but with a larger *k*<sub>eff</sub> at shallow depth (≈ 2 at *L* = 1, ≈ 8 at *L* = 2, 26–28 at *L* = 8); a plausible reason is that the BCE gradient contains the noisy output twice—in ∂*p*/∂θ and in the factor (*y* − *p*)/[*p*(1 − *p*)]—but we did not derive this.
*Verdict.* **H3 was supported** for loss and gradients and, more weakly, for accuracy (significant interaction for *L* ≥ 2; per-noise-level Spearman correlations between depth and accuracy drop were positive, +0.66 to +0.78 for *p* ≥ 0.5 %, but not individually significant with six depths).
*Alternatives.* The non-significant interaction when *L* = 1 is included reflects that the *L* = 1 circuit barely learns, so there is little accuracy to lose.

### 9.4 Qubits and barren plateaus (H4, Q2–Q4)

*Observation.* Without noise, gradient variance decreases as ≈ 2<sup>−0.95*n*</sup> for all depths ≥ 2 and both costs, and cost variance reaches the Haar value for *L* ≥ 12. Gradient magnitude does not decrease with depth at fixed *n*. QNN accuracy is unaffected by *n* up to 8 despite the initial gradient shrinking by a factor of six.
*Interpretation (comparison with the literature).* The exponential decay in *n* and the convergence of Var(*C*) to 1/(2ⁿ + 1) are the predictions of McClean et al. [6] for circuits that approximate a 2-design; our hardware-efficient circuit appears to reach this regime in the measured statistics after roughly 8–12 layers for *n* ≤ 8. Cerezo et al. [7] predict that a *local* cost on a *shallow* circuit avoids exponential decay. We do not observe this, and the reason is structural rather than a contradiction: in our ansatz the ring of CNOTs maps *Z*₀ onto the weight-(*n* − 1) operator *Z*₁⋯*Z*<sub>n−1</sub> after a single layer, so the "local" cost is effectively global from the first layer on (confirmed by Var(*C*) = 2<sup>−(n−1)</sup> at *L* = 1 and by local and global costs coinciding for *L* ≥ 4). The saturation of gradient magnitude with depth is also as expected: once the circuit is close to a 2-design, more layers do not change the gradient distribution. The trained model's insensitivity to *n* indicates that, at *n* ≤ 8, gradients of order 10⁻² are still large enough for Adam (which normalizes step sizes) to train successfully.
*Verdict.* **H4 was partially supported.** Gradient variance does decrease with *n*, but the second part—weak, non-exponential decay for a local cost at small depth—was **not supported**, for the structural reason above.
*What we do not claim.* We do **not** claim to have demonstrated a barren plateau. We observe exponential-looking decay over four points (*n* = 2–8) and Haar-like concentration, which is *consistent with* barren-plateau theory; establishing an asymptotic plateau would require larger *n*, which our simulator cannot reach in noisy settings, and the decay has not yet impaired training at the sizes studied.

### 9.5 Where the QNN loses to the classical baseline (H5, Q6)

*Observation.* With 25 versus 24 parameters, the same data and the same optimizer, the MLP is 7.9 pp more accurate, has a 3.7 × lower loss, converges in fewer epochs, and benefits from additional PCA features, whereas the QNN does not.
*Interpretation.* The QNN's single-encoding model class is restricted to low-frequency trigonometric functions with a bounded output and no trainable output scale; the MLP has a flexible logit. The QNN's smaller accuracy loss under input noise is consistent with a smoother, lower-capacity decision function: a model that uses the inputs less sharply is also less disturbed by perturbing them. This is a property of the function class, not evidence of a quantum advantage; we did not test whether a regularized or lower-capacity classical model would show the same robustness.
*Verdict.* **H5 was supported.** We observed no quantum advantage in accuracy, loss, training time or data efficiency on this task.
*Alternatives.* Hyper-parameters were shared rather than tuned per model, which could disadvantage either model; the dataset is nearly linearly separable and favours simple classical models.

### 9.6 Summary of hypotheses

**Table 8.** Verdicts.

| Hypothesis | Verdict | Key evidence |
|---|---|---|
| H1 depth | Partially supported (accuracy yes, gradient no) | +22.3 pp from L = 1 to 2, then flat (p ≥ 0.48); gradient rises/saturates with depth |
| H2 noise | Partially supported (later threshold; k ≈ 3 per layer instead of 1) | Δacc −1.9 pp at 5 % (p = 0.020), −5.8 pp at 10 % (p = 0.005) |
| H3 noise × depth | Supported (loss, gradients); weaker for accuracy | b₃ = +0.0072 nats/(layer·%), p < 10⁻⁵; −0.30 pp/(layer·%), p = 0.012 |
| H4 qubits / BP | Partially supported (decay yes; local-cost exception no) | log₂-slope ≈ −0.95 for both costs; Var(C) ≈ 1/(2ⁿ+1) |
| H5 classical ≥ quantum | Supported | MLP +7.9 ± 3.9 pp, p = 0.005; faster by 22–180 × |

## 10. Limitations

1. **Simulation is not hardware.** All circuits were simulated exactly. Real devices add shot noise, read-out errors, crosstalk, drift and calibration effects; our training times are simulation times and say nothing about physical run time.
2. **Simplified noise model.** A single-qubit depolarizing channel after each layer is a mathematical idealization. Real noise is gate-dependent (two-qubit gates are typically an order of magnitude noisier), includes amplitude damping and dephasing, and may be correlated or non-Markovian. The values of *p* are model parameters and must not be read as hardware error rates.
3. **Few qubits.** Noisy experiments were limited to *n* = 4 and noiseless ones to *n* ≤ 8 because density-matrix simulation scales as 4ⁿ (Section 6.2). Barren-plateau conclusions rest on four values of *n* and cannot establish asymptotic behaviour.
4. **One small, easy dataset.** Breast Cancer Wisconsin is small (114 test samples, so 1 sample = 0.88 pp) and nearly linearly separable. PCA to *n* components couples "more qubits" with "more input information", which confounds the qubit experiment.
5. **Five seeds.** Confidence intervals are wide (±2–5 pp for accuracy) and paired tests have low power; non-significant differences are not evidence of equality. The 95 % intervals assume approximate normality, which five samples cannot verify. We applied no correction for multiple comparisons; the main conclusions rely on effects with *p* ≤ 0.005 or on monotone trends. The OLS interaction model assumes independent, homoscedastic residuals; its very small *p*-values (≈ 10⁻²⁸ for the loss interaction at *L* ≥ 2) should not be read literally — the effect itself is visible directly in Figure 10. Hypotheses and the noise-degradation criterion were pre-specified but not formally pre-registered.
6. **Fixed hyper-parameters and architecture.** One learning rate, one epoch budget, one ansatz and one encoding were used for all configurations; other choices (data re-uploading, different entanglers, per-depth tuning) might change the results.
7. **Computational cost and environment.** Timings were measured with six concurrent processes and are comparable only within this setup (e.g. the *p* = 10 % runs ran partly with fewer concurrent jobs and appear faster). The first execution of experiment C was invalidated by system standby and re-run.

## 11. Conclusion

**How do increasing circuit depth and quantum noise affect the QNN's ability to learn?** On this task the QNN needs at least two layers to learn (66.8 % → 89.1 % accuracy); beyond two layers depth brings no detectable accuracy gain up to eight layers. Depolarizing noise reduces the QNN's confidence (loss) and its gradients at every level tested, in proportion to depth × noise: the gradient decays as (1 − 4*p*/3)<sup>*k*</sup> with *k* growing by about three per layer, exactly the mean Pauli weight on four qubits, which quantitatively matches the noise-induced barren-plateau mechanism [8]. Accuracy is more robust than loss: it is unchanged up to *p* = 2 %, significantly lower at 5 %, and substantially lower (−5.8 pp) at 10 %. Consequently, in the presence of noise the best depth is the smallest one that can learn the task (*L* ≈ 2 here).

Noiseless gradient variance falls exponentially with qubit count (≈ 2<sup>−0.95*n*</sup>), even for the nominally local cost, because the entangling ring makes that cost effectively global; the cost distribution matches the Haar value for deep circuits. This is consistent with barren-plateau theory [6, 7] but, over *n* ≤ 8, did not yet impair training and does not by itself prove a barren plateau.

A classical MLP with the same number of parameters was more accurate in every configuration (96.5 % vs 88.6 %), converged faster and trained orders of magnitude faster than the simulation. The QNN degraded less under input perturbations, which we attribute to its restricted function class rather than to any quantum effect. **We find no evidence of a quantum advantage on this task.**

**Future work:** data re-uploading to raise the model's frequency content; gate-level and hardware-calibrated noise models with shot noise; trajectory or tensor-network simulators to extend noisy experiments beyond four qubits; ansätze with genuinely local light cones to test the local-cost prediction of [7]; per-model hyper-parameter tuning; and harder, non-linearly-separable datasets.

## AI Assistance Disclosure

The author defined the research topic and questions, the factors and parameter ranges to be studied (number of qubits, circuit depth, noise levels), the requirements for the dataset, the classical baseline, the number of random seeds and the statistical reporting, and the standards of scientific integrity for the study, and directed and approved the work in stages. The implementation of the code, the execution of the experiments, the statistical analysis, the figures and the drafting of this manuscript were carried out with the assistance of an AI system (Claude, Anthropic) working under the author's direction. All numerical results were produced by the code in the accompanying repository and can be reproduced from it; an automated test suite recomputes every number reported in this paper from the stored result files. The author is responsible for the content of this paper.

## References

[1] M. Cerezo, A. Arrasmith, R. Babbush, S. C. Benjamin, S. Endo, K. Fujii, J. R. McClean, K. Mitarai, X. Yuan, L. Cincio, P. J. Coles. Variational quantum algorithms. *Nature Reviews Physics* **3**, 625–644 (2021). https://doi.org/10.1038/s42254-021-00348-9

[2] J. Preskill. Quantum Computing in the NISQ era and beyond. *Quantum* **2**, 79 (2018). https://doi.org/10.22331/q-2018-08-06-79

[3] V. Havlíček, A. D. Córcoles, K. Temme, A. W. Harrow, A. Kandala, J. M. Chow, J. M. Gambetta. Supervised learning with quantum-enhanced feature spaces. *Nature* **567**, 209–212 (2019). https://doi.org/10.1038/s41586-019-0980-2

[4] K. Mitarai, M. Negoro, M. Kitagawa, K. Fujii. Quantum circuit learning. *Physical Review A* **98**, 032309 (2018). https://doi.org/10.1103/PhysRevA.98.032309

[5] M. Schuld, A. Bocharov, K. M. Svore, N. Wiebe. Circuit-centric quantum classifiers. *Physical Review A* **101**, 032308 (2020). https://doi.org/10.1103/PhysRevA.101.032308

[6] J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven. Barren plateaus in quantum neural network training landscapes. *Nature Communications* **9**, 4812 (2018). https://doi.org/10.1038/s41467-018-07090-4

[7] M. Cerezo, A. Sone, T. Volkoff, L. Cincio, P. J. Coles. Cost function dependent barren plateaus in shallow parametrized quantum circuits. *Nature Communications* **12**, 1791 (2021). https://doi.org/10.1038/s41467-021-21728-w

[8] S. Wang, E. Fontana, M. Cerezo, K. Sharma, A. Sone, L. Cincio, P. J. Coles. Noise-induced barren plateaus in variational quantum algorithms. *Nature Communications* **12**, 6961 (2021). https://doi.org/10.1038/s41467-021-27045-6

[9] M. Schuld, R. Sweke, J. J. Meyer. Effect of data encoding on the expressive power of variational quantum-machine-learning models. *Physical Review A* **103**, 032430 (2021). https://doi.org/10.1103/PhysRevA.103.032430

[10] Z. Holmes, K. Sharma, M. Cerezo, P. J. Coles. Connecting ansatz expressibility to gradient magnitudes and barren plateaus. *PRX Quantum* **3**, 010313 (2022). https://doi.org/10.1103/PRXQuantum.3.010313

[11] S. Sim, P. D. Johnson, A. Aspuru-Guzik. Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms. *Advanced Quantum Technologies* **2**, 1900070 (2019). https://doi.org/10.1002/qute.201900070

[12] W. Wolberg, O. Mangasarian, N. Street, W. Street. Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository (1993). https://doi.org/10.24432/C5DW2B

[13] V. Bergholm et al. PennyLane: Automatic differentiation of hybrid quantum-classical computations. arXiv:1811.04968 (2018). https://doi.org/10.48550/arXiv.1811.04968

[14] D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. arXiv:1412.6980 (2014). https://doi.org/10.48550/arXiv.1412.6980

[15] F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research* **12**, 2825–2830 (2011). https://jmlr.org/papers/v12/pedregosa11a.html

[16] M. A. Nielsen, I. L. Chuang. *Quantum Computation and Quantum Information*, 10th anniversary ed. Cambridge University Press (2010). https://doi.org/10.1017/CBO9780511976667

## Appendix A. Additional figures

![Figure A1. Wall-clock training time versus noise level (4 qubits, L = 3, default.mixed, 6 parallel runs). Differences between noise levels reflect the number of concurrent jobs rather than the noise strength.](plots/training_time_vs_noise.png)

![Figure A2. Wall-clock training time versus number of qubits (L = 3, noiseless state-vector simulation).](plots/training_time_vs_qubits.png)

## Appendix B. Data and code availability

All code, raw per-run results (`results/runs.csv`, `results/training_history.csv`), per-sample gradient data, aggregated tables, statistical tests (`results/analysis_*.csv`) and figures are available at https://github.com/waxyfx/QNN. `requirements-lock.txt` lists the exact version of every installed package; `python main.py --experiment all` reproduces every result; `python main.py --experiment audit` re-verifies the stored results; `python build_paper.py` rebuilds this document as PDF.
