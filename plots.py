"""
plots.py — every figure is built ONLY from the CSV files in results/.

Consistent style: the same entity always has the same colour
(QNN blue, MLP orange, majority baseline dashed grey);
error bars = ±1 std over seeds; every figure is saved as PNG and PDF.
Ordered quantities (depth, number of qubits) use shades of one hue (light → dark).
"""
import matplotlib

matplotlib.use("Agg")      # render to files, no window
import matplotlib.pyplot as plt
import numpy as onp
import pandas as pd

import config

R = config.RESULTS_DIR
P = config.PLOTS_DIR

QNN_C = "#2a78d6"
MLP_C = "#eb6834"
AUX_C = "#1baf7a"
BASE_C = "#8a8984"
TEXT = "#52514e"

plt.rcParams.update({
    "figure.figsize": (6.4, 4.2), "figure.dpi": 110, "savefig.dpi": 200,
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT, "axes.labelcolor": "#0b0b0b",
    "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.7,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def seq_colors(k, cmap="Blues"):
    return [plt.get_cmap(cmap)(v) for v in onp.linspace(0.35, 0.95, k)]


def save(fig, name):
    P.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(P / f"{name}.png")
    fig.savefig(P / f"{name}.pdf")
    plt.close(fig)
    print("  saved", name)


def load(name):
    path = R / name
    return pd.read_csv(path) if path.exists() else None


def baseline_line(ax, df):
    b = df["majority_baseline_mean"].mean()
    ax.axhline(b, color=BASE_C, ls="--", lw=1.3, label=f"Majority-class baseline ({b:.1%})")


def mlp_ref(ax, n=4):
    c = load("classical_summary.csv")
    if c is None:
        return
    r = c[c.n_qubits == n].iloc[0]
    ax.axhspan(r.accuracy_mean - r.accuracy_std, r.accuracy_mean + r.accuracy_std,
               color=MLP_C, alpha=0.12, lw=0)
    ax.axhline(r.accuracy_mean, color=MLP_C, lw=1.5,
               label=f"MLP {n}-4-1 ({r.accuracy_mean:.1%} ± {r.accuracy_std:.1%})")


def errline(ax, x, df, col, color=QNN_C, label=None, marker="o"):
    ax.errorbar(x, df[f"{col}_mean"], yerr=df[f"{col}_std"], color=color, marker=marker,
                capsize=3, label=label)


def pct_axis(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def noise_ticks(ax, noises):
    ax.set_xticks(range(len(noises)))
    ax.set_xticklabels([f"{p*100:g}%" for p in noises])


# ---------------------------------------------------------------- noise (C)
def noise_plots():
    s = load("noise_summary.csv")
    if s is None:
        return
    s = s.sort_values("noise")
    x = onp.arange(len(s))
    nseed = int(s.accuracy_count.min())
    sub = f"QNN: 4 qubits, depth 3, default.mixed; mean ± std over {nseed} seeds"

    fig, ax = plt.subplots()
    errline(ax, x, s, "accuracy", label="QNN test accuracy")
    baseline_line(ax, s)
    mlp_ref(ax)
    noise_ticks(ax, s.noise); pct_axis(ax)
    ax.set(xlabel="Depolarizing probability p per qubit per layer",
           ylabel="Test accuracy", title="Accuracy vs noise level\n" + sub)
    ax.legend(loc="lower left"); save(fig, "accuracy_vs_noise")

    fig, ax = plt.subplots()
    errline(ax, x, s, "loss", label="QNN test loss")
    errline(ax, x, s, "train_loss", color=AUX_C, marker="s", label="QNN train loss (final)")
    ax.axhline(onp.log(2), color=BASE_C, ls=":", lw=1.2, label="ln 2 (output p = 0.5)")
    noise_ticks(ax, s.noise)
    ax.set(xlabel="Depolarizing probability p per qubit per layer",
           ylabel="Binary cross-entropy (nats)", title="Loss vs noise level\n" + sub)
    ax.legend(); save(fig, "loss_vs_noise")

    fig, ax = plt.subplots()
    errline(ax, x, s, "grad_init_mean", label="at initialization (full train set)")
    errline(ax, x, s, "gradient_mean", color=AUX_C, marker="s", label="average over training steps")
    ax.set_yscale("log"); noise_ticks(ax, s.noise)
    ax.set(xlabel="Depolarizing probability p per qubit per layer",
           ylabel="mean |∂L/∂θ|  (log scale)", title="Gradient magnitude vs noise level\n" + sub)
    ax.legend(); save(fig, "gradient_vs_noise")

    fig, ax = plt.subplots()
    errline(ax, x, s, "training_time", label="QNN (default.mixed)")
    noise_ticks(ax, s.noise)
    ax.set(xlabel="Depolarizing probability p per qubit per layer",
           ylabel="Wall-clock training time (s)", title="Training time vs noise level\n" + sub)
    ax.set_ylim(bottom=0); ax.legend(); save(fig, "training_time_vs_noise")


# ---------------------------------------------------------------- depth (B)
def depth_plots():
    s = load("depth_summary.csv")
    if s is None:
        return
    s = s.sort_values("depth")
    nseed = int(s.accuracy_count.min())
    sub = f"QNN: 4 qubits, no noise, default.qubit; mean ± std over {nseed} seeds"

    fig, ax = plt.subplots()
    errline(ax, s.depth, s, "accuracy", label="QNN test accuracy")
    errline(ax, s.depth, s, "train_accuracy", color=AUX_C, marker="s", label="QNN train accuracy")
    baseline_line(ax, s); mlp_ref(ax); pct_axis(ax)
    ax.set_xticks(s.depth)
    ax.set(xlabel="Circuit depth L (variational layers)", ylabel="Accuracy",
           title="Accuracy vs circuit depth\n" + sub)
    ax.legend(loc="lower right"); save(fig, "accuracy_vs_depth")

    fig, ax = plt.subplots()
    errline(ax, s.depth, s, "loss", label="test loss")
    errline(ax, s.depth, s, "train_loss", color=AUX_C, marker="s", label="train loss (final)")
    ax.set_xticks(s.depth)
    ax.set(xlabel="Circuit depth L", ylabel="Binary cross-entropy (nats)",
           title="Loss vs circuit depth\n" + sub)
    ax.legend(); save(fig, "loss_vs_depth")

    fig, ax = plt.subplots()
    errline(ax, s.depth, s, "grad_init_mean", label="at initialization (full train set)")
    errline(ax, s.depth, s, "gradient_mean", color=AUX_C, marker="s", label="average over training steps")
    ax.set_yscale("log"); ax.set_xticks(s.depth)
    ax.set(xlabel="Circuit depth L", ylabel="mean |∂L/∂θ|  (log scale)",
           title="Gradient magnitude vs circuit depth\n" + sub)
    ax.legend(); save(fig, "gradient_vs_depth")

    fig, ax = plt.subplots()
    errline(ax, s.depth, s, "training_time", label="QNN, default.qubit, p = 0")
    d = load("noise_depth_summary.csv")
    if d is not None:
        dm = d[d.noise == 0.01].sort_values("depth")
        if len(dm):
            errline(ax, dm.depth, dm, "training_time", color=AUX_C, marker="s",
                    label="QNN, default.mixed, p = 1%")
    ax.set_xticks(s.depth); ax.set_ylim(bottom=0)
    ax.set(xlabel="Circuit depth L", ylabel="Wall-clock training time (s)",
           title=f"Training time vs circuit depth\n4 qubits, {config.EPOCHS} epochs; mean ± std over seeds")
    ax.legend(); save(fig, "training_time_vs_depth")


# ---------------------------------------------------------------- qubits (E)
def qubit_plots():
    s = load("qubits_summary.csv")
    if s is None:
        return
    s = s.sort_values("n_qubits")
    c = load("classical_summary.csv")
    nseed = int(s.accuracy_count.min())
    sub = f"QNN L = 3, no noise, n PCA features; mean ± std, {nseed} seeds"

    fig, ax = plt.subplots()
    errline(ax, s.n_qubits, s, "accuracy", label="QNN test accuracy")
    if c is not None:
        c = c.sort_values("n_qubits")
        errline(ax, c.n_qubits, c, "accuracy", color=MLP_C, marker="s", label="MLP n-4-1 test accuracy")
    baseline_line(ax, s); pct_axis(ax); ax.set_xticks(s.n_qubits)
    ax.set(xlabel="Number of qubits n (= number of PCA features)", ylabel="Test accuracy",
           title="Accuracy vs number of qubits\n" + sub)
    ax.legend(loc="lower right"); save(fig, "accuracy_vs_qubits")

    fig, ax = plt.subplots()
    errline(ax, s.n_qubits, s, "grad_init_mean", label="at initialization (full train set)")
    errline(ax, s.n_qubits, s, "gradient_mean", color=AUX_C, marker="s", label="average over training steps")
    ax.set_yscale("log"); ax.set_xticks(s.n_qubits)
    ax.set(xlabel="Number of qubits n", ylabel="mean |∂L/∂θ|  (log scale)",
           title="Gradient magnitude vs number of qubits (trained model)\n" + sub)
    ax.legend(); save(fig, "gradient_vs_qubits")

    fig, ax = plt.subplots()
    errline(ax, s.n_qubits, s, "training_time", label="QNN, default.qubit")
    ax.set_xticks(s.n_qubits); ax.set_ylim(bottom=0)
    ax.set(xlabel="Number of qubits n", ylabel="Wall-clock training time (s)",
           title="Training time vs number of qubits\n" + sub)
    ax.legend(); save(fig, "training_time_vs_qubits")


# ---------------------------------------------------------------- noise × depth (D)
def heatmaps():
    s = load("noise_depth_summary.csv")
    if s is None:
        return
    for col, label, fmt, name in [
        ("accuracy_mean", "Mean test accuracy", "{:.1%}", "noise_depth_heatmap"),
        ("loss_mean", "Mean test BCE loss (nats)", "{:.3f}", "noise_depth_loss_heatmap"),
        ("grad_init_mean_mean", "Mean |∂L/∂θ| at initialization", "{:.1e}", "noise_depth_gradient_heatmap"),
    ]:
        piv = s.pivot(index="depth", columns="noise", values=col).sort_index()
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        is_log = col.startswith("grad")
        data = onp.log10(piv.values) if is_log else piv.values
        # Colour scale fitted to rows L ≥ 2: otherwise the L = 1 row (a model that barely
        # learns) takes the whole range. L = 1 values are off-scale and annotated as numbers.
        rows2 = data[onp.asarray(piv.index) >= 2]
        lo, hi = onp.nanmin(rows2), onp.nanmax(rows2)
        im = ax.imshow(data, cmap="Blues", aspect="auto", origin="lower", vmin=lo, vmax=hi)
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{p*100:g}%" for p in piv.columns])
        ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                dark = min(max((data[i, j] - lo) / (hi - lo + 1e-12), 0), 1) > 0.6
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                        color="white" if dark else "#0b0b0b")
        cb = fig.colorbar(im, ax=ax, extend="both")
        cb.set_label("log10 " + label if is_log else label)
        nseed = int(s.accuracy_count.min())
        ax.set(xlabel="Depolarizing probability p per qubit per layer", ylabel="Circuit depth L",
               title=f"{label}: noise × depth (4 qubits, {nseed} seeds per cell)\n"
                     f"colour scale fitted to L ≥ 2; L = 1 row is off-scale")
        save(fig, name)


# ---------------------------------------------------------------- classical vs quantum
def classical_vs_quantum():
    runs = load("runs.csv")
    if runs is None:
        return
    mlp = runs[(runs.model == "mlp") & (runs.n_qubits == 4)].sort_values("seed")
    q = runs[(runs.model == "qnn") & (runs.n_qubits == 4) & (runs.depth == 3)
             & (runs.device == "default.qubit")].sort_values("seed")
    qn = runs[(runs.model == "qnn") & (runs.n_qubits == 4) & (runs.depth == 3)
              & (runs.noise == 0.01)].sort_values("seed")
    groups = [("MLP\n25 params", mlp, MLP_C),
              ("QNN\np = 0", q, QNN_C),
              ("QNN\np = 1%", qn, AUX_C)]
    groups = [g for g in groups if len(g[1])]

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, col, ylab in [(axes[0], "accuracy", "Test accuracy"),
                          (axes[1], "loss", "Test BCE loss (nats)"),
                          (axes[2], "training_time", "Training time (s, log scale)")]:
        for i, (lab, df, c) in enumerate(groups):
            vals = df[col].values
            jitter = onp.linspace(-0.12, 0.12, len(vals))
            ax.scatter(i + jitter, vals, color=c, s=28, alpha=0.75, zorder=3)
            ax.errorbar(i + 0.3, vals.mean(), yerr=vals.std(ddof=1), fmt="D", color=c,
                        capsize=4, markersize=7, zorder=4)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
        ax.set_ylabel(ylab); ax.set_xlim(-0.5, len(groups) - 0.3)
        if col == "accuracy":
            ax.axhline(mlp.majority_baseline.mean(), color=BASE_C, ls="--", lw=1.2,
                       label="Majority baseline")
            pct_axis(ax); ax.legend(loc="center left", fontsize=8.5)
        if col == "training_time":
            ax.set_yscale("log")
    fig.suptitle("MLP 4-4-1 (25 params) vs QNN 4 qubits × L = 3 (24 params), same splits "
                 "(dots = seeds, ◆ = mean ± std)", fontsize=11.5)
    save(fig, "classical_vs_quantum_accuracy")

    r = load("robustness_summary.csv")
    if r is not None:
        fig, ax = plt.subplots()
        for m, c, lab in [("mlp", MLP_C, "MLP 4-4-1"), ("qnn", QNN_C, "QNN 4q × L3, p = 0")]:
            d = r[r.model == m].sort_values("sigma")
            errline(ax, d.sigma, d, "accuracy", color=c, label=lab)
        ax.axhline(mlp.majority_baseline.mean(), color=BASE_C, ls="--", lw=1.2, label="Majority baseline")
        pct_axis(ax)
        ax.set(xlabel="Std σ of Gaussian noise added to test inputs (radians, inputs ∈ [0, π])",
               ylabel="Test accuracy",
               title=f"Sensitivity to input noise (same perturbation for both models)\n"
                     f"mean ± std over seeds; {config.INPUT_NOISE_REPEATS} noise draws per seed")
        ax.legend(loc="lower left"); save(fig, "robustness_input_noise")


# ---------------------------------------------------------------- training curves
def training_curves():
    h = load("training_history.csv")
    if h is None:
        return
    curves = [("MLP 4-4-1", (h.model == "mlp") & (h.n_qubits == 4), MLP_C, "-")]
    noise_cols = seq_colors(4)
    for i, p in enumerate([0.0, 0.01, 0.05, 0.10]):
        m = (h.model == "qnn") & (h.n_qubits == 4) & (h.depth == 3) & (h.noise == p)
        if p == 0:
            m &= h.device == "default.qubit"
        curves.append((f"QNN 4q × L3, p = {p*100:g}%", m, noise_cols[i], "-"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for lab, mask, c, ls in curves:
        d = h[mask]
        if d.empty:
            continue
        g = d.groupby("epoch")
        for ax, col in [(axes[0], "test_loss"), (axes[1], "test_accuracy")]:
            mu, sd = g[col].mean(), g[col].std()
            ax.plot(mu.index, mu, color=c, ls=ls, label=f"{lab} ({d.seed.nunique()} seeds)")
            ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
    axes[0].set(xlabel="Epoch", ylabel="Test BCE loss (nats)", title="Test loss during training")
    axes[1].set(xlabel="Epoch", ylabel="Test accuracy", title="Test accuracy during training")
    pct_axis(axes[1])
    axes[1].axhline(0.6316, color=BASE_C, ls="--", lw=1.2, label="Majority baseline")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Training curves (mean ± std over seeds)", fontsize=11.5)
    save(fig, "training_curves")


# ---------------------------------------------------------------- barren plateau
def barren_plots():
    b = load("barren_plateau_results.csv")
    if b is not None:
        ns = sorted(b.n_qubits.unique()); ds = sorted(b.depth.unique())
        nsamp = int(b.n_samples.min())
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, cost in zip(axes, ["local", "global"]):
            d = b[b.cost == cost]
            for c, depth in zip(seq_colors(len(ds)), ds):
                dd = d[d.depth == depth].sort_values("n_qubits")
                ax.plot(dd.n_qubits, dd.grad_var_all, marker="o", color=c, label=f"L = {depth}")
            ax.set_yscale("log"); ax.set_xticks(ns)
            obs = "⟨Z₀⟩" if cost == "local" else "⟨Z₀Z₁…Zₙ₋₁⟩"
            ax.set(xlabel="Number of qubits n", title=f"{cost} cost {obs}")
        axes[0].set_ylabel("Var(∂C/∂θ) over params & samples (log)")
        axes[1].legend(title="depth", fontsize=8, ncol=2)
        fig.suptitle(f"Barren plateau test: gradient variance vs number of qubits "
                     f"(random θ, no training, {nsamp} samples per point)", fontsize=11.5)
        save(fig, "gradient_vs_qubits_barren")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, cost in zip(axes, ["local", "global"]):
            d = b[b.cost == cost]
            for c, n in zip(seq_colors(len(ns), "Oranges"), ns):
                dd = d[d.n_qubits == n].sort_values("depth")
                ax.errorbar(dd.depth, dd.mean_abs_grad, yerr=dd.mean_abs_grad_sem, marker="o",
                            color=c, capsize=2, label=f"n = {n}")
            ax.set_yscale("log")
            ax.set(xlabel="Circuit depth L", title=f"{cost} cost")
        axes[0].set_ylabel("mean |∂C/∂θ|  (log, ± s.e.m.)")
        h, lab = axes[1].get_legend_handles_labels()
        fig.suptitle(f"Gradient magnitude vs circuit depth (random θ, no training, {nsamp} samples)",
                     fontsize=11.5)
        fig.legend(h, lab, loc="lower center", ncol=len(ns), fontsize=9, title="qubits",
                   bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        P.mkdir(parents=True, exist_ok=True)
        fig.savefig(P / "gradient_vs_depth_barren.png"); fig.savefig(P / "gradient_vs_depth_barren.pdf")
        plt.close(fig); print("  saved gradient_vs_depth_barren")

        # Concentration of the cost itself + the theoretical value for Haar-random circuits
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        d = b[b.cost == "local"]
        for c, depth in zip(seq_colors(len(ds)), ds):
            dd = d[d.depth == depth].sort_values("n_qubits")
            ax.plot(dd.n_qubits, dd.expval_var, marker="o", color=c, label=f"L = {depth}")
        nn = onp.array(ns)
        ax.plot(nn, 1 / (2.0 ** nn + 1), color="#0b0b0b", ls="--", lw=1.3,
                label="Haar-random unitary: 1/(2ⁿ+1)")
        ax.plot(nn, 0.5 ** (nn - 1), color=BASE_C, ls=":", lw=1.3, label="L = 1 analytic: (1/2)ⁿ⁻¹")
        ax.set_yscale("log"); ax.set_xticks(ns)
        ax.set(xlabel="Number of qubits n", ylabel="Var(C) over random θ, x  (log)",
               title=f"Cost concentration, local cost ⟨Z₀⟩ ({nsamp} samples per point)")
        ax.legend(fontsize=8, ncol=2); save(fig, "cost_concentration_barren")

    bn = load("barren_noise_results.csv")
    if bn is not None:
        noises = sorted(p for p in bn.noise.unique() if p > 0)
        ref = bn[bn.noise == 0].set_index("depth")["mean_abs_grad"]
        n = int(bn.n_qubits.iloc[0])
        wbar = 0.75 * n * 4 ** n / (4 ** n - 1)   # mean weight of a random non-identity Pauli string
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        ax = axes[0]
        for c, p in zip(seq_colors(len(noises), "Blues"), noises):
            d = bn[bn.noise == p].sort_values("depth")
            ratio = d.mean_abs_grad.values / ref.loc[d.depth].values
            ax.plot(d.depth, ratio, marker="o", color=c, label=f"p = {p*100:g}%")
        ax.set_yscale("log")
        ax.set(xlabel="Circuit depth L", ylabel="mean|∂C/∂θ| (noisy) / mean|∂C/∂θ| (p = 0)  (log)",
               title="Gradient ratio vs depth")
        ax.legend(fontsize=8, ncol=2)
        ax = axes[1]
        for c, p in zip(seq_colors(len(noises), "Blues"), noises):
            d = bn[bn.noise == p].sort_values("depth")
            ratio = d.mean_abs_grad.values / ref.loc[d.depth].values
            ax.plot(d.depth, onp.log(ratio) / onp.log(1 - 4 * p / 3), marker="o", color=c, lw=1.5,
                    label=f"p = {p*100:g}%")
        Ls = onp.array(sorted(bn.depth.unique()), float)
        ax.plot(Ls, Ls, color=BASE_C, ls=":", lw=1.4, label="k = L  (one qubit damped per layer)")
        ax.plot(Ls, n * Ls, color="#0b0b0b", ls="--", lw=1.2, label=f"k = {n}L  (all qubits damped)")
        ax.plot(Ls, wbar * Ls, color=MLP_C, ls="-.", lw=1.4,
                label=f"k = {wbar:.2f}·L  (mean Pauli weight, {n} qubits)")
        ax.set(xlabel="Circuit depth L", ylabel="k_eff  where ratio = (1 − 4p/3)^k_eff",
               title="Effective number of damping factors")
        ax.legend(fontsize=7.5, loc="upper left")
        fig.suptitle(f"Noise-induced gradient decay, {n} qubits, local cost, random θ "
                     f"({int(bn.n_samples.min())} samples per point, default.mixed)", fontsize=11.5)
        save(fig, "gradient_vs_noise_depth_random")


def circuit_diagram():
    """Diagram of one QNN layer (n = 4, L = 1, with noise), drawn by PennyLane."""
    import pennylane as qml
    from pennylane import numpy as pnp
    from quantum_model import QNN
    m = QNN(4, 1, noise=0.01)
    w = pnp.zeros(m.param_shape(), requires_grad=True)
    X = pnp.zeros((1, 4), requires_grad=False)
    fig, ax = qml.draw_mpl(m._circuit, decimals=None, style="black_white")(X, w)
    # Labels: distinguish the encoding RY(xᵢ) from the trainable RY(θ), RZ(θ); noise channel = Dₚ
    ry = sorted({round(t.get_position()[0], 3) for t in ax.texts if t.get_text() == "RY"})
    for t in ax.texts:
        s, x = t.get_text(), round(t.get_position()[0], 3)
        if s == "DepolarizingChannel":
            t.set_text("$\\mathcal{D}_p$"); t.set_fontsize(15)
        elif s == "RY":
            t.set_text("RY($x_i$)" if x == ry[0] else "RY($\\theta$)"); t.set_fontsize(11)
        elif s == "RZ":
            t.set_text("RZ($\\theta$)"); t.set_fontsize(11)
    fig.suptitle("One QNN layer (n = 4, L = 1): RY(x) encoding → RY, RZ → CNOT ring → "
                 "depolarizing channel → ⟨Z₀⟩", fontsize=11)
    save(fig, "circuit_diagram")


def make_all():
    for f in [noise_plots, depth_plots, qubit_plots, heatmaps, classical_vs_quantum,
              training_curves, barren_plots, circuit_diagram]:
        f()


if __name__ == "__main__":
    make_all()
