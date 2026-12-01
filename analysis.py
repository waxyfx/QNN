"""
analysis.py — statistical analysis of the stored CSV files (a separate module because it is
an independent pipeline step: experiments → statistics → figures → conclusions).

All tests are paired over seeds: for a given seed both compared configurations were
trained on the SAME train/test split. With 5 seeds the tests have low power:
p ≥ 0.05 means "no difference detected", not "no difference".

The "substantial degradation" criterion was specified before experiment C had finished
(at that time only a few runs with p ≤ 0.5 % had completed; it was not formally pre-registered):
    a drop of the mean test accuracy by ≥ 2 percentage points relative to p = 0
    AND a paired t-test p < 0.05.

The OLS interaction model uses classical standard errors (independent, homoscedastic
errors); its p-values are indicative rather than exact.

Output: results/analysis_*.csv and the text summary results/analysis_summary.txt
"""
import numpy as onp
import pandas as pd
from scipy import stats

import config
from metrics import ci95_halfwidth, loglinear_fit, paired_ttest
from metrics import ols as metrics_ols

R = config.RESULTS_DIR
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def by_seed(runs, **cond):
    m = onp.ones(len(runs), bool)
    for k, v in cond.items():
        m &= (runs[k] == v).values
    return runs[m].sort_values("seed").set_index("seed")


def compare(a, b, label_a, label_b, cols=("accuracy", "loss")):
    rows = []
    seeds = sorted(set(a.index) & set(b.index))
    for c in cols:
        d, p = paired_ttest(a.loc[seeds, c], b.loc[seeds, c])
        diffs = a.loc[seeds, c].values - b.loc[seeds, c].values
        rows.append(dict(a=label_a, b=label_b, metric=c, n_seeds=len(seeds),
                         mean_a=a.loc[seeds, c].mean(), mean_b=b.loc[seeds, c].mean(),
                         diff_a_minus_b=d,
                         diff_ci95=float(ci95_halfwidth(onp.std(diffs, ddof=1), len(diffs))),
                         p_value=p))
    return rows


def main():
    runs = pd.read_csv(R / "runs.csv")
    tests = []

    # ---------- MLP vs QNN ----------
    say("=== Classical vs quantum (4 features) ===")
    mlp = by_seed(runs, model="mlp", n_qubits=4)
    q0 = by_seed(runs, model="qnn", n_qubits=4, depth=3, device="default.qubit")
    tests += compare(mlp, q0, "MLP 4-4-1", "QNN 4q L3 p=0", ("accuracy", "loss", "training_time"))
    for n in config.QUBIT_GRID:
        tests += compare(by_seed(runs, model="mlp", n_qubits=n),
                         by_seed(runs, model="qnn", n_qubits=n, depth=3, device="default.qubit"),
                         f"MLP n={n}", f"QNN n={n} L3 p=0", ("accuracy",))

    # ---------- depth ----------
    depths = config.DEPTH_GRID
    D = {d: by_seed(runs, model="qnn", n_qubits=4, depth=d, device="default.qubit") for d in depths}
    for d1, d2 in zip(depths[:-1], depths[1:]):
        tests += compare(D[d2], D[d1], f"L={d2}", f"L={d1}", ("accuracy", "loss", "grad_init_mean"))
    for d in depths[3:]:          # L=3 vs L=2 is already among the adjacent pairs
        tests += compare(D[d], D[2], f"L={d}", "L=2", ("accuracy", "loss"))

    # ---------- noise (C), all on default.mixed ----------
    N = {p: by_seed(runs, model="qnn", n_qubits=4, depth=3, noise=p, device="default.mixed")
         for p in config.NOISE_GRID}
    N = {p: v for p, v in N.items() if len(v)}
    if 0.0 in N:
        say("\n=== Noise vs p=0 (4 qubits, L=3, default.mixed) ===")
        first_sub = None
        for p in sorted(N):
            if p == 0:
                continue
            rows = compare(N[p], N[0.0], f"p={p:g}", "p=0", ("accuracy", "loss", "grad_init_mean"))
            tests += rows
            acc = rows[0]
            substantial = (-acc["diff_a_minus_b"] >= 0.02) and (acc["p_value"] < 0.05)
            if substantial and first_sub is None:
                first_sub = p
            say(f"p={p:<6g} Δacc={acc['diff_a_minus_b']*100:+.2f} pp (p-val {acc['p_value']:.3g})  "
                f"Δloss={rows[1]['diff_a_minus_b']:+.4f} (p-val {rows[1]['p_value']:.3g})  "
                f"substantial={substantial}")
        say(f"First noise level meeting the pre-specified 'substantial degradation' criterion: {first_sub}")
        # equivalence check default.qubit vs default.mixed at p=0
        diff = onp.abs(N[0.0]["accuracy"].values - q0["accuracy"].values).max()
        say(f"Sanity: |acc(default.mixed,p=0) - acc(default.qubit)| max over seeds = {diff:.2e}")
        tests += compare(mlp, N[0.10], "MLP 4-4-1", "QNN p=0.1", ("accuracy",)) if 0.10 in N else []

    # ---------- effective damping exponent of gradients ----------
    damp = []
    nd = pd.read_csv(R / "noise_depth_summary.csv") if (R / "noise_depth_summary.csv").exists() else None
    if nd is not None:
        for depth in sorted(nd.depth.unique()):
            g0 = nd[(nd.depth == depth) & (nd.noise == 0)].grad_init_mean_mean
            a0 = nd[(nd.depth == depth) & (nd.noise == 0)].accuracy_mean
            for _, r in nd[(nd.depth == depth) & (nd.noise > 0)].iterrows():
                ratio = r.grad_init_mean_mean / float(g0.iloc[0])
                damp.append(dict(source="training (grad at init, full train set)", depth=depth,
                                 noise=r.noise, grad_ratio=ratio,
                                 single_qubit_bound=(1 - 4 * r.noise / 3) ** depth,
                                 k_eff=onp.log(ratio) / onp.log(1 - 4 * r.noise / 3),
                                 acc_drop=float(a0.iloc[0]) - r.accuracy_mean))
    bn = pd.read_csv(R / "barren_noise_results.csv") if (R / "barren_noise_results.csv").exists() else None
    if bn is not None:
        for depth in sorted(bn.depth.unique()):
            g0 = float(bn[(bn.depth == depth) & (bn.noise == 0)].mean_abs_grad.iloc[0])
            for _, r in bn[(bn.depth == depth) & (bn.noise > 0)].iterrows():
                ratio = r.mean_abs_grad / g0
                damp.append(dict(source="random parameters (no training)", depth=depth, noise=r.noise,
                                 grad_ratio=ratio, single_qubit_bound=(1 - 4 * r.noise / 3) ** depth,
                                 k_eff=onp.log(ratio) / onp.log(1 - 4 * r.noise / 3), acc_drop=onp.nan))
    if damp:
        dd = pd.DataFrame(damp)
        dd.to_csv(R / "analysis_gradient_damping.csv", index=False)
        say("\n=== Noise-induced gradient damping: ratio = |g|(p)/|g|(0); k_eff from ratio=(1-4p/3)^k_eff ===")
        say(dd.round(4).to_string(index=False))
        # H3: does the accuracy drop grow with depth?
        tr = dd[dd.source.str.startswith("training")]
        for p in sorted(tr.noise.unique()):
            t = tr[tr.noise == p]
            rho, pv = stats.spearmanr(t.depth, t.acc_drop)
            say(f"H3 check p={p:g}: Spearman(depth, accuracy drop) = {rho:+.2f} (p={pv:.3g})")
        rn = dd[dd.source.str.startswith("random")]
        if len(rn):
            for p in sorted(rn.noise.unique()):
                t = rn[rn.noise == p]
                rho, pv = stats.spearmanr(t.depth, t.grad_ratio)
                say(f"random-θ gradient ratio vs depth p={p:g}: Spearman = {rho:+.2f} (p={pv:.3g}); "
                    f"k_eff/L median = {onp.median(t.k_eff / t.depth):.2f}")

    # ---------- noise × depth interaction (OLS with seed fixed effects) ----------
    ndr_path = R / "noise_depth_results.csv"
    if ndr_path.exists():
        ndr = pd.read_csv(ndr_path)
        expected = len(config.DEPTH_GRID) * len(config.NOISE_DEPTH_NOISE_GRID) * len(config.SEEDS)
        if len(ndr) == expected:
            L = ndr.depth.values.astype(float)
            P = ndr.noise.values * 100          # in percent: coefficient = effect per 1 % of noise
            seeds = sorted(ndr.seed.unique())
            S = onp.column_stack([(ndr.seed == s).values for s in seeds[1:]]).astype(float)
            X = onp.column_stack([onp.ones(len(ndr)), L, P, L * P, S])
            names = ["intercept", "depth L", "noise p (%)", "L × p (%)"] + [f"seed {s}" for s in seeds[1:]]
            res = []
            for target, y in [("accuracy", ndr.accuracy.values),
                              ("loss", ndr.loss.values),
                              ("log10 grad_init_mean", onp.log10(ndr.grad_init_mean.values))]:
                for sub, mask in [("all depths", onp.ones(len(ndr), bool)),
                                  ("depth ≥ 2", ndr.depth.values >= 2)]:
                    r = metrics_ols(y[mask], X[mask], names)
                    r.insert(0, "subset", sub)
                    r.insert(0, "target", target)
                    res.append(r)
            res = pd.concat(res)
            res.to_csv(R / "analysis_interaction.csv", index=False)
            say("\n=== Noise × depth interaction: y = b0 + b1·L + b2·p + b3·L·p + seed FE ===")
            say(res[~res.term.str.startswith("seed")].round(5).to_string(index=False))

    # ---------- qubits ----------
    Q = {n: by_seed(runs, model="qnn", n_qubits=n, depth=3, device="default.qubit") for n in config.QUBIT_GRID}
    for n in config.QUBIT_GRID[1:]:
        tests += compare(Q[n], Q[2], f"n={n}", "n=2", ("accuracy", "grad_init_mean"))
    qs = pd.read_csv(R / "qubits_summary.csv")
    b, r2 = loglinear_fit(qs.n_qubits, qs.grad_init_mean_mean)
    say(f"\n=== Trained-model gradient at init vs qubits (L=3): ln|g| slope = {b:.3f} per qubit "
        f"(×{onp.exp(2*b):.2f} per +2 qubits), R²={r2:.3f}")

    # ---------- barren plateau fits ----------
    bp = pd.read_csv(R / "barren_plateau_results.csv")
    fits = []
    for (cost, depth), g in bp.groupby(["cost", "depth"]):
        g = g.sort_values("n_qubits")
        b1, r21 = loglinear_fit(g.n_qubits, g.grad_var_all)
        b2, r22 = loglinear_fit(g.n_qubits, g.expval_var)
        fits.append(dict(cost=cost, depth=depth, var_grad_log2_slope=b1 / onp.log(2), var_grad_R2=r21,
                         var_cost_log2_slope=b2 / onp.log(2), var_cost_R2=r22,
                         var_cost_over_haar_n8=float(g[g.n_qubits == 8].expval_var.iloc[0]) * (2 ** 8 + 1)))
    fits = pd.DataFrame(fits)
    fits.to_csv(R / "analysis_barren_fits.csv", index=False)
    say("\n=== Barren plateau: log2 Var vs n slopes (−1 ⇒ Var ∝ 2^-n) ===")
    say(fits.round(3).to_string(index=False))
    haar = bp[bp.depth >= 12][["cost", "depth", "n_qubits", "expval_var"]].copy()
    haar["haar_prediction"] = 1 / (2 ** haar.n_qubits + 1)
    haar["ratio"] = haar.expval_var / haar.haar_prediction
    say("Var(C) / Haar value 1/(2^n+1) for depth ≥ 12: "
        f"min {haar.ratio.min():.2f}, max {haar.ratio.max():.2f}, mean {haar.ratio.mean():.2f}")
    d1 = bp[(bp.depth == 1) & (bp.cost == "local")].sort_values("n_qubits")
    say("Local cost, L=1: Var(C) vs analytic (1/2)^(n-1): " + ", ".join(
        f"n={int(r.n_qubits)}: {r.expval_var:.4f} vs {0.5 ** (r.n_qubits - 1):.4f}" for _, r in d1.iterrows()))

    # ---------- robustness ----------
    rb = R / "robustness_results.csv"
    if rb.exists():
        rob = pd.read_csv(rb)
        say("\n=== Input-noise robustness: accuracy drop vs σ=0 ===")
        for s in sorted(rob.sigma.unique()):
            if s == 0:
                continue
            drops = {}
            for m in ["mlp", "qnn"]:
                a0 = rob[(rob.model == m) & (rob.sigma == 0)].set_index("seed").accuracy
                a1 = rob[(rob.model == m) & (rob.sigma == s)].set_index("seed").accuracy
                drops[m] = (a0 - a1).sort_index()
            d, p = paired_ttest(drops["mlp"], drops["qnn"])
            tests.append(dict(a=f"MLP drop σ={s}", b=f"QNN drop σ={s}", metric="accuracy_drop",
                              n_seeds=len(drops["mlp"]), mean_a=drops["mlp"].mean(),
                              mean_b=drops["qnn"].mean(), diff_a_minus_b=d,
                              diff_ci95=float(ci95_halfwidth(
                                  onp.std(drops["mlp"].values - drops["qnn"].values, ddof=1),
                                  len(drops["mlp"]))),
                              p_value=p))
            say(f"σ={s}: MLP drop {drops['mlp'].mean()*100:.2f} pp, QNN drop {drops['qnn'].mean()*100:.2f} pp, "
                f"paired p={p:.3g}")

    tdf = pd.DataFrame(tests)
    tdf.to_csv(R / "analysis_tests.csv", index=False)
    say("\n=== All paired tests ===")
    say(tdf.round(4).to_string(index=False))
    (R / "analysis_summary.txt").write_text("\n".join(OUT), encoding="utf-8")


if __name__ == "__main__":
    main()
