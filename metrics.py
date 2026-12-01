"""
metrics.py — performance metrics and statistics.

scipy.stats is used for the paired t-test and linear regression (SciPy is already
installed as a dependency of scikit-learn; no extra package is needed).
"""
import numpy as onp
import pandas as pd
from pennylane import numpy as pnp
from scipy import stats

EPS = 1e-7


def bce_loss(p, y):
    """Binary cross-entropy, averaged over the batch.

    p is clipped to [EPS, 1-EPS]; otherwise p = 0 or 1 would give log(0) = -inf.
    (For the QNN, p = (1+<Z>)/2 can be exactly 0 or 1.)
    """
    p = pnp.clip(p, EPS, 1 - EPS)
    return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))


def accuracy(p, y) -> float:
    pred = (onp.asarray(p) >= 0.5).astype(float)
    return float((pred == onp.asarray(y)).mean())


def grad_stats(grad):
    """mean(|g|) and std(g) over all parameters of one gradient."""
    g = onp.asarray(grad).ravel()
    return float(onp.mean(onp.abs(g))), float(onp.std(g))


def ci95_halfwidth(std, count):
    """Half-width of the 95 % confidence interval of the mean (t distribution).

    With 5 seeds t_{0.975, 4} = 2.776, so the interval is ≈ ±1.24·std. It assumes the
    metric is approximately normal across seeds — an assumption, not a verified fact, at n = 5.
    """
    count = onp.asarray(count, float)
    t = onp.where(count > 1, stats.t.ppf(0.975, onp.maximum(count - 1, 1)), onp.nan)
    return t * onp.asarray(std, float) / onp.sqrt(count)


def aggregate(df: pd.DataFrame, group_cols, value_cols) -> pd.DataFrame:
    """mean, std, count and 95 % CI half-width for every configuration.

    std is the sample standard deviation (ddof=1) across seeds.
    """
    agg = df.groupby(group_cols)[value_cols].agg(["mean", "std", "count"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    for c in value_cols:
        agg[f"{c}_ci95"] = ci95_halfwidth(agg[f"{c}_std"], agg[f"{c}_count"])
    return agg.reset_index()


def ols(y, X, names):
    """Ordinary least squares y = Xβ + ε with classical (homoscedastic, independent-error)
    standard errors.

    Returns a DataFrame: coefficient, SE, 95 % CI, p-value (t distribution).
    """
    y = onp.asarray(y, float)
    X = onp.asarray(X, float)
    n, k = X.shape
    beta, *_ = onp.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    sigma2 = resid @ resid / dof
    cov = sigma2 * onp.linalg.inv(X.T @ X)
    se = onp.sqrt(onp.diag(cov))
    tval = beta / se
    pval = 2 * stats.t.sf(onp.abs(tval), dof)
    tq = stats.t.ppf(0.975, dof)
    r2 = 1 - resid @ resid / onp.sum((y - y.mean()) ** 2)
    return pd.DataFrame(dict(term=names, coef=beta, se=se, ci95_low=beta - tq * se,
                             ci95_high=beta + tq * se, p_value=pval, dof=dof, R2=r2))


def paired_ttest(a, b):
    """Paired t-test (same seed = same split for both arms).

    Returns (mean of a-b, p-value). With 5 seeds the test has low power:
    p > 0.05 means "no difference detected", not "no difference".
    """
    a, b = onp.asarray(a, float), onp.asarray(b, float)
    d = a - b
    if onp.allclose(d, d[0]):
        return float(d.mean()), float("nan")
    t = stats.ttest_rel(a, b)
    return float(d.mean()), float(t.pvalue)


def loglinear_fit(x, y):
    """Fit log(y) = a + b·x. Returns (b, R²); b < 0 means exponential decay."""
    x = onp.asarray(x, float)
    y = onp.asarray(y, float)
    mask = y > 0
    res = stats.linregress(x[mask], onp.log(y[mask]))
    return float(res.slope), float(res.rvalue ** 2)
