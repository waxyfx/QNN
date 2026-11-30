"""
metrics.py — функции качества и статистики.

Используется scipy.stats (scipy уже установлен как зависимость scikit-learn,
новых пакетов не добавляется) — для парного t-теста и линейной регрессии.
"""
import numpy as onp
import pandas as pd
from pennylane import numpy as pnp
from scipy import stats

EPS = 1e-7


def bce_loss(p, y):
    """Binary cross-entropy, среднее по батчу.

    p обрезается в [EPS, 1-EPS]: иначе при p = 0 или 1 получится log(0) = -inf.
    (У QNN p = (1+<Z>)/2 вполне может стать ровно 0 или 1.)
    """
    p = pnp.clip(p, EPS, 1 - EPS)
    return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))


def accuracy(p, y) -> float:
    pred = (onp.asarray(p) >= 0.5).astype(float)
    return float((pred == onp.asarray(y)).mean())


def grad_stats(grad):
    """mean(|g|) и std(g) по всем параметрам одного градиента."""
    g = onp.asarray(grad).ravel()
    return float(onp.mean(onp.abs(g))), float(onp.std(g))


def ci95_halfwidth(std, count):
    """Полуширина 95% доверительного интервала среднего по t-распределению.

    При 5 seed t_{0.975, 4} = 2.776: интервал ≈ ±1.24·std. Предполагается
    приблизительная нормальность метрики по seed — при n = 5 это допущение,
    а не проверенный факт.
    """
    count = onp.asarray(count, float)
    t = onp.where(count > 1, stats.t.ppf(0.975, onp.maximum(count - 1, 1)), onp.nan)
    return t * onp.asarray(std, float) / onp.sqrt(count)


def aggregate(df: pd.DataFrame, group_cols, value_cols) -> pd.DataFrame:
    """mean, std, count и 95% CI (полуширина) для каждой конфигурации.

    std — выборочное стандартное отклонение (ddof=1) по seed.
    """
    agg = df.groupby(group_cols)[value_cols].agg(["mean", "std", "count"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    for c in value_cols:
        agg[f"{c}_ci95"] = ci95_halfwidth(agg[f"{c}_std"], agg[f"{c}_count"])
    return agg.reset_index()


def ols(y, X, names):
    """Обычная линейная регрессия y = Xβ + ε с классическими стандартными ошибками.

    Возвращает DataFrame: коэффициент, SE, 95% CI, p-value (t-распределение).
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
    """Парный t-тест (одинаковые seed = одинаковые split'ы у обеих моделей).

    Возвращает (mean разности a-b, p-value). При 5 seed мощность теста мала:
    p > 0.05 означает «различие не обнаружено», а не «различия нет».
    """
    a, b = onp.asarray(a, float), onp.asarray(b, float)
    d = a - b
    if onp.allclose(d, d[0]):
        return float(d.mean()), float("nan")
    t = stats.ttest_rel(a, b)
    return float(d.mean()), float(t.pvalue)


def loglinear_fit(x, y):
    """Подгонка log(y) = a + b·x. Возвращает (b, R²). b<0 ⇒ экспоненциальное убывание."""
    x = onp.asarray(x, float)
    y = onp.asarray(y, float)
    mask = y > 0
    res = stats.linregress(x[mask], onp.log(y[mask]))
    return float(res.slope), float(res.rvalue ** 2)
