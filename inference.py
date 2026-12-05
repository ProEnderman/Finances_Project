import numpy as np
from scipy import stats


def boot(f, x, B=5000, seed=0):
    g = np.random.default_rng(seed)
    return np.percentile([f(x[g.integers(0, len(x), len(x))]) for _ in range(B)], [2.5, 97.5])


def paired(a, b, alt="two-sided"):
    d = np.asarray(a) - np.asarray(b)
    t = stats.ttest_1samp(d, 0, alternative=alt)
    ci = stats.ttest_1samp(d, 0).confidence_interval()
    dz = lambda x: x.mean() / x.std(ddof=1)
    lo, hi = boot(dz, d)
    return dict(test="paired t", n=len(d), stat=t.statistic, p=t.pvalue, est=d.mean(), lo=ci.low, hi=ci.high,
                es="d_z", es_val=dz(d), es_lo=lo, es_hi=hi, shapiro=stats.shapiro(d).pvalue)


def signed(a, b, alt="two-sided"):
    d = np.asarray(a) - np.asarray(b)
    w = stats.wilcoxon(d, alternative=alt)
    hl = lambda x: np.median((x[:, None] + x[None, :])[np.triu_indices(len(x))] / 2)
    rb = lambda x: (stats.rankdata(np.abs(x)) * np.sign(x)).sum() / stats.rankdata(np.abs(x)).sum()
    lo, hi = boot(hl, d)
    rlo, rhi = boot(rb, d)
    return dict(test="Wilcoxon signed-rank", n=len(d), stat=w.statistic, p=w.pvalue, est=hl(d), lo=lo, hi=hi,
                es="rank-biserial", es_val=rb(d), es_lo=rlo, es_hi=rhi)


def spearman(x, y, alt="two-sided"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = stats.spearmanr(x, y, alternative=alt)
    lo, hi = boot(lambda i: stats.spearmanr(x[i], y[i]).statistic, np.arange(len(x)))
    return dict(test="Spearman", n=len(x), stat=s.statistic, p=s.pvalue, est=s.statistic, lo=lo, hi=hi,
                es="rho", es_val=s.statistic, es_lo=lo, es_hi=hi)


def ols(X, y, names):
    X = np.column_stack([np.ones(len(y)), X])
    Xi = np.linalg.inv(X.T @ X)
    b = Xi @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    se = np.sqrt(np.diag(Xi @ (X.T * e ** 2) @ X @ Xi * n / (n - k)))
    q = stats.t.ppf(0.975, n - k)
    return [dict(term=m, coef=b[i], se=se[i], t=b[i] / se[i], p=2 * stats.t.sf(abs(b[i] / se[i]), n - k),
                 lo=b[i] - q * se[i], hi=b[i] + q * se[i], r2=1 - e.var() / y.var()) for i, m in enumerate(["const"] + names)]


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]), 1)
    out = np.empty_like(p)
    out[o] = adj
    return out
