import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kurtosis


def load(path="data/stockdata.csv", col="GSPC"):
    d = pd.read_csv(path, parse_dates=["Date"], index_col="Date")[col]
    return np.log(d).diff().dropna()


def acf(r, k):
    r = r - r.mean(-1, keepdims=True)
    return (r[..., :-k] * r[..., k:]).mean(-1) / r.var(-1)


def moments(r):
    r = np.asarray(r)
    a = np.abs(r)
    return np.stack([r.std(-1), kurtosis(r, axis=-1), acf(r, 1), acf(a, 1), acf(a, 10), acf(a, 25), acf(a, 50)], -1)


NAMES = ["std", "kurt", "acf r 1", "acf |r| 1", "acf |r| 10", "acf |r| 25", "acf |r| 50"]


def garch_filter(r, w, a, b):
    v = np.empty(len(r))
    v[0] = r.var()
    for t in range(1, len(r)):
        v[t] = w + a * r[t - 1] ** 2 + b * v[t - 1]
    return v


def garch_nll(q, r):
    w, a, b = q
    if w <= 0 or a < 0 or b < 0 or a + b >= 1:
        return 1e10
    v = garch_filter(r, w, a, b)
    return 0.5 * np.sum(np.log(v) + r ** 2 / v)


def garch_fit(r):
    r = np.asarray(r) - np.mean(r)
    return minimize(garch_nll, [r.var() * 0.05, 0.08, 0.9], args=(r,), method="Nelder-Mead",
                    options=dict(xatol=1e-10, fatol=1e-8, maxiter=5000)).x


def garch_se(r, q):
    r = np.asarray(r) - np.mean(r)
    e = np.abs(q) * 1e-3
    H = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            di, dj = np.eye(3)[i] * e[i], np.eye(3)[j] * e[j]
            H[i, j] = (garch_nll(q + di + dj, r) - garch_nll(q + di - dj, r) - garch_nll(q - di + dj, r) + garch_nll(q - di - dj, r)) / (4 * e[i] * e[j])
    return np.sqrt(np.diag(np.linalg.inv(H)))


def block_boot(r, f, B=500, L=50, seed=0):
    g = np.random.default_rng(seed)
    r = np.asarray(r)
    n = len(r)
    k = n // L
    idx = g.integers(0, n - L, (B, k))[..., None] + np.arange(L)
    return f(r[idx.reshape(B, -1)])
