import numpy as np
import pandas as pd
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
