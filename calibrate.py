import itertools
import numpy as np
import pandas as pd
from model import run
from data import load, moments, block_boot, NAMES

r = load().values
m0 = moments(r)
se = block_boot(r, moments).std(0)
grid = dict(sc=[0.6, 0.7, 0.8], sn=[0.01, 0.02, 0.05], eps=[0.0001, 0.0002, 0.0005], hk=[0.1, 0.15, 0.2, 0.3], th=[0.08, 0.1, 0.12, 0.14])

rows = []
for q in itertools.product(*grid.values()):
    kw = dict(zip(grid, q))
    o = run(R=30, seed=1, T=len(r) + 250, h=0, **kw)
    m = moments(o["r"][:, 250:]).mean(0)
    rows.append({**kw, **dict(zip(NAMES, m)), "J": (((m - m0) / se) ** 2).sum()})

df = pd.DataFrame(rows).sort_values("J")
df.to_csv("results/calibration.csv", index=False)
print(pd.DataFrame([m0, se], index=["real", "se"], columns=NAMES).round(4))
print(df.head(10).round(4).to_string(index=False))
