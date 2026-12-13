import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from model import run, P
from data import load, acf

R = 50
q01 = np.quantile(load().values, 0.01)
seed = 100


def go(**kw):
    global seed
    seed += 1
    b = P["burn"]
    out = []
    for cfg, x in [("control", dict(h=0)), ("short", dict(side=1)), ("long", dict(side=-1))]:
        o = run(R=R, seed=seed, **{**kw, **x})
        r = o["r"][:, b:]
        m = dict(quote=o["quote"][:, b:].mean(1), mpnl=o["mpnl"][:, -1] - o["mpnl"][:, b]) if "nm" in kw else {}
        out.append(pd.DataFrame(dict(cfg=cfg, **kw, seed=seed, rep=np.arange(R), rv=r.std(1) * np.sqrt(252),
                                     kurt=kurtosis(r, axis=1), crash=(r < q01).mean(1), ac1=acf(r, 1),
                                     acabs=acf(np.abs(r), 1), gam=o["gam"][:, b:].mean(1),
                                     share=o["flow"][:, b:].sum(1) / o["vol"][:, b:].sum(1),
                                     pnl=o["pnl"][:, -1] - o["pnl"][:, b], **m)))
    return pd.concat(out)


go().to_csv("results/h1.csv", index=False)
pd.concat([go(kappa=x) for x in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]]).to_csv("results/kappa.csv", index=False)
pd.concat([go(h=h, k=k) for k in [0.002, 0.005, 0.01] for h in [1, 2, 5, 10, 21]]).to_csv("results/h2.csv", index=False)
pd.concat([go(hk=x) for x in [0.1, 0.2, 0.3, 0.4, 0.5]]).to_csv("results/herding.csv", index=False)
pd.concat([go(psi=x) for x in [0, 0.125, 0.25, 0.375, 0.5]]).to_csv("results/liquidity.csv", index=False)
pd.concat([go(nm=m, imax=i) for i in [0.1, np.inf] for m in [0, 10, 20, 40, 80]]).to_csv("results/mm.csv", index=False)
