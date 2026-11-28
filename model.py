import numpy as np

P = dict(nf=50, nc=50, nn=40, T=1250, burn=250,
         a=0.0024, sf=0.107, c=0.03, sc=0.5, sn=0.1, eps=0.001, hk=0.2, th=0.1)


def run(R=30, seed=0, **kw):
    p = {**P, **kw}
    g = np.random.default_rng(seed)
    nf, nc, nn, T = p["nf"], p["nc"], p["nn"], p["T"]
    N = nf + nc + nn
    a = p["a"] * g.uniform(0.5, 1.5, nf)
    c = p["c"] * g.uniform(0.5, 1.5, nc)

    x = np.full(R, np.log(100.0))
    r = np.zeros(R)
    d0 = np.zeros(R)
    on = g.random((R, nc)) < 0.5

    out = {k: np.zeros((R, T)) for k in ["x", "r", "q", "vol"]}
    for t in range(T):
        df = a * (np.log(100.0) - x)[:, None] + p["sf"] * g.standard_normal((R, nf))
        dc = on * (c * r[:, None] + p["sc"] * g.standard_normal((R, nc)))
        dn = p["sn"] * g.standard_normal((R, nn))
        d = df.sum(1) + dc.sum(1) + dn.sum(1)
        r = (d - p["th"] * d0) / N
        x = x + r
        d0 = d

        q = on.mean(1, keepdims=True)
        u = g.random((R, nc))
        on = np.where(on, u > p["eps"] + p["hk"] * (1 - q), u < p["eps"] + p["hk"] * q)

        out["x"][:, t] = x
        out["r"][:, t] = r
        out["q"][:, t] = q[:, 0]
        out["vol"][:, t] = np.abs(df).sum(1) + np.abs(dc).sum(1) + np.abs(dn).sum(1)
    return out
