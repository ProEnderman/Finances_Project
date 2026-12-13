import numpy as np
from scipy.special import ndtr

P = dict(nf=50, nc=50, nn=40, no=40, nd=20, T=1250, burn=250,
         a=0.0024, sf=0.107, c=0.03, sc=0.7, sn=0.01, eps=0.0002, hk=0.2,
         kappa=0.2, tau=21, h=1, k=0.002, side=1,
         garch=(2.83e-6, 0.113, 0.868), th=0.12, psi=0.0,
         nm=0, cm=2.0, lam=0.1, imax=0.2, ms=0.001)


def greeks(S, K, tau, sig, cp):
    v = sig * np.sqrt(tau)
    d1 = np.log(S / K) / v + 0.5 * v
    phi = np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi)
    price = cp * (S * ndtr(cp * d1) - K * ndtr(cp * (d1 - v)))
    return price, ndtr(d1) - (cp < 0), phi / (S * v)


def run(R=30, seed=0, **kw):
    p = {**P, **kw}
    g = np.random.default_rng(seed)
    nf, nc, nn, no, nd, T, h = p["nf"], p["nc"], p["nn"], p["no"], p["nd"], p["T"], p["h"]
    nm, cm, lam = p["nm"], p["cm"], p["lam"]
    N = nf + nc + nn + no + nd
    w0, al, be = p["garch"]
    dt = 1 / 252
    a = p["a"] * g.uniform(0.5, 1.5, nf)
    c = p["c"] * g.uniform(0.5, 1.5, nc)
    oi = p["kappa"] * N * 0.2 * np.sqrt(np.pi * p["tau"] * dt) / no

    x = np.full(R, np.log(100.0))
    r = np.zeros(R)
    d0 = np.zeros(R)
    on = g.random((R, nc)) < 0.5
    v = np.full(R, w0 / (1 - al - be))
    cp = g.choice([-1.0, 1.0], (R, no))
    K = 100 * np.exp(g.uniform(-0.05, 0.05, (R, no)))
    ex = g.integers(1, p["tau"] + 1, (R, no)).astype(float)
    n = p["side"] * oi * np.ones((R, no))
    own = np.arange(no) % nd
    M = (own[:, None] == np.arange(nd)).astype(float)
    pos = np.zeros((R, nd))
    cash = np.zeros((R, nd))
    I = np.zeros((R, nm))
    mcash = np.zeros((R, nm))
    ph = np.arange(nd) % max(h, 1)
    prem = greeks(100.0, K, ex * dt, np.sqrt(252 * v)[:, None], cp)[0]
    cash += (n * prem) @ M

    out = {k: np.zeros((R, T)) for k in ["x", "r", "sig", "q", "gam", "flow", "vol", "pnl", "quote", "mpnl"]}
    for t in range(T):
        S = np.exp(x)
        df = a * (np.log(100.0) - x)[:, None] + p["sf"] * g.standard_normal((R, nf))
        dc = on * (c * r[:, None] + p["sc"] * g.standard_normal((R, nc)))
        dn = p["sn"] * g.standard_normal((R, nn))

        sig = np.sqrt(252 * v)
        le = np.sqrt(2 / np.pi) * p["k"] / (sig * np.sqrt(max(h, 1) * dt))
        sl = sig * np.sqrt(np.maximum(1 + p["side"] * le, 0.1))
        d = df.sum(1) + dc.sum(1) + dn.sum(1)
        act = np.abs(I) < p["imax"]
        z = d - p["th"] * d0 - lam * I.sum(1)
        L = (sig / 0.2) ** p["psi"]
        Dn = N + cm * act.sum(1)
        r = z * L / Dn
        dh = np.zeros((R, nd))
        j = (h > 0) & ((t + ph) % max(h, 1) == 0)
        if j.any():
            for _ in range(20):
                r0 = r
                de = greeks(S[:, None] * np.exp(r)[:, None], K, (ex - t) * dt, sl[:, None], cp)[1]
                dh = ((n * de) @ M - pos) * j
                r = (z + dh.sum(1)) * L / Dn
            w = np.abs(r - r0) > 1e-10
            while w.any():
                de = greeks(S[:, None] * np.exp(r)[:, None], K, (ex - t) * dt, sl[:, None], cp)[1]
                e = ((n * de) @ M - pos) * j
                r1 = (r + (z + e.sum(1)) * L / Dn) / 2
                dh[w] = e[w]
                w &= np.abs(r1 - r) > 1e-12
                r = np.where(w, r1, r)
        x = x + r
        S = np.exp(x)
        y = -cm * act * r[:, None] - lam * I
        I += y
        mcash -= (y - 0.5 * p["ms"] * np.abs(y)) * S[:, None]
        d0 = d + dh.sum(1)
        pos += dh
        cash -= (dh + 0.5 * p["k"] * np.abs(dh)) * S[:, None]
        ga = greeks(S[:, None], K, (ex - t) * dt, sl[:, None], cp)[2]

        due = ex <= t + 1
        if due.any():
            cash -= (due * n * np.maximum(cp * (S[:, None] - K), 0)) @ M
            K = np.where(due, S[:, None] * np.exp(g.uniform(-0.05, 0.05, (R, no))), K)
            ex = np.where(due, t + 1 + p["tau"], ex)
            prem = greeks(S[:, None], K, p["tau"] * dt, sl[:, None], cp)[0]
            cash += (due * n * prem) @ M

        v = w0 + al * r ** 2 + be * v
        q = on.mean(1, keepdims=True)
        u = g.random((R, nc))
        on = np.where(on, u > p["eps"] + p["hk"] * (1 - q), u < p["eps"] + p["hk"] * q)

        val = greeks(S[:, None], K, (ex - t - 1) * dt, sl[:, None], cp)[0]
        out["x"][:, t] = x
        out["r"][:, t] = r
        out["sig"][:, t] = sig
        out["q"][:, t] = q[:, 0]
        out["gam"][:, t] = -(n * ga).sum(1) * S / N
        out["flow"][:, t] = np.abs(dh).sum(1)
        out["vol"][:, t] = np.abs(df).sum(1) + np.abs(dc).sum(1) + np.abs(dn).sum(1) + np.abs(dh).sum(1) + np.abs(y).sum(1)
        out["pnl"][:, t] = (cash + pos * S[:, None]).sum(1) - (n * val).sum(1)
        out["quote"][:, t] = act.sum(1) / max(nm, 1)
        out["mpnl"][:, t] = (mcash + I * S[:, None]).sum(1)
    return out
