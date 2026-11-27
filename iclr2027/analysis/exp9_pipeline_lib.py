import numpy as np

def lw_from(G, q, n):
    p = G.shape[0]; emp = G / n
    mu = float(np.trace(emp) / p); d_ = float(np.sum(emp ** 2))
    beta_ = (1.0 / (p * n)) * (q / n - d_); delta = (d_ - p * mu ** 2) / p
    beta = min(beta_, delta)
    shr = 0.0 if (delta <= 0 or beta <= 0) else float(np.clip(beta / delta, 0, 1))
    cov = (1.0 - shr) * emp
    cov.flat[::p + 1] += shr * mu
    return cov


def class_means(x, y, C):
    m = np.zeros((C, x.shape[1])); np.add.at(m, y, x)
    return m / np.bincount(y, minlength=C).clip(min=1)[:, None]


def eff_rank(ev):
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


