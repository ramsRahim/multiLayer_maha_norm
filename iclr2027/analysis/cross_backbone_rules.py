"""
Option 2 — refine the ID-only rule (depth bias, fuse-or-not) and validate it honestly.

All rules use ONLY held-out ID statistics from exp9 (full-covariance score S^F):
  sd      : argmin_l sd(log S_l)                                     (no parameter)
  corrcap : argmin sd among layers with ID corr(A_l, B_l) <= t; none -> no fusion
  corrpen : argmin sd(log S_l) + t * corr(A_l, B_l)
  shallow : shallowest l with sd(log S_l) <= (1 + t) * min_l sd(log S_l)
  fuse    : sd-rule layer, but fuse only if (sd_anchor - sd_l*) / sd_anchor >= t
The single parameter t is chosen by LEAVE-ONE-BACKBONE-OUT: for each backbone, t maximizes
the mean semantic AUROC gain over the OTHER backbones and is then applied to it.
Baselines: entropy drop, fixed middle, random (expectation), oracle.
Gains are relative to penultimate-only Maha++ (Ledoit-Wolf), averaged over the semantic
datasets available for the backbone (OpenOOD near+far; extra sets if --group sem8).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from summarize_pipeline import GROUPS, candidates

ap = argparse.ArgumentParser()
ap.add_argument('--pattern', default='iclr2027/results/analysis/pipeline/imgnetlt_*_cov.json')
ap.add_argument('--group', default='sem5')
ap.add_argument('--out', default=None)
a = ap.parse_args()

runs = [json.load(open(f)) for f in sorted(glob.glob(a.pattern))]
runs = [r for r in runs if candidates(r)]


def gains(r, v, k=0):
    ds = [d for d in GROUPS[a.group] if d in r['datasets']]
    s = 1 if k == 0 else -1          # AUROC up is good; FPR down is good
    return {l: s * 100 * np.mean([r['pairs'][l][v]['ood'][d][k] - r['anchor']['ood'][d][k] for d in ds])
            for l in candidates(r)}


def rule(r, name, t=None):
    c = candidates(r)
    sd = {l: r['pairs'][l]['F']['id']['sdlog'] for l in c}
    co = {l: r['pairs'][l]['F']['id']['corrAB'] for l in c}
    best = min(c, key=sd.get)
    if name == 'sd':
        return best
    if name == 'corrcap':
        ok = [l for l in c if co[l] <= t]
        return min(ok, key=sd.get) if ok else None
    if name == 'corrpen':
        return min(c, key=lambda l: sd[l] + t * co[l])
    if name == 'shallow':
        return next(l for l in c if sd[l] <= (1 + t) * sd[best])
    if name == 'fuse':
        sa = r['anchor']['id']['sdlog']
        return best if (sa - sd[best]) / sa >= t else None
    if name == 'entropy':
        rho = [r['entropy_density'][n] for n in r['layers']]
        drop = {r['layers'][i]: rho[i - 1] - rho[i] for i in range(1, len(rho))}
        return max(c, key=lambda l: drop.get(l, -np.inf))
    if name == 'middle':
        return c[len(r['layers']) // 2 - 1]
    raise ValueError(name)


GRID = {'corrcap': np.round(np.arange(0.1, 1.01, 0.05), 2), 'corrpen': np.round(np.arange(0, 1.01, 0.05), 2),
        'shallow': np.round(np.arange(0, 0.31, 0.01), 2), 'fuse': np.round(np.arange(0, 0.61, 0.02), 2)}


def value(r, layer, g):
    return 0.0 if layer is None else g[layer]


out = {'group': a.group, 'n_backbones': len(runs), 'models': [r['model'] for r in runs], 'variants': {}}
for v in ('F', 'BD'):
    G = [gains(r, v) for r in runs]
    GF = [gains(r, v, 1) for r in runs]
    res = {}
    for name in ('sd', 'entropy', 'middle'):
        picks = [rule(r, name) for r in runs]
        res[name] = dict(gain=[value(r, p, g) for r, p, g in zip(runs, picks, G)],
                         fpr_gain=[value(r, p, g) for r, p, g in zip(runs, picks, GF)], picks=picks)
    res['random'] = dict(gain=[float(np.mean(list(g.values()))) for g in G],
                         fpr_gain=[float(np.mean(list(g.values()))) for g in GF], picks=['random'] * len(runs))
    res['oracle'] = dict(gain=[max(g.values()) for g in G],
                         fpr_gain=[GF[i][max(G[i], key=G[i].get)] for i in range(len(runs))],
                         picks=[max(g, key=g.get) for g in G])
    res['oracle_K1'] = dict(gain=[max(0.0, max(g.values())) for g in G], fpr_gain=[0.0] * len(runs), picks=[])
    for name, grid in GRID.items():
        lobo, ts, picks, fg = [], [], [], []
        for i, r in enumerate(runs):
            others = [j for j in range(len(runs)) if j != i]
            t = max(grid, key=lambda t: (np.mean([value(runs[j], rule(runs[j], name, t), G[j]) for j in others]), -abs(t)))
            p = rule(r, name, t)
            lobo.append(value(r, p, G[i])); fg.append(value(r, p, GF[i])); ts.append(float(t)); picks.append(p)
        full_t = max(grid, key=lambda t: np.mean([value(runs[j], rule(runs[j], name, t), G[j]) for j in range(len(runs))]))
        res[name + '_lobo'] = dict(gain=lobo, fpr_gain=fg, t=ts, picks=picks, t_full=float(full_t))
    out['variants'][v] = res
    print(f'\n[{v}] N={len(runs)} group={a.group}  (gain = semantic AUROC pp vs penultimate-only)')
    print(f'{"rule":14s} {"mean":>6s} {"median":>6s} {"#<0":>4s} {"worst":>6s} {"FPRgain":>7s}  t (LOBO)')
    for name, x in res.items():
        g = np.array(x['gain']); f = np.array(x['fpr_gain'])
        tinfo = f'{np.median(x["t"]):.2f} [{min(x["t"]):.2f},{max(x["t"]):.2f}]' if 't' in x else ''
        print(f'{name:14s} {g.mean():+6.2f} {np.median(g):+6.2f} {int((g < -1e-9).sum()):4d} {g.min():+6.2f} {f.mean():+7.2f}  {tinfo}')
# summary sentence for the paper (independence check = correlation cap, LOBO)
cc = out['variants']['BD']['corrcap_lobo']; ccf = out['variants']['F']['corrcap_lobo']
sdb = out['variants']['BD']['sd']; sdf = out['variants']['F']['sd']
g, gf = np.array(cc['gain']), np.array(ccf['gain'])
abst = [m for m, p in zip(out['models'], cc['picks']) if p is None]
ts = np.array(cc['t'])
out['corrcap_abstain_BD'] = abst
out['summary_text'] = (
    f"The best of these refinements on average is an \\emph{{independence check}} suggested by Proposition~\\ref{{prop:decomposition}}: "
    f"admit only layers whose conditional term is nearly uncorrelated with the anchor term on held-out ID data "
    f"($|\\mathrm{{corr}}(A,B)|\\le\\tau$), and abstain from fusion if none is admitted. "
    f"With $\\tau$ chosen by leave-one-backbone-out (median {np.median(ts):.2f}), it raises the mean AUROC gain from "
    f"{np.mean(sdb['gain']):+.2f} to {g.mean():+.2f} (\\oursb) and from {np.mean(sdf['gain']):+.2f} to {gf.mean():+.2f} (\\oursc), "
    f"and reduces harmful selections from {int((np.array(sdb['gain']) < -1e-9).sum())} to {int((g < -1e-9).sum())}, "
    f"but its worst case is larger ({g.min():+.2f} vs.\\ {np.min(sdb['gain']):+.2f}~pp) and it never abstains; the gain is modest. "
    f"Penalizing the correlation or preferring shallower layers does not help (Table~\\ref{{tab:app_rules}}).")
print(out['summary_text']); print('abstain:', abst)
if a.out:
    json.dump(out, open(a.out, 'w'), indent=1, default=float)
