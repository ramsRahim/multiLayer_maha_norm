"""Paired bootstrap CIs for LSF vs Mahalanobis++ (and vs the previous B4 layer) on near+far OOD."""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

npz, pipe_json, out = sys.argv[1], sys.argv[2], sys.argv[3]
R = 500
SEM5 = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o']
Z = np.load(npz); r = json.load(open(pipe_json))
names = r['layers']
sel = min(names[:-1], key=lambda l: r['pairs'][l]['F']['id']['sdlog'])
li, l4 = names.index(sel), names.index('block_04')
methods = {'Maha++': ('anchor|val', 'anchor|{d}'),
           f'LSF-B ({sel})': (f'BD|{li}|val|S', f'BD|{li}|{{d}}|S'), f'LSF-C ({sel})': (f'F|{li}|val|S', f'F|{li}|{{d}}|S'),
           'LSF-B (B4)': (f'BD|{l4}|val|S', f'BD|{l4}|{{d}}|S')}
sc = {m: (Z[a].astype(np.float64), {d: Z[b.format(d=d)].astype(np.float64) for d in SEM5}) for m, (a, b) in methods.items()}


def metrics(si, so):
    t = np.quantile(si, 0.95)
    fpr = 100 * np.mean(so <= t)
    au = 100 * roc_auc_score(np.r_[np.ones(len(si)), np.zeros(len(so))], -np.r_[si, so])
    return au, fpr


rng = np.random.default_rng(0)
nid = len(sc['Maha++'][0]); nood = {d: len(sc['Maha++'][1][d]) for d in SEM5}
boot = {m: [] for m in methods}
for b in range(R + 1):
    ii = np.arange(nid) if b == 0 else rng.integers(0, nid, nid)
    oo = {d: (np.arange(nood[d]) if b == 0 else rng.integers(0, nood[d], nood[d])) for d in SEM5}
    for m in methods:
        si, so = sc[m]
        v = np.array([metrics(si[ii], so[d][oo[d]]) for d in SEM5]).mean(0)
        boot[m].append(v)
boot = {m: np.array(v) for m, v in boot.items()}
res = {}
for m in methods:
    if m == 'Maha++':
        continue
    for ref in ('Maha++', 'LSF-B (B4)'):
        if m == ref:
            continue
        d = boot[m] - boot[ref]
        res[f'{m} - {ref}'] = {'AUROC': [d[0, 0], *np.percentile(d[1:, 0], [2.5, 97.5])],
                               'FPR95': [d[0, 1], *np.percentile(d[1:, 1], [2.5, 97.5])]}
for k, v in res.items():
    print(f'{k:28s} dAUROC={v["AUROC"][0]:+.2f} [{v["AUROC"][1]:+.2f},{v["AUROC"][2]:+.2f}]  '
          f'dFPR95={v["FPR95"][0]:+.2f} [{v["FPR95"][1]:+.2f},{v["FPR95"][2]:+.2f}]')
json.dump(res, open(out, 'w'), indent=1, default=float)
