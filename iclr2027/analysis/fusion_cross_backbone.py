"""
Option 3 at scale: compare fusion rules (Mahalanobis sum vs calibrated Fisher combination vs
log-sum) at the layer chosen by the dispersion rule, across all backbones with saved scores.
Also writes the per-layer fusion table for ViT-B/16 (appendix).
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import auroc_d2, fpr95_d2

root = 'iclr2027/results/analysis'
score_dir = sys.argv[1]
SEM5 = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o']


def pval(ref, x):
    ref = np.sort(ref)
    return (len(ref) - np.searchsorted(ref, x, side='left') + 1.0) / (len(ref) + 1.0)


def rule_scores(Z, k, which):
    Sh, Ah = Z[f'{k}|ho|S'].astype(np.float64), Z[f'{k}|ho|A'].astype(np.float64)
    Bh = (Sh - Ah).clip(min=1e-9); Ah = Ah.clip(min=1e-9)

    def f(S, A):
        S = S.astype(np.float64); A = A.astype(np.float64)
        B = (S - A).clip(min=1e-9); A = A.clip(min=1e-9)
        if which == 'sum':
            return S
        if which == 'fisher':
            return -np.log(pval(Ah, A)) - np.log(pval(Bh, B))
        if which == 'logsum':
            return np.log(A) + np.log(B)
    return f


res = {}
for jf in sorted(glob.glob(f'{root}/pipeline/imgnetlt_*_cov.json')):
    r = json.load(open(jf))
    npz = os.path.join(score_dir, os.path.basename(jf).replace('.json', '.npz'))
    if not os.path.exists(npz):
        continue
    Z = np.load(npz)
    names = r['layers']; cand = names[:-1]
    ds = [d for d in SEM5 if d in r['datasets']]
    sel = min(cand, key=lambda l: r['pairs'][l]['F']['id']['sdlog'])
    li = names.index(sel)
    a_id = Z['anchor|val']
    base = {d: auroc_d2(a_id, Z[f'anchor|{d}']) for d in ds}
    base_f = {d: fpr95_d2(a_id, Z[f'anchor|{d}']) for d in ds}
    ent = {'layer': sel}
    for v in ('F', 'BD'):
        k = f'{v}|{li}'
        for which in ('sum', 'fisher', 'logsum'):
            f = rule_scores(Z, k, which)
            si = f(Z[f'{k}|val|S'], Z[f'{k}|val|A'])
            g = np.mean([100 * (auroc_d2(si, f(Z[f'{k}|{d}|S'], Z[f'{k}|{d}|A'])) - base[d]) for d in ds])
            gf = np.mean([100 * (base_f[d] - fpr95_d2(si, f(Z[f'{k}|{d}|S'], Z[f'{k}|{d}|A']))) for d in ds])
            ent[f'{v}_{which}'] = [g, gf]
    res[r['model']] = ent
    print(f'{r["model"][:44]:44s} {sel:18s} ' + ' '.join(f'{k}={v[0]:+.2f}' for k, v in ent.items() if k != 'layer'))
json.dump(res, open(f'{root}/fusion_cross_backbone_sem5.json', 'w'), indent=1)
for v in ('F', 'BD'):
    for which in ('sum', 'fisher', 'logsum'):
        g = np.array([e[f'{v}_{which}'][0] for e in res.values()])
        gf = np.array([e[f'{v}_{which}'][1] for e in res.values()])
        print(f'{v:2s} {which:7s} N={len(g)} mean dAUROC={g.mean():+.2f} mean dFPR={-gf.mean():+.2f} #harm={int((g < 0).sum())}')
