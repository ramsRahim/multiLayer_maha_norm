"""
Aggregate exp9_pipeline.py outputs: apply each layer-selection rule and report group
means (AUROC, FPR95) for each fusion variant.

Selection rules (all ID-only except 'oracle'):
  penultimate : no fusion (anchor Maha++, Ledoit-Wolf)
  sdlog       : argmin_l sd(log S^F_l) on held-out ID training data   [proposed]
  entropy     : argmax_l entropy-density drop rho_{l-1} - rho_l       [previous LSF]
  middle      : candidate at index floor(L/2) - 1 (fixed heuristic)
  random      : expectation over a uniformly random candidate layer
  oracle      : best candidate by mean semantic AUROC (uses OOD labels; reference only)
"""
import glob
import json
import os
import sys

import numpy as np

NEAR = ['ssb_hard', 'NINCO_OOD_classes']
FAR = ['inaturalist', 'texture_legacy5640', 'openimages_o']
EXTRA = ['imagenet_o', 'sun', 'places365']
COV = ['imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
GROUPS = {'near': NEAR, 'far': FAR, 'sem5': NEAR + FAR, 'sem8': NEAR + FAR + EXTRA, 'cov': COV}


def load(path):
    return json.load(open(path))


def candidates(r):
    return [n for n in r['layers'][:-1] if n in r['pairs']]


def select(r, rule, variant='F', oracle_group='sem5'):
    cand = candidates(r)
    if rule == 'sdlog':
        return min(cand, key=lambda l: r['pairs'][l]['F']['id']['sdlog'])
    if rule == 'entropy':
        rho = [r['entropy_density'][n] for n in r['layers']]
        drop = {r['layers'][i]: rho[i - 1] - rho[i] for i in range(1, len(rho))}
        return max(cand, key=lambda l: drop.get(l, -np.inf))
    if rule == 'middle':
        return cand[len(r['layers']) // 2 - 1]
    if rule == 'oracle':
        ds = [d for d in GROUPS[oracle_group] if d in r['datasets']]
        return max(cand, key=lambda l: np.mean([r['pairs'][l][variant]['ood'][d][0] for d in ds]))
    raise ValueError(rule)


def group_metric(r, layer, variant, group, k):
    """k=0 AUROC, k=1 FPR95; layer=None -> anchor; layer='random' -> mean over candidates."""
    ds = [d for d in GROUPS[group] if d in r['datasets']]
    if not ds:
        return np.nan
    if layer is None:
        return 100 * np.mean([r['anchor']['ood'][d][k] for d in ds])
    if layer == 'random':
        return 100 * np.mean([[r['pairs'][l][variant]['ood'][d][k] for d in ds] for l in candidates(r)])
    return 100 * np.mean([r['pairs'][layer][variant]['ood'][d][k] for d in ds])


RULES = ['penultimate', 'sdlog', 'entropy', 'middle', 'random', 'oracle']


def table(r, variant, groups=('near', 'far', 'sem5', 'sem8', 'cov')):
    rows = {}
    for rule in RULES:
        layer = None if rule == 'penultimate' else ('random' if rule == 'random' else select(r, rule, variant))
        rows[rule] = {'layer': layer, **{f'{g}_{m}': group_metric(r, layer, variant, g, k)
                                         for g in groups for m, k in (('auroc', 0), ('fpr', 1))}}
    return rows


if __name__ == '__main__':
    pattern = sys.argv[1] if len(sys.argv) > 1 else 'iclr2027/results/analysis/pipeline/*.json'
    for f in sorted(glob.glob(pattern)):
        r = load(f)
        print(f'\n=== {r["model"]} [{r["id_set"]}]  datasets={len(r["datasets"])}')
        for v in ('F', 'BD'):
            if v not in r['pairs'][candidates(r)[0]]:
                continue
            t = table(r, v)
            print(f'  variant {v}:  ' + '   '.join(f'{g}' for g in ('near', 'far', 'sem5', 'sem8', 'cov')))
            for rule, x in t.items():
                print(f'   {rule:12s} {str(x["layer"])[-16:]:>16s} ' + ' '.join(
                    f'{x[g+"_auroc"]:6.2f}/{x[g+"_fpr"]:5.2f}' for g in ('near', 'far', 'sem5', 'sem8', 'cov')))
