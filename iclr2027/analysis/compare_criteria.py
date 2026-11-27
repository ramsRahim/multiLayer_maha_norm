"""
Compare ID-only layer-selection criteria (Exp 5) against the oracle semantic-OOD
gain of each pair [l, norm] (Exp 2).

For each criterion: Spearman / Kendall rank correlation with the oracle gain over
candidate layers, the layer it selects, and the regret (oracle-best gain minus the
gain of the selected layer), in AUROC points, for the semantic average and the
near-OOD (NINCO, SSB-Hard) average.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, kendalltau

sys.path.insert(0, os.path.dirname(__file__))
from common import SEMANTIC, NEAR, SHORT

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--out', default='iclr2027/results/analysis')
a = ap.parse_args()
tag = f'{a.id_set}_{a.model}'
e2 = json.load(open(os.path.join(a.out, f'exp2_decomposition_{tag}.json')))
e5 = json.load(open(os.path.join(a.out, f'exp5_id_proxies_{tag}.json')))
names = e2['layers']; cand = names[:-1]
sem = [d for d in SEMANTIC if d in e2['datasets']]
near = [d for d in NEAR if d in e2['datasets']]


def gain(l, ds, k=0):
    return float(np.mean([e2['pairs'][l]['per_dataset'][d]['pair'][k] - e2['anchor_maha_pp'][d][k]
                          for d in ds])) * 100


oracle = {'semantic': np.array([gain(l, sem) for l in cand]),
          'near': np.array([gain(l, near) for l in cand])}
for d in sem:
    oracle[SHORT[d]] = np.array([gain(l, [d]) for l in cand])

cs = e5['class_split']
seeds = list(cs.keys())
crit = {
    'entropy_drop (paper)': np.array(e5['baselines']['entropy_drop'][:-1]),
    'LSF novelty nu': np.array(e5['baselines']['lsf_nu']),
    'class-split gain': np.array([np.mean([cs[s]['pairs'][l]['pair'][0] - cs[s]['anchor'][0]
                                           for s in seeds]) for l in cand]),
    'class-split B AUROC': np.array([np.mean([cs[s]['pairs'][l]['B'][0] for s in seeds]) for l in cand]),
    'closed-form SNR gain': np.array([e5['closed_form']['pairs'][l]['snr_gain'] for l in cand]),
    'closed-form SNR_B': np.array([e5['closed_form']['pairs'][l]['snr_B'] for l in cand]),
}
# the paper's rule cannot select block_00 (no drop defined) -> treat NaN as -inf
summary = {'oracle_gain_semantic': dict(zip(cand, oracle['semantic'].round(3).tolist())),
           'oracle_gain_near': dict(zip(cand, oracle['near'].round(3).tolist())),
           'criteria': {}}
print(f'{"layer":9s} ' + ' '.join(f'{k[:14]:>14s}' for k in ['oracle sem', 'oracle near'] + list(crit)))
for i, l in enumerate(cand):
    print(f'{l:9s} {oracle["semantic"][i]:14.2f} {oracle["near"][i]:14.2f} ' +
          ' '.join(f'{v[i]:14.4f}' for v in crit.values()))
print()
print(f'{"criterion":24s} {"rho_sem":>8s} {"tau_sem":>8s} {"rho_near":>8s} {"pick":>9s} '
      f'{"regret_sem":>10s} {"regret_near":>11s}')
for k, v in crit.items():
    ok = np.isfinite(v)
    vv = np.where(ok, v, -np.inf)
    pick = int(np.argmax(vv))
    r_s = spearmanr(v[ok], oracle['semantic'][ok]).correlation
    t_s = kendalltau(v[ok], oracle['semantic'][ok]).correlation
    r_n = spearmanr(v[ok], oracle['near'][ok]).correlation
    reg_s = oracle['semantic'].max() - oracle['semantic'][pick]
    reg_n = oracle['near'].max() - oracle['near'][pick]
    summary['criteria'][k] = dict(values=v.tolist(), spearman_sem=r_s, kendall_sem=t_s,
                                  spearman_near=r_n, pick=cand[pick],
                                  regret_sem=reg_s, regret_near=reg_n)
    print(f'{k:24s} {r_s:8.3f} {t_s:8.3f} {r_n:8.3f} {cand[pick]:>9s} {reg_s:10.2f} {reg_n:11.2f}')
print(f'\noracle best (semantic avg): {cand[int(np.argmax(oracle["semantic"]))]} '
      f'gain={oracle["semantic"].max():+.2f}; (near avg): {cand[int(np.argmax(oracle["near"]))]} '
      f'gain={oracle["near"].max():+.2f}')
with open(os.path.join(a.out, f'compare_criteria_{tag}.json'), 'w') as f:
    json.dump(summary, f, indent=1)
