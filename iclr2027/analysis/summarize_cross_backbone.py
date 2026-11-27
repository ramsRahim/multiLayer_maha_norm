"""Aggregate Exp 7 (cross-backbone) results: per-model picks / regrets, and means."""
import glob
import json
import os
import sys

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else 'iclr2027/results/analysis/cross_backbone'
id_set = sys.argv[2] if len(sys.argv) > 2 else 'imgnetlt'
files = sorted(glob.glob(os.path.join(d, f'{id_set}_*.json')))
crits = ['sdlog', 'icv', 'iqrlog', 'entropy_drop']
rows = []
print(f'{"model":52s} {"L":>2s} {"oracle":>16s} ' + ' '.join(f'{c:>22s}' for c in crits) + '  fuse?')
for f in files:
    r = json.load(open(f)); e = r['eval']
    m = r['model']; L = len(r['layers'])
    s = f'{m[:52]:52s} {L:2d} {e["oracle_best"][-10:]:>10s}{e["oracle_best_gain"]:+6.2f} '
    for c in crits:
        x = e['criteria'][c]
        s += f' {x["pick"][-10:]:>10s} {x["gain"]:+5.2f} r{x["regret"]:4.2f}'
    s += f'  {"Y" if e["adaptive_fuse"] else "N"}'
    print(s)
    rows.append(e)
print(f'\nN = {len(rows)} backbones')
print(f'{"criterion":14s} {"mean gain":>9s} {"mean regret":>11s} {"median rho":>10s} {"#zero-regret":>12s} '
      f'{"#gain<0":>7s} {"mean FPR95 gain":>15s} {"mean near gain":>14s}')
og = np.mean([e['oracle_best_gain'] for e in rows])
for c in crits:
    g = np.array([e['criteria'][c]['gain'] for e in rows])
    rg = np.array([e['criteria'][c]['regret'] for e in rows])
    rho = np.array([e['criteria'][c]['spearman'] for e in rows])
    fg = np.array([e['criteria'][c]['fpr_gain'] for e in rows])
    ng = np.array([e['criteria'][c]['near_gain'] for e in rows if e['criteria'][c]['near_gain'] is not None])
    print(f'{c:14s} {g.mean():+9.2f} {rg.mean():11.2f} {np.median(rho):10.2f} {int((rg < 1e-9).sum()):12d} '
          f'{int((g < 0).sum()):7d} {fg.mean():+15.2f} {ng.mean():+14.2f}')
print(f'{"oracle":14s} {og:+9.2f}')
