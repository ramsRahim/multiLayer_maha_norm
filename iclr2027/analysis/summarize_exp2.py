import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from common import SEMANTIC, SHORT

tag = sys.argv[1] if len(sys.argv) > 1 else 'imgnetlt_vit_base_patch16_224.augreg2_in21k_ft_in1k'
e = json.load(open(f'iclr2027/results/analysis/exp2_decomposition_{tag}.json'))
sem = [d for d in SEMANTIC if d in e['datasets']]
anc = e['anchor_maha_pp']
print('anchor Maha++  ' + ' '.join(f'{SHORT[d]}={100*anc[d][0]:.2f}' for d in e['datasets']))
print()
print('Per layer, semantic average (7 sets):')
print(f'{"layer":9s} {"gain":>6s} {"gainA":>6s} {"B_auc":>6s} {"r=dB/dA":>8s} {"thr":>5s} '
      f'{"#add":>4s} {"predG":>6s} {"bestW":>6s} {"gainW*":>6s} {"wMF":>6s} {"gainMF":>6s} | per-set pair gain')
actual, pred = [], []
for l, p in e['pairs'].items():
    pd = p['per_dataset']
    g = np.mean([pd[d]['pair'][0] - anc[d][0] for d in sem]) * 100
    gA = np.mean([pd[d]['A'][0] - anc[d][0] for d in sem]) * 100
    bauc = np.mean([pd[d]['B'][0] for d in sem]) * 100
    r = np.mean([pd[d]['ratio'] for d in sem]); thr = np.mean([pd[d]['threshold'] for d in sem])
    nadd = sum(bool(pd[d]['rule_says_add']) for d in sem)
    pg = np.mean([pd[d]['gauss_pred_pair'] - pd[d]['gauss_pred_A'] for d in sem]) * 100
    ws = {w: np.mean([pd[d]['w_sweep'][w] - anc[d][0] for d in sem]) * 100 for w in pd[sem[0]]['w_sweep']}
    bw = max(ws, key=ws.get)
    wmf = np.nanmean([pd[d]['w_matched_filter'] for d in sem])
    gmf = np.mean([(pd[d]['w_mf_auroc'] or np.nan) - anc[d][0] for d in sem]) * 100
    actual.append(g); pred.append(pg)
    print(f'{l:9s} {g:+6.2f} {gA:+6.2f} {bauc:6.2f} {r:8.3f} {thr:5.3f} {nadd:4d} {pg:+6.2f} {bw:>6s} '
          f'{ws[bw]:+6.2f} {wmf:6.3f} {gmf:+6.2f} | ' +
          ' '.join(f'{SHORT[d]}{100*(pd[d]["pair"][0]-anc[d][0]):+.2f}' for d in sem))
print(f'\nSpearman(predicted gain from Gaussian moments, actual gain) = {spearmanr(pred, actual).correlation:.3f}')
print('\nID moments of A and B (should be ~ chi2: mean D_eff, var 2 D_eff):')
for l, p in e['pairs'].items():
    m = p['id_moments']
    print(f'  {l}: mA={m["mA"]:.0f} vA={m["vA"]:.0f}  mB={m["mB"]:.0f} vB={m["vB"]:.0f}  '
          f'vB/mB={m["vB"]/m["mB"]:.2f}  corrAB={m["cAB"]/np.sqrt(m["vA"]*m["vB"]):.3f}')
