"""Mechanism figure: per-layer gain, ID-only criterion, and failure complementarity (ViT-B/16)."""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

pipe, comp, out = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(pipe)); c = json.load(open(comp))
SEM = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o',
       'imagenet_o', 'sun', 'places365']
SEMC = ['NINCO_OOD_classes', 'ssb_hard', 'imagenet_o', 'openimages_o', 'inaturalist', 'sun', 'places365']
cand = r['layers'][:-1]
x = np.arange(len(cand))
lab = [str(int(l.split('_')[-1])) if l.startswith('block_') else l for l in cand]
ds = [d for d in SEM if d in r['datasets']]
gain = {v: np.array([100 * np.mean([r['pairs'][l][v]['ood'][d][0] - r['anchor']['ood'][d][0] for d in ds])
                     for l in cand]) for v in ('F', 'BD')}
sd = np.array([r['pairs'][l]['F']['id']['sdlog'] for l in cand])
rho = [r['entropy_density'][n] for n in r['layers']]
drop = np.array([rho[i - 1] - rho[i] if i > 0 else -np.inf for i in range(len(cand))])
pick_sd, pick_ed = int(np.argmin(sd)), int(np.argmax(drop))
resc = np.array([100 * np.mean([c['pairs'][l][d]['rescued'] for d in SEMC]) for l in cand])
brk = np.array([100 * np.mean([c['pairs'][l][d]['broken'] for d in SEMC]) for l in cand])

BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 7.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6,
                     'font.family': 'serif'})
fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.9), constrained_layout=True)


def style(a):
    a.grid(axis='y', color=GRID, lw=0.6); a.set_axisbelow(True)
    a.spines[['top', 'right']].set_visible(False)
    a.set_xticks(x); a.set_xticklabels(lab, fontsize=6.3)
    a.set_xlabel('candidate block $l$', fontsize=7)


a = ax[0]; style(a)
a.axhline(0, color=MUTED, lw=0.8)
a.plot(x, gain['F'], '-o', color=BLUE, lw=1.6, ms=3.5, label='LSF-C (full)')
a.plot(x, gain['BD'], '-s', color=ORANGE, lw=1.6, ms=3.5, label='LSF-B (block-diag.)')
a.annotate('ours', (pick_sd, gain['F'][pick_sd]), xytext=(pick_sd + 1.2, gain['F'][pick_sd] - 1.6),
           fontsize=6.5, color=INK, arrowprops=dict(arrowstyle='-', color=INK, lw=0.6))
a.annotate('entropy', (pick_ed, gain['F'][pick_ed]), xytext=(pick_ed - 1.5, gain['F'][pick_ed] - 2.6),
           fontsize=6.5, color=MUTED, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
a.set_ylabel('semantic AUROC gain (pp)')
a.set_title('(a) gain over penultimate-only', fontsize=7.5, loc='left')
a.legend(frameon=False, fontsize=6.3, loc='lower left')

a = ax[1]; style(a)
a.plot(x, sd, '-o', color=INK, lw=1.4, ms=3.2)
a.plot([pick_sd], [sd[pick_sd]], 'o', ms=7, mfc='none', mec=BLUE, mew=1.4)
a.axhline(r['anchor']['id']['sdlog'], color=MUTED, lw=0.8, ls='--')
a.text(0.1, r['anchor']['id']['sdlog'] + 0.008, 'penultimate only', fontsize=6.3, color=MUTED)
a.set_ylabel(r'$\mathrm{sd}(\log S_l)$ on held-out ID')
a.set_title('(b) ID-only criterion (lower is better)', fontsize=7.5, loc='left')

a = ax[2]; style(a)
a.plot(x, resc, '-o', color=BLUE, lw=1.6, ms=3.5, label='anchor misses rescued')
a.plot(x, brk, '-s', color=ORANGE, lw=1.6, ms=3.5, label='anchor catches broken')
a.set_ylabel('% of OOD inputs')
a.set_title('(c) complementarity (LSF-C)', fontsize=7.5, loc='left')
a.legend(frameon=False, fontsize=6.3, loc='upper left')
fig.savefig(out)
print('saved', out, 'pick_sd', cand[pick_sd], 'pick_ed', cand[pick_ed])
