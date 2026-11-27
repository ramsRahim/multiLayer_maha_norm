"""Negative-results / selection-proxy table for ViT-B/16 (ImageNet-LT), near+far (OpenOOD) AUROC gain."""
import json
import sys

import numpy as np

root = 'iclr2027/results/analysis'
M = 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
pipe = json.load(open(f'{root}/pipeline/imgnetlt_{M}_cov.json'))
fus = json.load(open(f'{root}/exp10_fusion_imgnetlt_augreg2.json'))
e5 = json.load(open(f'{root}/exp5_id_proxies_imgnetlt_{M}.json'))
e5b = json.load(open(f'{root}/exp5b_valsplit_imgnetlt_{M}.json'))
out_path = sys.argv[1]
SEM5 = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o']
cand = pipe['layers'][:-1]
anc = pipe['anchor']['ood']
sel = min(cand, key=lambda l: pipe['pairs'][l]['F']['id']['sdlog'])


def g_pipe(l, v):
    return 100 * np.mean([pipe['pairs'][l][v]['ood'][d][0] - anc[d][0] for d in SEM5])


def g_fus(l, v, rule):
    return 100 * np.mean([fus['pairs'][l][v][rule][d][0] - fus['anchor'][d][0] for d in SEM5])


worst = {}
rows_f = [('Mahalanobis sum (\\oursc)', lambda l: g_pipe(l, 'F')),
          ('Mahalanobis sum (\\oursb)', lambda l: g_pipe(l, 'BD')),
          ('Top-$k$ conditional, $k=\\mathrm{ER}$', lambda l: g_pipe(l, 'CS')),
          ('Fisher combination of $p$-values', lambda l: g_fus(l, 'F', 'fisher')),
          ('$\\log A+\\log B$', lambda l: g_fus(l, 'F', 'logsum'))]
short = lambda l: 'B' + str(int(l.split('_')[-1]))

# selection proxies -> the layer each would pick (None = no fusion)
cs = e5['class_split']; seeds = list(cs)
cs_gain = {l: np.mean([cs[s]['pairs'][l]['pair'][0] - cs[s]['anchor'][0] for s in seeds]) for l in cand}
cv = e5b['class_split_val']; sv = list(cv)
cv_gain = {l: np.mean([cv[s]['pairs'][l]['pair'][0] - cv[s]['anchor'][0] for s in sv]) for l in cand}
cf = e5['closed_form']['pairs']
nu = dict(zip(cand, e5['baselines']['lsf_nu']))
rho = [pipe['entropy_density'][n] for n in pipe['layers']]
drop = {pipe['layers'][i]: rho[i - 1] - rho[i] for i in range(1, len(rho))}
oracle = max(cand, key=lambda l: g_pipe(l, 'F'))
picks = [('Held-out classes, training images', None if max(cs_gain.values()) <= 0 else max(cs_gain, key=cs_gain.get)),
         ('Held-out classes, unseen ID images', None if max(cv_gain.values()) <= 0 else max(cv_gain, key=cv_gain.get)),
         ('Closed-form class-mean margin (Gaussian)', max(cand, key=lambda l: cf[l]['snr_gain'])),
         ('Conditional novelty $\\nu$ (most novel layer)', max(cand, key=lambda l: nu[l])),
         ('Entropy-density drop (MM++)', max(cand, key=lambda l: drop.get(l, -np.inf))),
         ('Score dispersion $\\operatorname{sd}(\\log S)$ (ours)', sel),
         ('Oracle (OOD labels)', oracle)]
L = []
L += ['\\begin{table}[t]', '\\centering',
      '\\caption{What does not work (ViT-B/16, ImageNet-LT). Change in mean near+far AUROC (pp) relative to Mahalanobis++. '
      '\\textbf{Top:} fusion rules for the pair, at the layer selected by our rule and at the best and worst candidate layer for that rule. '
      '\\textbf{Bottom:} ID-only selection signals, the layer each selects (``none'': no pair improves the proxy), and the resulting \\oursc gain.}',
      '\\label{tab:negative}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
      '\\resizebox{\\columnwidth}{!}{%', '\\begin{tabular}{lccc}', '\\toprule', 'Fusion rule & at \\texttt{' + short(sel) + '} & best layer & worst layer \\\\', '\\midrule']
for name, f in rows_f:
    vals = {l: f(l) for l in cand}
    b = max(vals, key=vals.get)
    w = min(vals, key=vals.get)
    L.append(f'{name} & {vals[sel]:+.2f} & {vals[b]:+.2f} (\\texttt{{{short(b)}}}) & {vals[w]:+.2f} (\\texttt{{{short(w)}}}) \\\\')
L += ['\\midrule', 'Selection signal & layer & gain & \\\\', '\\midrule']
for name, l in picks:
    L.append(f'{name} & {"none" if l is None else chr(92)+"texttt{"+short(l)+"}"} & {0.0 if l is None else g_pipe(l, "F"):+.2f} & \\\\')
L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
open(out_path, 'w').write('\n'.join(L))
print('\n'.join(L))
