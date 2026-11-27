"""Appendix: fusion rules per layer (ViT-B/16, ImageNet-LT) and at the selected layer across backbones."""
import json

import numpy as np

root = 'iclr2027/results/analysis'
M = 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
SEM5 = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o']
pipe = json.load(open(f'{root}/pipeline/imgnetlt_{M}_cov.json'))
fus = json.load(open(f'{root}/exp10_fusion_imgnetlt_augreg2.json'))
cb = json.load(open(f'{root}/fusion_cross_backbone_sem5.json'))
anc = pipe['anchor']['ood']; cand = pipe['layers'][:-1]
g = lambda vals, a: 100 * np.mean([vals[d][0] - a[d][0] for d in SEM5])
L = ['\\section{Fusion rules}', '\\label{app:fusion}',
     'Table~\\ref{tab:app_fusion_layers} compares fusion rules for every candidate layer of ViT-B/16 (ImageNet-LT); '
     'Table~\\ref{tab:app_fusion_cb} compares them at the layer selected by the dispersion rule across '
     f'{len(cb)} backbones. Calibrated rules compute right-tail $p$-values of $A$ and $B$ against held-out ID training scores.',
     '\\begin{table}[h]', '\\centering',
     '\\caption{Change in mean near+far AUROC (pp) over Mahalanobis++ for each fusion rule and candidate layer (ViT-B/16, ImageNet-LT).}',
     '\\label{tab:app_fusion_layers}', '\\small', '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{l' + 'r' * len(cand) + '}', '\\toprule',
     'Rule & ' + ' & '.join('B' + str(int(l.split('_')[-1])) for l in cand) + ' \\\\', '\\midrule']
rows = [('Sum, full (\\oursc)', [g(pipe['pairs'][l]['F']['ood'], anc) for l in cand]),
        ('Sum, block-diag.\\ (\\oursb)', [g(pipe['pairs'][l]['BD']['ood'], anc) for l in cand]),
        ('Top-$k$ conditional', [g(pipe['pairs'][l]['CS']['ood'], anc) for l in cand]),
        ('Fisher ($p$-values)', [g(fus['pairs'][l]['F']['fisher'], fus['anchor']) for l in cand]),
        ('$\\log A+\\log B$', [g(fus['pairs'][l]['F']['logsum'], fus['anchor']) for l in cand]),
        ('Standardized logs', [g(fus['pairs'][l]['F']['zlog'], fus['anchor']) for l in cand])]
for name, v in rows:
    L.append(f'{name} & ' + ' & '.join(f'{x:+.2f}' for x in v) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}', '',
      '\\begin{table}[h]', '\\centering',
      f'\\caption{{Fusion rules at the dispersion-selected layer across {len(cb)} ImageNet-LT backbones: mean change in near+far AUROC and FPR95 (pp) over Mahalanobis++, and number of backbones with an AUROC loss.}}',
      '\\label{tab:app_fusion_cb}', '\\small', '\\begin{tabular}{l rrr rrr}', '\\toprule',
      '& \\multicolumn{3}{c}{Full covariance} & \\multicolumn{3}{c}{Block-diagonal} \\\\',
      '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
      'Rule & $\\Delta$AUC & $\\Delta$FPR & \\#$<0$ & $\\Delta$AUC & $\\Delta$FPR & \\#$<0$ \\\\', '\\midrule']
for which, name in (('sum', 'Mahalanobis sum'), ('fisher', 'Fisher ($p$-values)'), ('logsum', '$\\log A+\\log B$')):
    cells = []
    for v in ('F', 'BD'):
        a = np.array([e[f'{v}_{which}'][0] for e in cb.values()]); f = np.array([e[f'{v}_{which}'][1] for e in cb.values()])
        cells += [f'{a.mean():+.2f}', f'{-f.mean():+.2f}', str(int((a < 0).sum()))]
    L.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open('iclr2027/LSF_OOD_paper/tables/app_fusion.tex', 'w').write('\n'.join(L))
print('ok', len(cb))
