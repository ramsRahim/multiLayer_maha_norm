"""Selection tables: (1) ViT-B/16 rules x calibrations; (2) cross-backbone summary from cross_backbone_rules.py."""
import json
import sys

import numpy as np

sys.path.insert(0, 'iclr2027/analysis')
from summarize_pipeline import table

root = 'iclr2027/results/analysis'
M = 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
paper = 'iclr2027/LSF_OOD_paper/tables'
lab = {'penultimate': 'Penultimate only (Maha++)', 'random': 'Random layer (expected)', 'middle': 'Fixed middle layer',
       'entropy': 'Entropy-density drop (MM++)', 'sdlog': '\\textbf{Score dispersion (ours)}', 'oracle': 'Oracle (OOD labels)'}
order = ['penultimate', 'random', 'middle', 'entropy', 'sdlog', 'oracle']
short = lambda l: '--' if l is None else ('all' if l == 'random' else 'B' + str(int(l.split('_')[-1])))

# ── (1) ViT-B/16 ───────────────────────────────────────────────────────────────
L = ['\\begin{table}[t]', '\\centering',
     '\\caption{Layer-selection rules on ViT-B/16 (\\oursb; mean FPR95, \\%, $\\downarrow$). Near: SSB-Hard, NINCO; Far: iNaturalist, Textures, OpenImage-O; Cov.: ImageNet-C/R/V2/ES. All rules except the oracle use ID data only.}',
     '\\label{tab:selection_main}', '\\footnotesize', '\\setlength{\\tabcolsep}{2.2pt}',
     '\\resizebox{\\columnwidth}{!}{%', '\\begin{tabular}{l cccc cccc}', '\\toprule',
     '& \\multicolumn{4}{c}{ImageNet-1K} & \\multicolumn{4}{c}{ImageNet-LT} \\\\',
     '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
     'Rule & Layer & Near & Far & Cov. & Layer & Near & Far & Cov. \\\\', '\\midrule']
T = {}
for ids in ('imgnet1k', 'imgnetlt'):
    r = json.load(open(f'{root}/pipeline/{ids}_{M}_cov.json'))
    T[ids] = table(r, 'BD')
for rule in order:
    cells = []
    for ids in ('imgnet1k', 'imgnetlt'):
        x = T[ids][rule]
        cells += [short(x['layer']), f'{x["near_fpr"]:.2f}', f'{x["far_fpr"]:.2f}', f'{x["cov_fpr"]:.2f}']
    L.append(f'{lab[rule]} & ' + ' & '.join(cells) + ' \\\\')
    if rule == 'random':
        L.append('\\midrule')
    if rule == 'sdlog':
        L.append('\\midrule')
L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
open(f'{paper}/selection_main.tex', 'w').write('\n'.join(L))
print('\n'.join(L[-12:]))

# ── (2) cross-backbone ─────────────────────────────────────────────────────────
import os
if not os.path.exists(f"{root}/cross_backbone_rules_sem5.json"):
    sys.exit(0)
cb = json.load(open(f"{root}/cross_backbone_rules_sem5.json"))
n = cb['n_backbones']
rules = [('random', 'Random layer (expected)'), ('middle', 'Fixed middle layer'), ('entropy', 'Entropy-density drop'),
         ('sd', '\\textbf{Score dispersion (ours)}'), ('corrcap_lobo', '\\quad + independence check (LOBO)'),
         ('oracle', 'Oracle (OOD labels)')]
L = ['\\begin{table}[t]', '\\centering',
     f'\\caption{{Layer selection across {n} ImageNet-LT backbones. Change in mean near+far AUROC ($\\Delta$AUC, pp, $\\uparrow$) and FPR95 ($\\Delta$FPR, pp, $\\downarrow$) relative to Mahalanobis++, averaged over backbones; \\#$<0$: backbones on which the selected pair is worse than Mahalanobis++ in AUROC. LOBO: parameter chosen by leave-one-backbone-out.}}',
     '\\label{tab:cross_backbone}', '\\footnotesize', '\\setlength{\\tabcolsep}{2.4pt}',
     '\\resizebox{\\columnwidth}{!}{%', '\\begin{tabular}{l ccc ccc}', '\\toprule',
     '& \\multicolumn{3}{c}{\\oursc} & \\multicolumn{3}{c}{\\oursb} \\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
     'Rule & $\\Delta$AUC & $\\Delta$FPR & \\#$<0$ & $\\Delta$AUC & $\\Delta$FPR & \\#$<0$ \\\\', '\\midrule']
for key, name in rules:
    cells = []
    for v in ('F', 'BD'):
        x = cb['variants'][v][key]
        g = np.array(x['gain']); f = np.array(x['fpr_gain'])
        cells += [f'{g.mean():+.2f}', f'{-f.mean():+.2f}', f'{int((g < -1e-9).sum())}']
    L.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    if key in ('entropy', 'corrcap_lobo'):
        L.append('\\midrule')
L += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
open(f'{paper}/cross_backbone.tex', 'w').write('\n'.join(L))
print('\n'.join(L[-14:]))
