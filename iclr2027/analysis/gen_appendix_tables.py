"""Appendix tables for the mechanism (Exp 2/4) and spectral (Exp 3) analyses, ViT-B/16 ImageNet-LT."""
import json

import numpy as np

root = 'iclr2027/results/analysis'
M = 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
paper = 'iclr2027/LSF_OOD_paper/tables'
e2 = json.load(open(f'{root}/exp2_decomposition_imgnetlt_{M}.json'))
e3 = json.load(open(f'{root}/exp3_spectral_imgnetlt_{M}.json'))
e4 = json.load(open(f'{root}/exp4_complementarity_imgnetlt_{M}.json'))
SEM = ['NINCO_OOD_classes', 'ssb_hard', 'imagenet_o', 'openimages_o', 'inaturalist', 'sun', 'places365']
SHORT = {'NINCO_OOD_classes': 'NINCO', 'ssb_hard': 'SSB-H', 'imagenet_o': 'IN-O', 'openimages_o': 'OI-O',
         'inaturalist': 'iNat', 'sun': 'SUN', 'places365': 'Places', 'texture': 'Textures'}
anc = e2['anchor_maha_pp']
L = ['\\begin{table}[h]', '\\centering',
     '\\caption{Anchor--conditional decomposition per candidate layer (ViT-B/16, ImageNet-LT, \\oursc). '
     'Gain: change in mean semantic AUROC (7 sets) over Mahalanobis++. $B$ AUROC: AUROC of the conditional term alone. '
     'ID var/mean of $B$ (=2 for a $\\chi^2$ variable) and ID correlation of $A$ and $B$ are measured on ID test data; '
     '$\\delta_B/\\delta_A$: ratio of OOD mean shifts of the two terms. Rescued / broken: see Figure~\\ref{fig:mechanism}c.}',
     '\\label{tab:mechanism}', '\\small', '\\begin{tabular}{lrrrrrrr}', '\\toprule',
     'Layer & Gain & $B$ AUROC & var/mean$(B)$ & corr$(A,B)$ & $\\delta_B/\\delta_A$ & Rescued (\\%) & Broken (\\%) \\\\', '\\midrule']
for l, p in e2['pairs'].items():
    pd = p['per_dataset']; m = p['id_moments']
    g = 100 * np.mean([pd[d]['pair'][0] - anc[d][0] for d in SEM])
    bau = 100 * np.mean([pd[d]['B'][0] for d in SEM])
    r = np.mean([pd[d]['ratio'] for d in SEM])
    c = m['cAB'] / np.sqrt(m['vA'] * m['vB'])
    resc = 100 * np.mean([e4['pairs'][l][d]['rescued'] for d in SEM])
    brk = 100 * np.mean([e4['pairs'][l][d]['broken'] for d in SEM])
    L.append(f'\\texttt{{B{int(l.split("_")[-1])}}} & {g:+.2f} & {bau:.1f} & {m["vB"]/m["mB"]:.1f} & {c:.2f} & {r:.2f} & {resc:.1f} & {brk:.1f} \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{paper}/app_mechanism.tex', 'w').write('\n'.join(L))

ds = [d for d in e3['datasets'] if d in SHORT]
nb = e3['n_buckets']
L = ['\\begin{table}[h]', '\\centering',
     f'\\caption{{Spectral localization of the semantic-OOD signal in the Mahalanobis++ (anchor) score, ViT-B/16, ImageNet-LT. '
     f'The eigen-directions of the shrunk covariance are split into {nb} equal blocks (block 1: largest variance); each cell is the AUROC of the '
     f'partial distance restricted to that block. The signal is spread across the whole spectrum rather than concentrated in minor directions.}}',
     '\\label{tab:spectral}', '\\small', '\\begin{tabular}{l' + 'r' * nb + '}', '\\toprule',
     'Dataset & ' + ' & '.join(str(i + 1) for i in range(nb)) + ' \\\\', '\\midrule']
for d in ds:
    L.append(f'{SHORT[d]} & ' + ' & '.join(f'{100*b["auroc"]:.1f}' for b in e3['anchor']['per_dataset'][d]) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(f'{paper}/app_spectral.tex', 'w').write('\n'.join(L))
print('ok')
