"""Appendix table: provenance of each baseline row (recomputed vs published) and the NINCO discrepancy."""
import json

import numpy as np

root = 'iclr2027/results/analysis'
pub = json.load(open(f'{root}/published_fpr95_vitb16.json'))
COLS = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o',
        'imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
names = ['MSP', 'Energy', 'ReAct', 'SCALE', 'AdaSCALE', 'KNN', 'NNGuide', 'KPCA', 'Maha', 'rMaha', 'Maha++', 'rMaha++', 'X-Maha']
L = ['\\begin{table}[h]', '\\centering',
     '\\caption{Provenance of baseline rows (FPR95, ViT-B/16). For each baseline we recomputed on the common feature cache, '
     '``max dev.'' is the largest absolute deviation from our earlier run of the official implementation over the eight non-NINCO benchmarks; rows with '
     'max dev.\\ $\\le0.15$ use recomputed values everywhere, the others use the earlier values (NINCO marked $\\dagger$ in the tables). '
     'Recomputed NINCO is consistently lower (easier) than the earlier value.}',
     '\\label{tab:baseline_sources}', '\\small', '\\begin{tabular}{l rrr rrr}', '\\toprule',
     '& \\multicolumn{3}{c}{ImageNet-1K} & \\multicolumn{3}{c}{ImageNet-LT} \\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
     'Baseline & max dev. & NIN earlier & NIN rec. & max dev. & NIN earlier & NIN rec. \\\\', '\\midrule']
for n in names:
    cells = []
    for ids in ('imgnet1k', 'imgnetlt'):
        rec = {}
        for f in (f'{root}/baselines_{ids}_vitb16.json', f'{root}/baselines2_{ids}_vitb16.json'):
            try:
                rec.update(json.load(open(f)))
            except FileNotFoundError:
                pass
        cands = [k for k in rec if k == n or k.startswith(n + '_')]
        best, bd = None, np.inf
        for k in cands:
            if not all(c in rec[k] for c in COLS):
                continue
            d = max(abs(100 * rec[k][c][1] - pub[ids][n][c]) for c in COLS if c != 'NINCO_OOD_classes')
            if d < bd:
                best, bd = k, d
        if best is None:
            cells += ['--', f'{pub[ids][n]["NINCO_OOD_classes"]:.2f}', '--']
        else:
            cells += [f'{bd:.2f}', f'{pub[ids][n]["NINCO_OOD_classes"]:.2f}', f'{100*rec[best]["NINCO_OOD_classes"][1]:.2f}']
    L.append(f'{n.replace("X-Maha", "X-Maha w/o FT")} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open('iclr2027/LSF_OOD_paper/tables/baseline_sources.tex', 'w').write('\n'.join(L))
print('\n'.join(L[10:]))
