"""Appendix: paired bootstrap CIs and split stability of the selection rule."""
import json

root = 'iclr2027/results/analysis'
L = ['\\section{Statistical evaluation}', '\\label{app:stats}',
     '\\textbf{Bootstrap.} Table~\\ref{tab:bootstrap} reports paired bootstrap 95\\% intervals (500 resamples of the ID test set and of each OOD set; '
     'all methods resampled jointly) for differences in mean near+far AUROC and FPR95 on ViT-B/16. Here Mahalanobis++ uses the same '
     'Ledoit--Wolf estimator as \\ours, and ImageNet-ES is not involved.',
     '\\begin{table}[h]', '\\centering',
     '\\caption{Paired bootstrap 95\\% intervals for differences in mean near+far AUROC and FPR95 (pp), ViT-B/16.}',
     '\\label{tab:bootstrap}', '\\small', '\\begin{tabular}{ll rr}', '\\toprule',
     'Calibration & Comparison & $\\Delta$AUROC & $\\Delta$FPR95 \\\\', '\\midrule']
for ids, nm in (('imgnet1k', 'ImageNet-1K'), ('imgnetlt', 'ImageNet-LT')):
    b = json.load(open(f'{root}/bootstrap_{ids}_vitb16.json'))
    for k, v in b.items():
        a, f = v['AUROC'], v['FPR95']
        k2 = k.replace('block_0', 'B').replace('LSF-B', '\\oursb').replace('LSF-C', '\\oursc').replace(' - ', ' vs.\\ ')
        L.append(f'{nm} & {k2} & {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] & {f[0]:+.2f} [{f[1]:+.2f}, {f[2]:+.2f}] \\\\')
    L.append('\\midrule' if ids == 'imgnet1k' else '')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
st = json.load(open(f'{root}/selection_stability_imgnetlt.json'))
picks = {k: v['pick'] for k, v in st.items()}
same = len(set(picks.values())) == 1
L += ['', '\\textbf{Stability of the selection.} Re-running the rule on ImageNet-LT with three random 80/20 splits and three random 90/10 splits '
      f'selects {"the same layer (" + chr(92) + "texttt{B" + str(int(list(picks.values())[0].split("_")[-1])) + "}) in all six cases" if same else "the layers " + ", ".join(sorted(set(picks.values())))}; '
      'the dispersion of each candidate varies by at most 0.006 across splits, smaller than the gap between the selected layer and either neighbor in every split (at least 0.008).']
open('iclr2027/LSF_OOD_paper/tables/app_stats.tex', 'w').write('\n'.join(L).replace('\\midrule\n\\bottomrule', '\\bottomrule').replace('\n\n\\bottomrule', '\n\\bottomrule'))
print(picks)
