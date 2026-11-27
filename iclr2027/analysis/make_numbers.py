"""Write numbers_icml.tex: every number quoted in the text, computed from the result files."""
import json
import os

import numpy as np

root = 'iclr2027/results/analysis'
M = 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
SEM5 = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o']
macros = {}


def mean_fpr(d):
    return np.mean([d[c] for c in SEM5])


pub = json.load(open(f'{root}/published_fpr95_vitb16.json'))
for ids, tag in (('imgnet1k', 'IN'), ('imgnetlt', 'LT')):
    fr = json.load(open(f'{root}/final_rows_{ids}_vitb16.json'))['rows']
    pipe = json.load(open(f'{root}/pipeline/{ids}_{M}_cov.json'))
    cand = pipe['layers'][:-1]
    sel = min(cand, key=lambda l: pipe['pairs'][l]['F']['id']['sdlog'])
    rec = json.load(open(f'{root}/baselines_{ids}_vitb16.json'))
    maha = mean_fpr({c: 100 * rec['Maha++'][c][1] for c in SEM5})
    xmaha = mean_fpr(pub[ids]['X-Maha'])
    b = mean_fpr({c: 100 * fr[f'BD|{sel}'][c][1] for c in SEM5})
    cc = mean_fpr({c: 100 * fr[f'F|{sel}'][c][1] for c in SEM5})
    b_old = mean_fpr({c: 100 * fr['BD|block_04'][c][1] for c in SEM5})
    macros[f'LAYER{tag}'] = 'B' + str(int(sel.split('_')[-1]))
    macros[f'SEMB{tag}'] = f'{b:.2f}'
    macros[f'SEMC{tag}'] = f'{cc:.2f}'
    macros[f'SEMMAHA{tag}'] = f'{maha:.2f}'
    macros[f'GAINB{tag}'] = f'{maha - b:.2f}'
    macros[f'GAINC{tag}'] = f'{maha - cc:.2f}'
    macros[f'GAINX{tag}'] = f'{xmaha - b:.2f}'
    macros[f'OLDNEW{tag}'] = f'{b_old - b:.2f}'

# aliases used in the text
macros.update({'LAYERINONEK': macros['LAYERIN'], 'LAYERLT': macros['LAYERLT'],
               'MAINGAINFPR': macros['GAINBIN'], 'MAINGAINFPRX': macros['GAINXIN'], 'MAINGAINFPRC': macros['GAINCIN'],
               'LTSEMB': macros['SEMBLT'], 'LTSEMMAHA': macros['SEMMAHALT'],
               'DELTAOLDNEWB': macros['OLDNEWIN'], 'DELTAOLDNEWBLT': macros['OLDNEWLT']})

# mechanism numbers (ViT-B/16, ImageNet-LT)
e2 = json.load(open(f'{root}/exp2_decomposition_imgnetlt_{M}.json'))
e3 = json.load(open(f'{root}/exp3_spectral_imgnetlt_{M}.json'))
e4 = json.load(open(f'{root}/exp4_complementarity_imgnetlt_{M}.json'))
SEM7 = ['NINCO_OOD_classes', 'ssb_hard', 'imagenet_o', 'openimages_o', 'inaturalist', 'sun', 'places365']
m6, m11, m10 = e2['pairs']['block_06']['id_moments'], e2['pairs']['block_11']['id_moments'], e2['pairs']['block_10']['id_moments']
macros['RESCUEMID'] = f'{100*np.mean([e4["pairs"]["block_06"][d]["rescued"] for d in SEM7]):.0f}\\%'
macros['VMRMID'] = f'{m6["vB"]/m6["mB"]:.0f}'
macros['VMRLATE'] = f'{m11["vB"]/m11["mB"]:,.0f}'.replace(',', '{,}')
macros['CORRLATE'] = f'{m10["cAB"]/np.sqrt(m10["vA"]*m10["vB"]):.2f}'
nin = [b['auroc'] for b in e3['anchor']['per_dataset']['NINCO_OOD_classes']]
macros['SPECLO'], macros['SPECHI'] = f'{100*min(nin):.1f}', f'{100*max(nin):.1f}'

# cross-backbone (if available)
cbp = f'{root}/cross_backbone_rules_sem5.json'
if os.path.exists(cbp):
    cb = json.load(open(cbp))
    n = cb['n_backbones']; vb = cb['variants']['BD']; vf = cb['variants']['F']
    sd, ed, orc = np.array(vb['sd']['gain']), np.array(vb['entropy']['gain']), np.array(vb['oracle']['gain'])
    rnd = np.array(vb['random']['gain'])
    macros['NBACKBONES'] = str(n)
    macros['RECOVER'] = f'{100*sd.mean()/orc.mean():.0f}\\%'
    macros['NHARMSD'] = str(int((sd < -1e-9).sum()))
    macros['NHARMED'] = str(int((ed < -1e-9).sum()))
    ked = int((ed < -1e-9).sum())
    cmp = 'worse than' if ed.mean() < rnd.mean() else ('about as good as' if ed.mean() < rnd.mean() + 0.1 else 'better than')
    macros['EDSUMMARY'] = f'gains only {ed.mean():+.2f}~pp AUROC on average and selects a harmful layer on {ked} of {n} backbones'
    macros['EDSHORT'] = f'improves on Mahalanobis++ by only {ed.mean():+.2f}~pp AUROC on average and hurts on {ked} of {n} backbones'
    macros['SDMEAN'] = f'{sd.mean():+.2f}'
    macros['ORMEAN'] = f'{orc.mean():+.2f}'
    macros['REFINESUMMARY'] = cb.get('summary_text', '')
    for var, tag in (('BD', 'B'), ('F', 'C')):
        vv = cb['variants'][var]
        for key, nm in (('sd', 'SD'), ('middle', 'MID'), ('entropy', 'ED'), ('random', 'RND'), ('oracle', 'OR'), ('corrcap_lobo', 'CC')):
            gg = np.array(vv[key]['gain']); ff = np.array(vv[key]['fpr_gain'])
            macros[f'CB{nm}{tag}'] = f'{gg.mean():+.2f}'
            macros[f'CB{nm}FPR{tag}'] = f'{-ff.mean():+.2f}'
            macros[f'CB{nm}HARM{tag}'] = str(int((gg < -1e-9).sum()))
            macros[f'CB{nm}WORST{tag}'] = f'{gg.min():+.2f}'
    macros['RECOVERC'] = f"{100*np.mean(vf['sd']['gain'])/np.mean(vf['oracle']['gain']):.0f}\\%"
    macros['RECOVERMID'] = f"{100*np.mean(vb['middle']['gain'])/np.mean(vb['oracle']['gain']):.0f}\\%"
    macros['NNOHELP'] = str(int((orc < 1e-9).sum()))
else:
    for k in ('NBACKBONES', 'RECOVER', 'NHARMSD', 'NHARMED', 'EDSUMMARY', 'EDSHORT', 'SDMEAN', 'ORMEAN'):
        macros[k] = 'XX'
    macros['REFINESUMMARY'] = ''

fcb = f'{root}/fusion_cross_backbone_sem5.json'
if os.path.exists(fcb):
    fz = json.load(open(fcb))
    for which, tag in (('sum', 'SUM'), ('fisher', 'FISHER')):
        g = np.array([e[f'BD_{which}'][0] for e in fz.values()])
        macros[f'FUS{tag}B'] = f'{g.mean():+.2f}'
        macros[f'FUS{tag}HARMB'] = str(int((g < 0).sum()))
with open('iclr2027/LSF_OOD_paper/numbers_icml.tex', 'w') as f:
    f.write('% Generated by iclr2027/analysis/make_numbers.py -- do not edit by hand.\n')
    for k, v in sorted(macros.items()):
        f.write(f'\\newcommand{{\\{k}}}{{{v}\\xspace}}\n')
for k, v in sorted(macros.items()):
    print(f'{k:16s} {v}')
