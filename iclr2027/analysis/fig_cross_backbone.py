"""Per-backbone semantic AUROC change for each selection rule (LSF-B), sorted by oracle gain; plus appendix tables."""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = 'iclr2027/results/analysis'
cb = json.load(open(f'{root}/cross_backbone_rules_sem5.json'))
out_fig = sys.argv[1]
NICK = {
    'vit_base_patch16_224.augreg2_in21k_ft_in1k': 'ViT-B/16', 'vit_base_patch16_224.augreg_in21k_ft_in1k': 'ViT-B16-In21k',
    'vit_large_patch16_224.augreg_in21k_ft_in1k': 'ViT-L16-In21k', 'vit_tiny_patch16_224.augreg_in21k_ft_in1k': 'ViT-T16-In21k',
    'vit_small_patch16_224.augreg_in21k_ft_in1k': 'ViT-S16-In21k', 'vit_base_patch16_224.augreg_in1k': 'ViT-B16',
    'vit_small_patch16_224.augreg_in1k': 'ViT-S16', 'vit_base_patch16_224.orig_in21k_ft_in1k': 'ViT-B16-orig',
    'vit_large_patch32_384.orig_in21k_ft_in1k': 'ViT-L32-orig', 'vit_base_patch16_224_miil.in21k_ft_in1k': 'ViT-B16-MIIL',
    'vit_base_patch16_224.augreg_in21k': 'ViT-B16-In21k (no FT)', 'swin_tiny_patch4_window7_224.ms_in1k': 'Swin-T',
    'swinv2_small_window16_256.ms_in1k': 'SwinV2-S', 'swinv2_base_window16_256.ms_in1k': 'SwinV2-B',
    'swinv2_large_window12to24_192to384.ms_in22k_ft_in1k': 'SwinV2-L-In21k',
    'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k': 'SwinV2-B-In21k', 'convnext_tiny.fb_in1k': 'ConvNeXt-T',
    'convnext_base.fb_in1k': 'ConvNeXt-B', 'convnext_base.fb_in22k_ft_in1k': 'ConvNeXt-B-In21k',
    'convnextv2_base.fcmae_ft_in22k_in1k_384': 'ConvNeXtV2-B-In21k', 'convnextv2_tiny.fcmae_ft_in22k_in1k_384': 'ConvNeXtV2-T-In21k',
    'convnextv2_tiny.fcmae_ft_in1k': 'ConvNeXtV2-T', 'convnextv2_base.fcmae_ft_in1k': 'ConvNeXtV2-B',
    'vit_base_patch16_clip_224.laion2b_ft_in1k': 'CLIP-B16-L2b', 'vit_base_patch16_clip_224.laion2b_ft_in12k_in1k': 'CLIP-B16-L2b-In12k',
    'clip-ViT-B16': 'CLIP-B16-WIT', 'vit_base_patch14_dinov2.lvd142m': 'DINOv2-B14', 'deit3_base_patch16_224.fb_in1k': 'DeiT3-B',
    'deit3_base_patch16_224.fb_in22k_ft_in1k': 'DeiT3-B-In21k', 'beitv2_base_patch16_224.in1k_ft_in1k': 'BEiTv2-B',
    'beitv2_base_patch16_224.in1k_ft_in22k': 'BEiTv2-B-In22k', 'mae_finetuned_vit_base': 'MAE-B', 'eva02_base_patch14_224.mim_in22k': 'EVA02-B (MIM)'}
models = cb['models']
v = cb['variants']['BD']
orc, sd, ed, rnd = (np.array(v[k]['gain']) for k in ('oracle', 'sd', 'entropy', 'random'))
order = np.argsort(orc)
y = np.arange(len(models))
BLUE, ORANGE, INK, MUTED, GRID, AQUA = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df', '#1baf7a'
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.edgecolor': MUTED, 'axes.linewidth': 0.6,
                     'xtick.color': MUTED, 'ytick.color': INK})
fig, ax = plt.subplots(figsize=(6.9, 2.15), constrained_layout=True)
x = np.arange(len(models))
ax.axhline(0, color=MUTED, lw=0.8)
for i, j in enumerate(order):
    ax.plot([i, i], [min(sd[j], ed[j], orc[j]), max(sd[j], ed[j], orc[j])], color=GRID, lw=1.2, zorder=0)
ax.scatter(x, rnd[order], s=12, marker='_', color=MUTED, label='random (expected)', zorder=2)
ax.scatter(x, ed[order], s=14, marker='s', color=ORANGE, label='entropy drop (MM++)', zorder=3)
ax.scatter(x, sd[order], s=16, marker='o', color=BLUE, label='score dispersion (ours)', zorder=4)
ax.scatter(x, orc[order], s=24, marker='o', facecolor='none', edgecolor=INK, lw=0.8, label='oracle', zorder=5)
ax.set_xticks(x); ax.set_xticklabels([NICK.get(models[j], models[j]) for j in order], fontsize=5.4, rotation=55, ha='right')
ax.set_ylabel('AUROC change (pp)', fontsize=6.8)
lo = min(ed.min(), sd.min(), rnd.min()); ax.set_ylim(lo - 0.3, orc.max() + 0.6)
ax.set_xlim(-0.7, len(models) - 0.3)
ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=6, loc='upper left', ncol=4, handletextpad=0.3, columnspacing=1.0)
clipped = [NICK.get(models[j], models[j]) for j in range(len(models)) if min(ed[j], sd[j], rnd[j]) < lo - 0.3]
fig.savefig(out_fig)
print('saved', out_fig, 'clipped:', clipped)

# ── appendix per-backbone table ─────────────────────────────────────────────────
sh = lambda l: '--' if l is None else ('B' + str(int(l.split('_')[-1])) if l.startswith('block') else
                                      'S' + l.split('_')[1] + 'B' + str(int(l.split('_')[-1])))
vf = cb['variants']['F']
L = ['\\begin{table}[h]', '\\centering',
     f'\\caption{{Per-backbone layer selection on ImageNet-LT ({len(models)} backbones). Selected layer and change in mean near+far AUROC (pp) over Mahalanobis++ '
     'for \\oursb (\\oursc in parentheses). B$k$: block $k$; S$i$B$k$: stage $i$, block $k$.}',
     '\\label{tab:app_cross_backbone}', '\\scriptsize', '\\setlength{\\tabcolsep}{3pt}',
     '\\begin{tabular}{l ll ll ll r}', '\\toprule',
     'Backbone & \\multicolumn{2}{c}{Oracle} & \\multicolumn{2}{c}{Dispersion (ours)} & \\multicolumn{2}{c}{Entropy drop} & Random \\\\',
     '\\midrule']
for j in np.argsort(-orc):
    cells = []
    for key in ('oracle', 'sd', 'entropy'):
        cells += [sh(v[key]['picks'][j]), f'{v[key]["gain"][j]:+.2f} ({vf[key]["gain"][j]:+.2f})']
    L.append(f'{NICK.get(models[j], models[j])} & ' + ' & '.join(cells) + f' & {rnd[j]:+.2f} \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open('iclr2027/LSF_OOD_paper/tables/app_cross_backbone.tex', 'w').write('\n'.join(L))

# ── appendix refinement-rules table ─────────────────────────────────────────────
names = [('sd', 'Dispersion (no parameter)'), ('corrcap_lobo', '+ correlation cap'), ('corrpen_lobo', '+ correlation penalty'),
         ('shallow_lobo', '+ prefer shallower ($\\le(1+t)\\min$)'), ('fuse_lobo', '+ abstain if dispersion falls $<t$'),
         ('oracle', 'Oracle'), ('oracle_K1', 'Oracle with abstention')]
L = ['\\begin{table}[h]', '\\centering',
     '\\caption{One-parameter refinements of the dispersion rule, calibrated by leave-one-backbone-out (LOBO): for each backbone, '
     '$t$ is chosen to maximize the mean near+far AUROC gain on the other backbones. Mean change in AUROC / FPR95 (pp) over Mahalanobis++, '
     'number of backbones with an AUROC loss, and the median (range) of the selected $t$.}',
     '\\label{tab:app_rules}', '\\small', '\\begin{tabular}{l rrr rrr l}', '\\toprule',
     '& \\multicolumn{3}{c}{\\oursc} & \\multicolumn{3}{c}{\\oursb} & \\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
     'Rule & $\\Delta$AUC & $\\Delta$FPR & \\#$<0$ & $\\Delta$AUC & $\\Delta$FPR & \\#$<0$ & $t$ (\\oursb) \\\\', '\\midrule']
for key, name in names:
    cells = []
    for var in ('F', 'BD'):
        x = cb['variants'][var][key]; g = np.array(x['gain']); f = np.array(x['fpr_gain'])
        cells += [f'{g.mean():+.2f}', f'{-f.mean():+.2f}' if key != 'oracle_K1' else '--', str(int((g < -1e-9).sum()))]
    t = cb['variants']['BD'][key].get('t')
    cells.append(f'{np.median(t):.2f} [{min(t):.2f}, {max(t):.2f}]' if t else '')
    L.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open('iclr2027/LSF_OOD_paper/tables/app_rules.tex', 'w').write('\n'.join(L))
print('tables written')
