"""
Exp 5b — class-split semantic proxy on images the BACKBONE NEVER TRAINED ON.

Exp 5(a) used training images for both pseudo-ID and pseudo-OOD. The backbone was
fine-tuned on all of ImageNet-1K train, so those images (and the held-out classes)
are memorised / fully collapsed, and the proxy did not track real semantic OOD.

Here:
  * ID test set (ImageNet val, 50/class, unseen by the backbone) is split per class
    into a SELECTION half and an EVALUATION half (fixed seed).
  * For each class-split seed: statistics (means + joint LW) are fit on the TRAIN
    images of the seen classes; pseudo-ID = selection-half images of seen classes,
    pseudo-OOD = selection-half images of unseen classes.
  * The real-OOD oracle is recomputed with ID = EVALUATION half only and statistics
    from all classes, so selection and evaluation share no images.
No OOD images are used for selection.
"""
import argparse
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(__file__))
from common import (Layout, SEMANTIC, SHORT, log, load_layers, load_labels, get_joint_stats,
                    JointStats, maha_all, quad_at, concat, auroc_d2, fpr95_d2, save_json)

ap = argparse.ArgumentParser()
ap.add_argument('--id_set', default='imgnetlt')
ap.add_argument('--model', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
ap.add_argument('--work', required=True)
ap.add_argument('--out', default='iclr2027/results/analysis')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
ap.add_argument('--frac_unseen', type=float, default=0.2)
ap.add_argument('--half_seed', type=int, default=12345)
ap.add_argument('--n_classes', type=int, default=1000)
a = ap.parse_args()

lay = Layout(a.id_set, a.model)
names = lay.layer_names()
L = len(names); ANC = L - 1
js = get_joint_stats(lay, os.path.join(a.work, f'joint_{a.id_set}_{a.model}.npz'), names)

log('loading train + val features')
tr = load_layers(lay.d('cache_train_inter'), names)
ytr = load_labels(lay, 'cache_train')
va = load_layers(lay.d('cache_val_inter'), names)
yva = load_labels(lay, 'cache_val')

# fixed selection / evaluation halves of the ID test set
rng_h = np.random.default_rng(a.half_seed)
sel_mask = np.zeros(len(yva), bool)
for c in range(a.n_classes):
    idx = np.where(yva == c)[0]
    sel_mask[rng_h.choice(idx, len(idx) // 2, replace=False)] = True
eval_mask = ~sel_mask
log(f'val halves: selection={sel_mask.sum()} evaluation={eval_mask.sum()}')

res = {'model': a.model, 'id_set': a.id_set, 'layers': names, 'args': vars(a)}

# ── leakage-free oracle: real OOD vs evaluation half ─────────────────────────
datasets = [d for d in SEMANTIC if os.path.isdir(lay.ood_dir(d))]
ood = {d: load_layers(lay.ood_dir(d), names) for d in datasets}
ve = [f[eval_mask] for f in va]
cov_a, _ = js.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
ai, _ = maha_all(ve[ANC], js.means[ANC], P_a)
orc = {'anchor': {d: auroc_d2(ai, maha_all(ood[d][ANC], js.means[ANC], P_a)[0]) for d in datasets},
       'pairs': {}}
for l in range(L - 1):
    S = [l, ANC]; cov, _ = js.lw_cov(S); P = sla.pinvh(cov); m = js.fused_means(S)
    di, _ = maha_all(concat(ve, S), m, P)
    orc['pairs'][names[l]] = {d: auroc_d2(di, maha_all(concat(ood[d], S), m, P)[0]) for d in datasets}
res['oracle_eval_half'] = orc
del ood
log('oracle (eval half) semantic-avg gain: ' + ' '.join(
    f'{n[-2:]}:{100*np.mean([orc["pairs"][n][d]-orc["anchor"][d] for d in datasets]):+.2f}'
    for n in names[:-1]))

# ── class-split proxy on the selection half ───────────────────────────────────
vs = [f[sel_mask] for f in va]; ys = yva[sel_mask]
split = {}
for seed in a.seeds:
    rng = np.random.default_rng(seed)
    unseen = rng.choice(a.n_classes, int(round(a.frac_unseen * a.n_classes)), replace=False)
    seen = np.setdiff1d(np.arange(a.n_classes), unseen)
    remap = -np.ones(a.n_classes, dtype=np.int64); remap[seen] = np.arange(len(seen))
    fit = ~np.isin(ytr, unseen)
    jss = JointStats.build([f[fit] for f in tr], remap[ytr[fit]], len(seen), names)
    pid_m = np.isin(ys, seen); pod_m = ~pid_m
    pid = [f[pid_m] for f in vs]; pod = [f[pod_m] for f in vs]
    cov_a, _ = jss.lw_cov([ANC]); P_a = sla.pinvh(cov_a)
    ai, _ = maha_all(pid[ANC], jss.means[ANC], P_a)
    ao, _ = maha_all(pod[ANC], jss.means[ANC], P_a)
    out = {'anchor': [auroc_d2(ai, ao), fpr95_d2(ai, ao)], 'pairs': {}}
    for l in range(L - 1):
        S = [l, ANC]
        cov, _ = jss.lw_cov(S); P = sla.pinvh(cov); Dl = jss.dims[l]
        P_aa = sla.pinvh(cov[Dl:, Dl:]); m = jss.fused_means(S)
        di, ci = maha_all(concat(pid, S), m, P)
        do, co = maha_all(concat(pod, S), m, P)
        Bi = di - quad_at(pid[ANC], jss.means[ANC], P_aa, ci)
        Bo = do - quad_at(pod[ANC], jss.means[ANC], P_aa, co)
        out['pairs'][names[l]] = dict(pair=[auroc_d2(di, do), fpr95_d2(di, do)],
                                      B=[auroc_d2(Bi, Bo), fpr95_d2(Bi, Bo)])
    split[str(seed)] = out
    log(f'seed {seed}: pID={pid_m.sum()} pOOD={pod_m.sum()} anchor={100*out["anchor"][0]:.2f} | ' +
        ' '.join(f'{n[-2:]}:{100*(v["pair"][0]-out["anchor"][0]):+.2f}' for n, v in out['pairs'].items()))
    del jss
res['class_split_val'] = split
save_json(res, os.path.join(a.out, f'exp5b_valsplit_{a.id_set}_{a.model}.json'))
