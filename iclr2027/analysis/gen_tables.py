"""
Generate the main comparison tables (FPR95 and AUROC) for ViT-B/16.

Baseline rows: recomputed on the common feature cache when the recomputation reproduces the
published numbers on the eight non-NINCO datasets (max |diff| <= TOL); otherwise the
published numbers are used and the NINCO cell is marked with a dagger (it was produced on a
different NINCO preparation than every recomputed entry and LSF).
LSF rows: exact rows (final_rows.py) at the layer selected by the ID-only rule.
"""
import json
import re
import sys

import numpy as np

COLS = ['ssb_hard', 'NINCO_OOD_classes', 'inaturalist', 'texture_legacy5640', 'openimages_o',
        'imagenet_c', 'imagenet_r', 'imagenet_v2', 'imagenet_es']
SEM, COV = COLS[:5], COLS[5:]
TOL = 0.15
GROUPS = [('conf', ['MSP', 'Energy', 'ReAct', 'SCALE', 'AdaSCALE']),
          ('nonpar', ['KNN', 'NNGuide', 'KPCA']),
          ('par', ['Maha', 'rMaha', 'Maha++', 'rMaha++', 'RS-Maha', 'X-Maha'])]
DISPLAY = {'X-Maha': 'X-Maha w/o FT'}


def parse_published_auroc(tex, label):
    """Parse a published AUROC table (rows: name, then '& v & v ... \\\\')."""
    import re as _re
    m = [mm for mm in _re.finditer(r'^[^%\n]*\\label\{' + _re.escape(label) + r'\}', tex, flags=_re.M)]
    if not m:
        return {}
    s = tex[m[0].start():]
    s = s[:s.index('\\end{tabular}')]
    s = re.sub(r'^\s*%.*$', '', s, flags=re.M)
    out = {}
    for m in re.finditer(r'\n([^\n&\\]*?(?:\\textbf\{\\ours[bc]\})?[^\n&]*?)\n((?:\s*&[^\n]*\n?)+?)\s*\\\\', s):
        name = m.group(1).strip()
        nums = re.findall(r'(\d+\.\d+)', m.group(2))
        if len(nums) == 11 and name:
            v = list(map(float, nums)); v = v[:5] + v[6:10]
            out[name] = dict(zip(COLS, v))
    return out


def load(id_set, root='iclr2027/results/analysis'):
    pub = json.load(open(f'{root}/published_fpr95_vitb16.json'))[id_set]
    rec = {}
    for f in (f'{root}/baselines_{id_set}_vitb16.json', f'{root}/baselines2_{id_set}_vitb16.json'):
        try:
            rec.update(json.load(open(f)))
        except FileNotFoundError:
            pass
    return pub, rec


def best_match(name, pub, rec):
    """Return (values_fpr, values_auroc_or_None, source) for a baseline."""
    cands = [k for k in rec if k == name or k.startswith(name + '_')]
    best, bestd = None, 1e9
    for k in cands:
        d = max(abs(100 * rec[k][c][1] - pub[name][c]) for c in COLS if c != 'NINCO_OOD_classes' and c in rec[k])
        if d < bestd:
            best, bestd = k, d
    if best is not None and bestd <= TOL and all(c in rec[best] for c in COLS):
        return ({c: 100 * rec[best][c][1] for c in COLS}, {c: 100 * rec[best][c][0] for c in COLS}, f'recomputed:{best}')
    return (dict(pub[name]), None, f'published (best recompute diff={bestd:.2f})')


def rows_for(id_set, final, layer, pub_auroc):
    pub, rec = load(id_set)
    rows, src = [], {}
    for g, names in GROUPS:
        for n in names:
            key = 'Maha++' if n == 'RS-Maha' else n
            fpr, au, s = best_match(key, pub, rec)
            if n == 'RS-Maha':
                s = s + ' (beta=1: identical to Maha++)'
            dag = s.startswith('published')
            if au is None:
                pa = pub_auroc.get(DISPLAY.get(n, n)) or pub_auroc.get(n)
                au = dict(pa) if pa else {c: np.nan for c in COLS}
            rows.append(dict(name=DISPLAY.get(n, n), group=g, fpr=fpr, auroc=au, dagger=dag))
            src[n] = s
    for v, nm in (('F', '\\oursc'), ('BD', '\\oursb')):
        r = final['rows'][f'{v}|{layer}']
        rows.append(dict(name=f'\\textbf{{{nm}}} (ours)', group='ours',
                         fpr={c: 100 * r[c][1] for c in COLS}, auroc={c: 100 * r[c][0] for c in COLS}, dagger=False))
    return rows, src


def fmt_table(rows, metric, caption, label):
    lower = metric == 'fpr'
    vals = {c: [r[metric][c] for r in rows] for c in COLS}
    for r in rows:
        r[f'{metric}_sem'] = np.mean([r[metric][c] for c in SEM])
        r[f'{metric}_cov'] = np.mean([r[metric][c] for c in COV])
    allc = COLS[:5] + ['sem'] + COLS[5:] + ['cov']

    def colvals(c):
        return [r[f'{metric}_{c}'] if c in ('sem', 'cov') else r[metric][c] for r in rows]

    rank = {}
    for c in allc:
        v = np.array(colvals(c), dtype=float)
        order = [i for i in np.argsort(v if lower else -v) if np.isfinite(v[i])]
        rank[c] = {order[0]: 'b', order[1]: 'u'} if len(order) > 1 else {}
    out = ['\\begin{table*}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
           '\\footnotesize', '\\setlength{\\tabcolsep}{3.2pt}', '\\renewcommand{\\arraystretch}{1.05}',
           '\\begin{tabular}{l cc ccc c cccc c}', '\\toprule',
           '\\multirow{2}{*}{Method} & \\multicolumn{2}{c}{Near OOD} & \\multicolumn{3}{c}{Far OOD} & '
           '\\multirow{2}{*}{\\shortstack{Near+Far\\\\Avg.}} & \\multicolumn{4}{c}{Covariate-shifted ID} & '
           '\\multirow{2}{*}{\\shortstack{Cov.\\\\Avg.}} \\\\',
           '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){8-11}',
           '& SSB & NIN & iNat & TxT & OpO & & Im-C & Im-R & Im-V2 & Im-ES & \\\\']
    prev = None
    for i, r in enumerate(rows):
        if r['group'] != prev:
            out.append('\\midrule'); prev = r['group']
        cells = []
        for c in allc:
            x = r[f'{metric}_{c}'] if c in ('sem', 'cov') else r[metric][c]
            s = '--' if not np.isfinite(x) else f'{x:.2f}'
            if c == 'NINCO_OOD_classes' and r['dagger'] and np.isfinite(x):
                s += '$^\\dagger$'
            tag = rank[c].get(i)
            if tag == 'b':
                s = f'\\textbf{{{s}}}'
            elif tag == 'u':
                s = f'\\underline{{{s}}}'
            cells.append(s)
        out.append(f'{r["name"]} & ' + ' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    return '\n'.join(out)


if __name__ == '__main__':
    id_set, final_path, layer, appendix_tex, auroc_label, out_prefix, tag = sys.argv[1:8]
    final = json.load(open(final_path))
    pub_auroc = parse_published_auroc(open(appendix_tex).read(), auroc_label)
    rows, src = rows_for(id_set, final, layer, pub_auroc)
    calib = 'ImageNet-1K' if id_set == 'imgnet1k' else 'ImageNet-LT'
    lname = 'B' + str(int(layer.split('_')[-1]))
    note = (f' \\ours uses the layer selected by the ID-only dispersion rule (\\texttt{{{lname}}}). '
            '$^\\dagger$NINCO value from an earlier run on a different NINCO preparation (0.3--1.6~pp harder for reproduced baselines) '
            '(see Appendix~\\ref{app:baselines}).')
    cap_f = f'FPR95 ($\\downarrow$, \\%) with ViT-B/16 under {calib} ID calibration. \\textbf{{Bold}}: best; \\underline{{underline}}: second best.' + note
    cap_a = f'AUROC ($\\uparrow$, \\%) with ViT-B/16 under {calib} ID calibration. \\textbf{{Bold}}: best; \\underline{{underline}}: second best.' + note
    open(f'{out_prefix}_fpr.tex', 'w').write(fmt_table([dict(r) for r in rows], 'fpr', cap_f, f'tab:main_fpr_{tag}'))
    open(f'{out_prefix}_auroc.tex', 'w').write(fmt_table([dict(r) for r in rows], 'auroc', cap_a, f'tab:main_auroc_{tag}'))
    json.dump({'sources': src, 'layer': layer}, open(f'{out_prefix}_sources.json', 'w'), indent=1)
    for k, v in src.items():
        print(f'{k:10s} {v}')
    for r in rows:
        print(f'{r["name"][:24]:24s} FPR sem={np.mean([r["fpr"][c] for c in SEM]):6.2f} cov={np.mean([r["fpr"][c] for c in COV]):6.2f}')
