# Analysis code for the ICML revision of LSF

Everything here reads the cached per-layer features (`/mnt/20TB/mmpp_caches/cache_{imgnet1k,imgnetlt}`;
layout described in `common.py`) and writes small JSON result files to `iclr2027/results/analysis/`.
Every number in the paper is generated from those JSON files by the `gen_*` / `make_numbers.py` scripts.
Use the `myenv` conda env (numpy, scipy, sklearn, torch); figures use any env with matplotlib.
Set `MAHA_GPU=1` to score Mahalanobis distances on the GPU (float32; agrees with float64 to ~1e-7).

## Pipeline

| Step | Script | Output | Paper |
|---|---|---|---|
| Per-layer AUROC, verification of the cached MM++ fits | `exp1_layer_auroc.py` | `exp1_*.json` | — |
| Anchor/conditional decomposition per layer | `exp2_decomposition.py` | `exp2_*.json` | Tab. `app_mechanism`, Fig. `mechanism` |
| Spectral localization of the OOD signal | `exp3_spectral.py` | `exp3_*.json` | Tab. `app_spectral` |
| Failure complementarity (rescued / broken) | `exp4_complementarity.py` | `exp4_*.json` | Fig. `mechanism` (c) |
| Held-out-class proxies, closed-form margin | `exp5_id_proxies.py`, `exp5b_valsplit_proxy.py` | `exp5*_*.json` | Tab. `negative`, App. proxies |
| Dispersion criterion on held-out ID data | `exp6_dispersion.py` | `exp6_*.json` | — |
| Main pipeline: selection stats (80/20 train split) + evaluation of every pair, F/BD/CS | `exp9_pipeline.py` | `pipeline/*.json`, per-sample scores (`--score_dir`) | all selection tables |
| Exact rows for the main tables (no OOD subsampling) | `final_rows.py` | `final_rows_*.json` | Tab. `main_*` |
| Baselines recomputed on the same cache | `recompute_baselines.py`, `recompute_baselines2.py` | `baselines*_*.json` | Tab. `main_*`, `baseline_sources` |
| Fusion rules (sum / top-k / Fisher / log-sum) | `exp8_variants.py`, `exp10_fusion_rules.py`, `fusion_cross_backbone.py` | `exp8/exp10/fusion_cross_backbone*.json` | Tab. `negative`, `app_fusion` |
| Rule refinements with leave-one-backbone-out | `cross_backbone_rules.py` | `cross_backbone_rules_sem5.json` | Tab. `cross_backbone`, `app_rules` |
| Split stability, bootstrap CIs | `selection_stability.py`, `bootstrap_ci.py` | `selection_stability_*.json`, `bootstrap_*.json` | App. statistics |

## Table / figure generation

```
python iclr2027/analysis/gen_tables.py imgnet1k iclr2027/results/analysis/final_rows_imgnet1k_vitb16.json block_05 \
    iclr2027/LSF_OOD_paper/7.Appendix10.tex tab:auroc_vitb16_imgnet1k_openood iclr2027/LSF_OOD_paper/tables/main_in1k in1k
python iclr2027/analysis/gen_tables.py imgnetlt iclr2027/results/analysis/final_rows_imgnetlt_vitb16.json block_06 \
    iclr2027/LSF_OOD_paper/7.Appendix10.tex tab:auroc_vitb16_imgnetlt_openood iclr2027/LSF_OOD_paper/tables/main_lt lt
python iclr2027/analysis/gen_selection_tables.py
python iclr2027/analysis/gen_negative_table.py iclr2027/LSF_OOD_paper/tables/negative.tex
python iclr2027/analysis/gen_appendix_tables.py
python iclr2027/analysis/gen_baseline_sources.py
python iclr2027/analysis/gen_app_fusion.py
python iclr2027/analysis/fig_mechanism.py <pipeline LT json> <exp4 json> iclr2027/LSF_OOD_paper/figs/mechanism_vitb16_lt.pdf
python iclr2027/analysis/fig_cross_backbone.py iclr2027/LSF_OOD_paper/figs/cross_backbone_lt.pdf
python iclr2027/analysis/make_numbers.py          # numbers_icml.tex: every number quoted in the text
```

The paper's driver is `iclr2027/LSF_OOD_paper/0.main7_icml.tex` (ICML 2026 style as a stand-in for 2027).

## Data notes

* Textures = the 5,640-image DTD release (`texture_legacy5640`), which reproduces the previously published numbers.
* The NINCO column of the previously published baseline rows came from a different NINCO preparation; all reproduced
  baselines use recomputed values (see `baseline_sources.tex`).
* The backbone was fine-tuned on all ImageNet-1K training images, so held-out *training* classes are not novel to it
  (this is why held-out-class proxies fail; `exp5*`).
