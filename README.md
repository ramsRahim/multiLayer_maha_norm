# [MM++: Post-Hoc Scale-Invariant Multilayer OOD Detection via Top-K Gated Feature Fusion](https://arxiv.org/abs/2606.17352)

Rahim Hossain, Md Tawheedul Islam Bhuian, Md Farhan Shadiq, Kyoung-Don Kang
**State University of New York at Binghamton**  

**Abstract.** 

We introduce MM++ (Multilayer Mahalanobis++), a strictly post-hoc, and scale-invariant framework for Out-of-Distribution (OOD) detection. To address the trade-off between scale invariance and hierarchical expressivity, MM++ constructs a principled joint feature space. It first identifies discriminative intermediate layers by measuring entropy density drops, which mark the boundaries of sharp semantic compression. By fusing these selected layers with the terminal representation, the framework captures latent cross-layer correlations while mitigating early-layer noise. Crucially, a Ledoit-Wolf regularized tied covariance matrix stabilizes this unified space, enabling reliable distance estimation. Requiring no auxiliary OOD data, classifier fine-tuning, or architectural modifications, MM++ delivers robust performance across distinct architectures for both near- and far-OOD detection.

## **Using this repository**:
````
# install packages
conda env create -f environment.yml
conda activate NINCO_maha
pip install libmr==0.1.9

# download NINCO data
cd NINCO
wget https://zenodo.org/record/8013288/files/NINCO_all.tar.gz?download=1 -O NINCO_all.tar.gz
tar -xvzf NINCO_all.tar.gz

# download the OpenOOD v1.5 data
cd ../OpenOOD
python ./scripts/download/download.py --contents 'datasets' 'checkpoints' --datasets 'ood_v1.5' --checkpoints 'ood_v1.5' --save_dir './data' './results' --dataset_mode 'benchmark'
````

Then edit `data/paths_config.py`: set `ninco_folder` to the extracted NINCO folder (containing `NINCO_OOD_classes`, `NINCO_OOD_unit_tests` and `NINCO_popular_datasets_subsamples`), `repo_path` to this repository, and the `ImageNet1K` / `ImageNet-LT` roots in `dset_location_dict`.

## Repository layout

| Path | What it is |
|---|---|
| `evaluate.py` | The single evaluation driver (ID = ImageNet-1K or ImageNet-LT via `--id`). Per-ID settings live in `ID_CONFIGS`. |
| `detection_methods.py` | All OOD scores (MSP, Energy, ViM, KNN, NNGuide, Mahalanobis / Mahalanobis++, PatchMaha, MM++, X-Maha, ...). |
| `utils.py` | Model registry (`timm_models`), feature extraction, metrics, classifier-head helpers. |
| `datasets.py`, `data/` | Dataset readers; `data/*.csv` are the OOD image lists (Texture = OpenOOD v1.5 list, 5,160 images; `texture_legacy5640.csv` is the older 5,640-image list). |
| `run_eval.sh` | Benchmark runner (local or `sbatch`) around `evaluate.py`. |
| `cache_imgnet1k/`, `cache_imgnetlt/` | Feature / fit / score caches (git-ignored, see below). |

## Run evaluation

`run_eval.sh` runs one `evaluate.py` process per (model, OOD dataset), skips (model, dataset, method) triples that are already complete in `metrics.json`, and can be submitted as a SLURM array (one task per model):
````bash
./run_eval.sh --id imagenet1k --models vit_base_patch16_224.augreg_in21k_ft_in1k \
              --datasets openood9 --methods "MSP,Mahalanobis,Mahalanobis_norm,PatchMaha"

mkdir -p logs && sbatch --array=0-1 run_eval.sh --id imagenet_lt \
              --models "vit_base_patch16_224.augreg2_in21k_ft_in1k convnext_tiny.fb_in1k" --datasets openood9
````
Dataset groups: `near` (ssb_hard, NINCO), `far` (inaturalist, texture, openimages_o), `covariate` (imagenet_c/r/v2/es), `openood9` (all of the above), `extra` (places, imagenet_o, sun), `all` (12 sets). `--methods all` uses the ID set's method list. `--models` takes explicit `utils.timm_models` keys or a list file defining a bash `MODELS` array.

`evaluate.py` can also be called directly, e.g.
````bash
python evaluate.py --id imagenet1k --model_name swinv2_base_window12to24_192to384.ms_in22k_ft_in1k \
                   --dataset NINCO --method Mahalanobis_norm,PatchMaha --batch_size 128
python evaluate.py --id imagenet1k --model_name <model> --dataset ./data/texture.csv \
                   --dataset_paths_prefix ./OpenOOD/data/ --method all
````
A model's first run needs a forward pass over the whole ImageNet-1K train set to extract its train features. Results are merged into `<cache>/scores/metrics.json` as `metrics[id_set][ood_dataset][model][method]` (class-mean AUROC / FPR@95, bootstrap CIs); per-run score arrays go to `<cache>/scores/<model>/<dataset>/E<timestamp>.npz`.

AdaSCALE-A (`--method AdaSCALE`) and ODIN use gradient-enabled image passes rather than cached features; their calibration and scores are cached under `cache_methods`.

The CIFAR models (currently only the ResNet models) can be evaluated directly via the OpenOOD benchmark (run from `OpenOOD` folder):
````
python eval_cifar.py
````

## Caches

`--path_to_cache` defaults to `./cache_imgnet1k` (ImageNet-1K ID) or `./cache_imgnetlt` (ImageNet-LT ID). Only what needs a GPU pass or a heavy fit is stored, plus the scores:

| Directory | Contents |
|---|---|
| `cache_train/<model>/` | `features_<i>.npy` (pre-logit feature), `patchmax_<i>.npy` (PatchMaha patch-max feature), `labels_true_<i>.npy`, 50k-image shards. **Train logits are not cached** for linear-head models: they are rebuilt as `features @ W.T + b` only when a fit needs them (KL-Matching reference, NNGuide bank); the head is first checked against the cached val logits, and models whose logits are not one linear map of the feature (e.g. distilled DeiT) keep `logits_<i>.npy`. |
| `cache_val/<model>/`, `cache_ood/<model>/<dataset>/` | features, patch-max, logits, labels for the ID test set and each OOD set. |
| `cache_{train,val,ood}_inter/<model>/` | Per-layer features for MM++ / X-Maha (`layer_<name>_features_<i>.npy`). |
| `cache_methods/<model>/` | Fitted statistics (class means, precisions, KPCA bases, ViM/NECO fits, ...) and cached ID-test scores. The KNN index is **not** cached: `evaluate_KNN` rebuilds the flat index from the train features in memory (seconds). |
| `scores/` | `metrics.json` and the per-run score arrays. |

## Method
The usual Mahalanobis distance for OOD detection, but with normalized features:
```python
import numpy as np
from sklearn.covariance import EmpiricalCovariance

def evaluate_Mahalanobis_norm(feature_id_train, feature_id_val, feature_ood, train_labels):
    """
    feature_id_train (numpy array): ID train samples, (n_train x d).
    feature_id_val (numpy array): ID val samples, (n_val x d).
    feature_ood (numpy array): OOD samples (n_ood x d)
    train_labels (numpy array): The labels of the in-distribution training samples.
    Returns:
    tuple: The Mahalanobis scores for in-distribution validation and out-of-distribution samples.
    """
    # normalize features
    feature_id_val = feature_id_val/np.linalg.norm(feature_id_val,axis=-1,keepdims=True)
    feature_ood = feature_ood/np.linalg.norm(feature_ood,axis=-1,keepdims=True)
    feature_id_train = feature_id_train/np.linalg.norm(feature_id_train,axis=-1,keepdims=True)

    # estimate mean and covariance 
    train_means = []
    train_feat_centered = []
    for i in tqdm(range(1000)):
        fs = feature_id_train[train_labels == i]
        _m = fs.mean(axis=0)
        train_means.append(_m)
        train_feat_centered.extend(fs - _m)
    ec = EmpiricalCovariance(assume_centered=True)
    ec.fit(np.array(train_feat_centered).astype(np.float64))
    mean = np.array(train_means)
    prec = (ec.precision_)
    mean = torch.from_numpy(mean).cuda().double()
    prec = torch.from_numpy(prec).cuda().double()

    # compute Scores
    score_id = -np.array([(((f - mean) @ prec) * (f - mean)).sum(axis=-1).min().cpu().item() for f in
                              tqdm(torch.from_numpy(feature_id_val).cuda().double())])
    score_ood = -np.array([(((f - mean) @ prec) * (f - mean)).sum(axis=-1).min().cpu().item() for f in
                           tqdm(torch.from_numpy(feature_ood).cuda().double())])
    return score_id, score_ood
```

## ImageNet Results


Normalizing the features improves Mahalanobis-based OOD detection consistently, and Mahalanobis with normalized features leads to the best methods on average, and also for most models individually. Shown are FPR values on NINCO.
![NINCO-big-table.png](assets/NINCO-big-table.png)

## Citation
For citing our paper, we would appreciate using the following bibtex entry (this will be updated once the ICML 2025 proceedings are public):
```
@inproceedings{
mueller2025mahalanobispp,
title={Mahalanobis++: Improving OOD Detection via Feature Normalization},
author={Maximilian Mueller and Matthias Hein},
booktitle={ICML},
year={2025},
url={https://arxiv.org/abs/2505.18032}
}
```
Since this repo is based on the NINCO repo and the OpenOOD repo, please consider citing their work, too:

```
@inproceedings{
bitterwolf2023ninco,
title={In or Out? Fixing ImageNet Out-of-Distribution Detection Evaluation},
author={Julian Bitterwolf and Maximilian Mueller and Matthias Hein},
booktitle={ICML},
year={2023},
url={https://proceedings.mlr.press/v202/bitterwolf23a.html}
}

@article{zhang2023openood,
  title={OpenOOD v1.5: Enhanced Benchmark for Out-of-Distribution Detection},
  author={Zhang, Jingyang and Yang, Jingkang and Wang, Pengyun and Wang, Haoqi and Lin, Yueqian and Zhang, Haoran and Sun, Yiyou and Du, Xuefeng and Li, Yixuan and Liu, Ziwei and Chen, Yiran and Li, Hai},
  journal={arXiv preprint arXiv:2306.09301},
  year={2023}
}
```
