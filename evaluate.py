import os
import csv
import argparse
import contextlib
import itertools
import datetime
import fcntl
import json
import traceback
import timm
import torch
import torchvision.datasets as dset
from scipy.special import softmax
from torch.utils.data.dataset import Dataset
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from utils import (extract_features, extract_clip_embeddings, timm_models,
                   fpr_at_tpr, auroc_ood, set_seed,
                   extract_intermediate_features, load_intermediate_features)
import utils
import data.paths_config
from detection_methods import *
import datasets
import pandas as pd

os.umask(0)  # all created files and directories have full 777 permissions

MIN_BATCH_SIZE = 1


def is_cuda_oom(exc):
    oom_type = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    # A VRAM exhaustion can surface from a cuBLAS/cuDNN handle allocation instead
    # of torch's own allocator, and those messages never say "out of memory" --
    # e.g. "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`".
    # Treat them as OOM so the caller retries with a halved batch size.
    return ('out of memory' in msg
            or 'cublas_status_alloc_failed' in msg
            or 'cudnn_status_alloc_failed' in msg)


def halve_batch_size(model, label):
    """Drop batch_size in half on `model`. Returns True if reduced, False at floor."""
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    old_bs = getattr(model, 'batch_size', None)
    if old_bs is None or old_bs <= MIN_BATCH_SIZE:
        print(f'[OOM] {label}: batch_size already at floor ({old_bs}); cannot reduce further.')
        return False
    new_bs = max(MIN_BATCH_SIZE, old_bs // 2)
    model.batch_size = new_bs
    print(f'[OOM] {label}: reducing batch_size {old_bs} -> {new_bs} and retrying.')
    return True


# Everything that differs between in-distribution sets. Keys are the
# data.paths_config names, which are also the top-level keys of metrics.json.
# knn / NNGuide / KPCA_CoRP run through OODScore._nonparametric.
NONPARAM_BASES = ('knn', 'NNGuide', 'KPCA_CoRP')
# need the F2 patch-max features (see get_patch_features)
PATCH_METHODS = {'PatchMaha'}

IMAGENET1K_VAL = os.path.join(data.paths_config.dset_location_dict['ImageNet1K'], 'val')

# ``test_dir``: ID test images (None = <ID root>/<test_subdir>). ``id_test_cache``: cache root
# of the ID-test features (cache_val, cache_val_inter, cache_openood_val; None = own cache).
# ``id_test_tag``: suffix of the ID-test-dependent method/score dirs (cache_methods, scores),
# so they never mix with the ones of another ID test.
ID_CONFIGS = {
    'ImageNet1K': dict(
        cli='imagenet1k', cache='./cache_imgnet1k', test_subdir='val',
        test_dir=None, id_test_cache=None, id_test_tag='',
        numeric_class_folders=False,
        methods=[
            'MSP', 'MaxLogit', 'KL_Matching', 'Energy', 
            # 'ODIN', 
            'Energy+React', 'ViM', 'GEN',
            'Mahalanobis', 'Mahalanobis_norm', 'Relative_Mahalanobis', 'Relative_Mahalanobis_norm',
            # 'Maha_radial_norm',   # RS-Maha disabled: beta-selection split unclear (detection_methods.py)
            'SCALE', 'ASH-S',
            # 'AdaSCALE',
            'NECO', 'NCI', 'fDBD',
            'knn', 'KPCA_CoRP', 'NNGuide',
            # 'MM_plus_plus', 'MM_plus_plus_BD',
            # 'XMaha', 'XMaha_ln',
            'MahaVar', 'PatchMaha',
        ]),
    'ImageNet-LT': dict(
        # ImageNet-LT: fit on LT train/ (class folders named by numeric class index
        # "0".."999"); ID test = the ImageNet-1K val JPEGs (the same 50k images as LT
        # test/, which holds PNG re-saves without file ids), so both IDs share one test set
        # and OpenOOD's val_imagenet/test_imagenet split. The checkpoints are the same as
        # for ImageNet-1K, so the ID-test features are read from cache_imgnet1k; LT fits and
        # scores go to cache_methods_in1kval/ and scores_in1kval/. The old LT-test caches
        # (cache_val/, cache_methods/, scores/ here) are left untouched.
        cli='imagenet_lt', cache='./cache_imgnetlt', test_subdir='test',
        test_dir=IMAGENET1K_VAL, id_test_cache='./cache_imgnet1k', id_test_tag='in1kval',
        numeric_class_folders=True,
        methods=[
            'MSP', 'MaxLogit', 'KL_Matching', 'Energy', 'ODIN', 'Energy+React', 'ViM', 'GEN',
            'Mahalanobis', 'Mahalanobis_norm', 'Relative_Mahalanobis', 'Relative_Mahalanobis_norm',
            # 'Maha_radial_norm',   # RS-Maha disabled: beta-selection split unclear (detection_methods.py)
            'SCALE', 'ASH-S', 'AdaSCALE',
            'NECO', 'NCI', 'fDBD',
            'knn', 'KPCA_CoRP', 'NNGuide',
            'MM_plus_plus', 'MM_plus_plus_BD',
            'XMaha', 'XMaha_ln',
            'MahaVar', 'PatchMaha',
        ]),
}
ID_BY_CLI = {cfg['cli']: name for name, cfg in ID_CONFIGS.items()}

# OpenOOD v1.5 ImageNet splits for the val-tuned scenario (--val_tuned): val_imagenet.txt
# (5k) / test_imagenet.txt (45k) partition the 50k ImageNet-1K val JPEGs (the ID test of
# both ID sets); val_openimage_o.txt (1,763) is the OOD tuning set, disjoint from the OOD
# tests. Not tuned (default): fixed hyperparameters, all 50k val images as the ID test.
OPENOOD_DATA = os.path.join(data.paths_config.repo_path, 'OpenOOD', 'data')
OPENOOD_IMGLIST = os.path.join(OPENOOD_DATA, 'benchmark_imglist', 'imagenet')

# Hyperparameter grids searched with --val_tuned: the ``postprocessor_sweep`` lists of
# external/OpenOOD/configs/postprocessors/<name>.yml (APS_mode: True). The combination
# with the highest AUROC of val_imagenet vs val_openimage_o is kept (first one on ties).
TUNING_GRIDS = {
    'Energy+React': {'clip_quantile': [0.85, 0.90, 0.95, 0.99]},            # react.yml
    'SCALE':        {'percentile': [65, 70, 75, 80, 85, 90, 95]},           # scale.yml
    'ASH-S':        {'percentile': [65, 70, 75, 80, 85, 90, 95]},           # ash.yml
    'knn':          {'K': [50, 100, 200, 500, 1000]},                       # knn.yml
    'ODIN':         {'T': [1, 10, 100, 1000], 'epsilon': [0.0014, 0.0028]}, # odin.yml
    'GEN':          {'gamma': [0.01, 0.1, 0.5, 1, 2, 5, 10],
                     'M': [10, 50, 100, 200, 500, 1000]},                   # gen.yml
    'ViM':          {'dim': [256, 1000]},                                   # vim.yml (dim < D kept)
    'NCI':          {'alpha': [0.0001, 0.001, 0.01, 0.1]},                  # nci.yml
    'fDBD':         {'distance_as_normalizer': [True, False]},              # fdbd.yml
    'NNGuide':      {'k': [100], 'bank_ratio': [0.01]},                     # nnguide.yml (K, alpha)
    'AdaSCALE':     {'percentiles': [[lo, hi] for lo in (60, 65, 70, 75, 80, 85, 90, 95)
                                     for hi in (65, 70, 75, 80, 85, 90, 95, 99) if hi > lo]},
                                                                            # adascale_a.yml percentile_list
}
# Fixed hyperparameters of those methods when not tuned. 'knn' K is set per ID set
# (OODScore.fixed_hparams); ViM dim None = vim_default_dim(D). Without an OpenOOD sweep,
# and fixed in both scenarios: NECO, KPCA (no grid in their repos either), and methods
# without hyperparameters.
FIXED_HPARAMS = {
    'Energy+React': {'clip_quantile': 0.99},
    'SCALE':        {'percentile': 85},
    'ASH-S':        {'percentile': 90},
    'ODIN':         {'T': 1000, 'epsilon': 0.0014},
    'GEN':          {'gamma': 0.1, 'M': 100},
    'ViM':          {'dim': None},
    'NCI':          {'alpha': 1e-4},
    'fDBD':         {'distance_as_normalizer': True},
    'NNGuide':      {'k': 10, 'bank_ratio': 0.01},      # released nnguide defaults
    'AdaSCALE':     {'percentiles': [75, 85]},
}
# Methods that only exist in the val-tuned scenario (their hyperparameter has no fixed value).
TUNED_ONLY = {'MahaVar'}


class OODScore:
    def __init__(self, path_to_imagenet=None, path_to_cache=None, id_set=None, val_tuned=False):
        """``id_set`` is an ID_CONFIGS key ('ImageNet1K', 'ImageNet-LT') or its CLI
        name ('imagenet1k', 'imagenet_lt'). If omitted it is inferred from
        ``path_to_imagenet`` (ImageNet-1K behaviour for any other ID folder, e.g.
        CIFAR-100). Explicit paths always override the ID set's defaults.

        ``val_tuned``: hyperparameters (TUNING_GRIDS, MahaVar's alpha) are selected on
        OpenOOD val_imagenet (5k ID) vs val_openimage_o and every method is tested on the
        remaining 45k test_imagenet rows; results go to scores[_<tag>]_valtuned/. Otherwise
        fixed hyperparameters and all 50k ID val images (scores[_<tag>]/)."""
        id_set = ID_BY_CLI.get(id_set, id_set)
        inferred = (self._resolve_id_dataset_name(path_to_imagenet)
                    if path_to_imagenet is not None else None)
        if id_set is None:
            id_set = inferred if inferred in ID_CONFIGS else 'ImageNet1K'
        elif inferred in ID_CONFIGS and inferred != id_set:
            print(f'[Warning] id_set={id_set} but path_to_imagenet is the {inferred} '
                  f'root; using the {id_set} settings.')
        if id_set not in ID_CONFIGS:
            raise ValueError(f'Unknown id_set {id_set!r}; choose from {sorted(ID_CONFIGS)}.')
        cfg = ID_CONFIGS[id_set]
        self.path_to_imagenet = (path_to_imagenet if path_to_imagenet is not None
                                 else data.paths_config.dset_location_dict[id_set])
        self.path_to_cache = path_to_cache if path_to_cache is not None else cfg['cache']
        self.test_subdir = cfg['test_subdir']
        self.test_dir = cfg['test_dir'] or os.path.join(self.path_to_imagenet, self.test_subdir)
        self.id_test_cache = cfg['id_test_cache'] or self.path_to_cache
        self.id_test_tag = cfg['id_test_tag']
        self.numeric_class_folders = cfg['numeric_class_folders']
        self.id_dataset_name = self._resolve_id_dataset_name(self.path_to_imagenet)
        self.methods = list(cfg['methods'])
        self.clip_transform = None
        self.val_acc = -99
        self.train_acc = -99
        # Train logits are not cached for linear-head models: rebuilt lazily from the
        # train features (see logits_id_train), and only when a fit actually needs them.
        self._logits_id_train = None
        self._logit_head = None          # (W, b) or None (logits must come from disk)
        self.val_tuned = bool(val_tuned)
        self.tune_mask = None            # ImageNet-1K val rows in OpenOOD val_imagenet (val_tuned)
        self.tune_ood = None             # val_openimage_o outputs (val_tuned), see get_openood_tune_split
        self.tune_patch_ood = None       # val_openimage_o patch-max features (val_tuned PatchMaha)
        self.method_info = {}            # per-method extras merged into the metrics.json entry

    @property
    def logits_id_train(self):
        """Train logits, float64. Loaded from cache_train/<model>/logits_*.npy for models
        without a linear logit head (distilled DeiT, VKD); otherwise rebuilt as
        features @ W.T + b on first access (about 10 GB, so only when needed)."""
        if self._logits_id_train is None:
            if self._logit_head is None:
                raise RuntimeError('train logits are neither cached nor derivable from features')
            print('Rebuilding train logits from the train features (features @ W.T + b)...')
            self._logits_id_train = utils.logits_from_features(self.feature_id_train, *self._logit_head)
        return self._logits_id_train

    @logits_id_train.setter
    def logits_id_train(self, value):
        self._logits_id_train = value

    def _validated_logit_head(self, model, n=2000, rtol=1e-3):
        """utils.logit_head_weights(model), kept only if it reproduces the cached ID-test
        logits (cache_val/<model>/logits_0.npy, still cached); else None, so the train
        logits are read from (or re-extracted into) cache_train. E.g. I-JEPA's head does
        not match the head its cached logits came from. With no cached ID-test outputs
        to compare against, the head is trusted: one process then extracts everything."""
        head = utils.logit_head_weights(model)
        if head is None:
            return None
        val_dir = os.path.join(self.id_test_feature_dir('cache_val'), model.model_name)
        lp, fp = os.path.join(val_dir, 'logits_0.npy'), os.path.join(val_dir, 'features_0.npy')
        if not (os.path.exists(lp) and os.path.exists(fp)):
            return head
        ref = np.asarray(np.load(lp, mmap_mode='r')[:n], dtype=np.float64)
        feats = np.asarray(np.load(fp, mmap_mode='r')[:n], dtype=np.float64)
        if ref.shape[0] != feats.shape[0] or ref.shape[1] != head[0].shape[0] or feats.shape[1] != head[0].shape[1]:
            print('[logits] cached ID-test logits/features do not match the head shape; using cached train logits.')
            return None
        err = float(np.abs(feats @ head[0].T + head[1] - ref).max())
        if err > rtol * max(float(np.abs(ref).max()), 1.0):
            print(f'[logits] features @ W.T + b does NOT reproduce the cached ID-test logits '
                  f'(max |diff| = {err:.3g}); using cached train logits for {model.model_name}.')
            return None
        print(f'[logits] head reproduces cached ID-test logits (max |diff| = {err:.2e}); '
              f'train logits rebuilt from features when needed.')
        return head

    @staticmethod
    def _resolve_id_dataset_name(path_to_imagenet):
        normalized_path = os.path.abspath(os.path.normpath(path_to_imagenet))
        for dataset_name, dataset_path in data.paths_config.dset_location_dict.items():
            if os.path.abspath(os.path.normpath(dataset_path)) == normalized_path:
                return dataset_name
        return os.path.basename(normalized_path) or normalized_path

    def id_cache(self, name):
        """<cache>/<name>[_<id_test_tag>]: method / score dirs whose contents depend on
        the ID test images and on this ID set's fits (cache_methods, scores)."""
        return os.path.join(self.path_to_cache, f'{name}_{self.id_test_tag}' if self.id_test_tag else name)

    def id_test_feature_dir(self, name):
        """<id_test_cache>/<name>: model outputs on the ID test images (cache_val,
        cache_val_inter) and the OpenOOD val tuning set (cache_openood_val). They depend on the
        checkpoint only, so ImageNet-LT shares ImageNet-1K's."""
        return os.path.join(self.id_test_cache, name)

    @property
    def scores_dir(self):
        """scores[_<id_test_tag>][_valtuned]: per-scenario score dumps and metrics.json.
        cache_methods (fits, per-hyperparameter ID-score caches over all 50k rows) is
        shared by both scenarios."""
        d = self.id_cache('scores')
        return f'{d}_valtuned' if self.val_tuned else d

    @property
    def metrics_json_path(self):
        return os.path.join(self.scores_dir, 'metrics.json')

    def _load_metrics_index(self):
        if not os.path.exists(self.metrics_json_path):
            return {}
        try:
            with open(self.metrics_json_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f'[Warning] Could not decode metrics JSON: {self.metrics_json_path}')
            return {}

    def _write_metrics_index(self, metrics_index):
        os.makedirs(os.path.dirname(self.metrics_json_path), exist_ok=True)
        tmp_path = f'{self.metrics_json_path}.{os.getpid()}.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(metrics_index, f, indent=2, sort_keys=True)
        os.replace(tmp_path, self.metrics_json_path)

    def _metrics_entry(self, metrics_index, model_name, method):
        return (
            metrics_index
            .get(self.id_dataset_name, {})
            .get(self.dataset_out.__name__, {})
            .get(model_name, {})
            .get(method)
        )

    @staticmethod
    def _metrics_entry_complete(entry):
        return entry is not None and entry.get('auroc') is not None and entry.get('fpr_at_95') is not None

    def pending_methods(self, model_name, methods):
        metrics_index = self._load_metrics_index()
        pending = []
        for method in methods:
            entry = self._metrics_entry(metrics_index, model_name, method)
            if self._metrics_entry_complete(entry):
                print(
                    f'[Skip] {method} already evaluated for '
                    f'id={self.id_dataset_name}, ood={self.dataset_out.__name__}, model={model_name}.'
                )
            else:
                pending.append(method)
        return pending

    def _store_method_metrics(self, model, method, method_results, bootstrap_ci):
        lock_path = f'{self.metrics_json_path}.lock'
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        with open(lock_path, 'a+') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                metrics_index = self._load_metrics_index()
                id_metrics = metrics_index.setdefault(self.id_dataset_name, {})
                ood_metrics = id_metrics.setdefault(self.dataset_out.__name__, {})
                model_metrics = ood_metrics.setdefault(model.model_name, {})
                model_metrics[method] = {
                    'id_dataset': self.id_dataset_name,
                    'id_dataset_path': self.path_to_imagenet,
                    'ood_dataset': self.dataset_out.__name__,
                    'ood_dataset_arg': self.dataset,
                    'model': model.model_name,
                    'method': method,
                    'auroc': float(method_results['ood_classes_mean_auroc']),
                    'fpr_at_95': float(method_results['ood_classes_mean_fpr_at_95']),
                    'samples_mean_auroc': float(method_results['samples_mean_auroc']),
                    'samples_mean_fpr_at_95': float(method_results['samples_mean_fpr_at_95']),
                    'bootstrap_ci': {
                        'auroc_mean': float(bootstrap_ci['auroc_mean']),
                        'auroc_ci': [float(v) for v in bootstrap_ci['auroc_ci']],
                        'fpr_mean': float(bootstrap_ci['fpr_mean']),
                        'fpr_ci': [float(v) for v in bootstrap_ci['fpr_ci']],
                    },
                    'val_acc': float(self.val_acc),
                    'train_acc': float(self.train_acc),
                    'updated_at': datetime.datetime.now().isoformat(timespec='seconds'),
                    **self.method_info.get(method, {}),
                }
                self._write_metrics_index(metrics_index)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def setup(self, dataset, model, ood_dataset_paths_prefix=None, clip_model=False, val_dir_override=None, train_dir_override=None):
        """Load and prepare the data."""
        self.dataset = dataset

        # transform from timm cfg
        config = resolve_data_config({}, model=model, use_test_size=True)
        if clip_model:
            test_transform = self.clip_transform
        else:
            test_transform = create_transform(**config)
        self.test_transform = test_transform

        available_OOD_datasets = {
            'NINCO': datasets.NINCO,
            'NINCO_OOD_unit_tests': datasets.NINCOOODUnitTests,
            'NINCO_popular_datasets_subsamples': datasets.NINCOPopularDatasetsSubsamples,
            'ImageNet-O': datasets.ImageNetO,
        }

        train_dir = train_dir_override or os.path.join(self.path_to_imagenet, 'train')
        val_dir = val_dir_override or self.test_dir
        if not os.path.isdir(train_dir):
            raise RuntimeError(
                f"ImageNet train directory not found at {train_dir}. "
                f"Covariance must be fit on the training set, not the validation set."
            )
        if not os.path.isdir(val_dir):
            raise RuntimeError(f"ImageNet val directory not found at {val_dir}.")
        self.dataset_in_train = dset.ImageFolder(train_dir, transform=test_transform)
        self.dataset_in_val = dset.ImageFolder(val_dir, transform=test_transform)
        if self.numeric_class_folders:
            # Folders are named by class index ("0".."999"), but ImageFolder sorts
            # them as strings ("0","1","10","100",...). Remap labels to
            # int(folder_name) so they align with the ImageNet-1k logit order.
            # (The ImageNet-1K val test set has wnid folders: already in that order.)
            for ds in (self.dataset_in_train, self.dataset_in_val):
                if not all(c.isdigit() for c in ds.classes):
                    continue
                remap = {i: int(c) for i, c in enumerate(ds.classes)}
                ds.samples = [(p, remap[t]) for (p, t) in ds.samples]
                ds.targets = [remap[t] for t in ds.targets]
        if dataset.endswith('.csv'):
            if ood_dataset_paths_prefix == None:
                self.dataset_out = datasets.ImageCSVDataset(image_table_csv=dataset, transform=test_transform, )
            else:
                self.dataset_out = datasets.ImageCSVDataset(image_table_csv=dataset, paths_prefix=ood_dataset_paths_prefix, transform=test_transform)
        else:
            self.dataset_out = available_OOD_datasets[dataset](transform=test_transform)

    @staticmethod
    def check_complete(path, expected_samples, sources=['features', 'labels_true', 'logits']):
        predictions = {}
        if os.path.exists(path):
            for source in sources:
                print('checking ', source)
                # NOTE: sort by shard index, not lexicographically. With >10 shards
                # ('0','1','10',...,'2',...) a lexicographic concatenation permutes
                # these arrays relative to the intermediate-feature shards, which
                # load_intermediate_features()/the MM++ train loaders sort numerically
                # -- that misaligns train_labels with the MM++ train features.
                names = sorted([f for f in os.listdir(path) if f.startswith(source + '_') and f.endswith('.npy')
                                and f[len(source + '_'):-len('.npy')].isdigit()],
                               key=lambda f: int(f[len(source + '_'):-len('.npy')]))
                if len(names) == 0:
                    print('No samples in {}'.format(path))
                    return False
                predictions[source] = np.concatenate([np.load(os.path.join(path, f)) for f in names])
                print('# samples: ',len(predictions[source]))
                if source == 'text_encoded' and len(predictions[source]) == 1000:
                    continue
                else:
                    if len(predictions[source]) != expected_samples:
                        print(f'There should be {expected_samples} samples of {source} in {path},'
                              f'but there are {len(predictions[source])}')
                        return False
        return predictions

    def load_train_labels_and_acc(self, model):
        """train_labels from cache_train/<model>/labels_true_*.npy; train_acc copied from an
        existing metrics.json entry of this model (same cache_train logits), else recomputed
        from the cached train logits."""
        path = os.path.join(self.path_to_cache, 'cache_train', model.model_name)
        pred = self.check_complete(path, expected_samples=len(self.dataset_in_train),
                                   sources=['labels_true'])
        if not pred:
            raise RuntimeError(f'cached train labels incomplete in {path}')
        self.train_labels = pred['labels_true']
        self.train_acc = None
        try:
            with open(self.metrics_json_path) as f:
                index = json.load(f)
            for per_ood in index.get(self.id_dataset_name, {}).values():
                for entry in per_ood.get(model.model_name, {}).values():
                    if isinstance(entry, dict) and (entry.get('train_acc') or -99) >= 0:   # -99 = not loaded
                        self.train_acc = float(entry['train_acc'])
                        break
                if self.train_acc is not None:
                    break
        except Exception as e:
            print(f'[train_acc] metrics.json lookup failed: {e}')
        if self.train_acc is None:
            head = self._validated_logit_head(model)
            if head is None:
                logits = self.check_complete(path, expected_samples=len(self.dataset_in_train),
                                             sources=['logits'])['logits']
                predicted = np.argmax(logits, axis=-1)
            else:   # train logits are not cached: argmax of features @ W.T + b
                feats = self.check_complete(path, expected_samples=len(self.dataset_in_train),
                                            sources=['features'])['features']
                predicted = utils.head_argmax(feats, *head)
            self.train_acc = float(np.equal(predicted, self.train_labels).mean())
        print('Accuracy train: ', self.train_acc, '(labels only; features not loaded)')

    def get_features_and_logits(self, model, train=True, val=True, ood=True, overwrite='no'):
        if train:
            save_path_train = os.path.join(os.path.join(self.path_to_cache, 'cache_train', model.model_name))
            # Linear-head models: train logits are not cached (rebuilt on demand from the
            # features, see logits_id_train). Others keep logits_*.npy in cache_train.
            self._logit_head = self._validated_logit_head(model)
            self._logits_id_train = None
            train_sources = ['features', 'labels_true']
            if self._logit_head is None:
                train_sources.append('logits')
            if overwrite in {'no', 'ood', 'notrain'}:
                predictions_train = self.check_complete(save_path_train, expected_samples=len(self.dataset_in_train),
                                                        sources=train_sources)
            else:
                predictions_train = None
            if not predictions_train:
                print('Train features not complete, extracting...')
                extract_features(model, self.dataset_in_train, wo_head=False, savepath=save_path_train,
                                 save_logits=self._logit_head is None)
                predictions_train = self.check_complete(save_path_train, expected_samples=len(self.dataset_in_train),
                                                        sources=train_sources)
            self.train_labels = predictions_train['labels_true']
            self.feature_id_train = predictions_train['features'].astype(np.float64)  # [:,:,0,0]
            if self._logit_head is None:
                self._logits_id_train = predictions_train['logits'].astype(np.float64)
                predicted_classes_train = np.argmax(self._logits_id_train, axis=-1)
            else:
                predicted_classes_train = utils.head_argmax(self.feature_id_train, *self._logit_head)
            self.train_acc = np.equal(predicted_classes_train, predictions_train['labels_true']).mean()
            print('Accuracy train: ', self.train_acc)
            print('Done')
        if val:
            save_path_val = os.path.join(self.id_test_feature_dir('cache_val'), model.model_name)
            if overwrite in {'no', 'ood'}:
                predictions_val = self.check_complete(save_path_val, expected_samples=len(self.dataset_in_val))
            else:
                predictions_val = None
            if not predictions_val:
                print('Val features not complete, extracting...')
                extract_features(model, self.dataset_in_val, wo_head=False, savepath=save_path_val)
                predictions_val = self.check_complete(save_path_val, expected_samples=len(self.dataset_in_val))
            self.feature_id_val = predictions_val['features'].astype(np.float64)
            self.logits_id_val = predictions_val['logits'].astype(np.float64)
            self.labels_id_val = predictions_val['labels_true']
            print('Computing softmax...')
            self.softmax_id_val = softmax(self.logits_id_val, axis=-1)
            self.predicted_classes = np.argmax(self.logits_id_val, axis=-1)
            self.val_acc = np.equal(self.predicted_classes, self.labels_id_val).mean()
            print('Accuracy val: ', self.val_acc)
            print('Done')
        if ood:
            save_path_ood = os.path.join(os.path.join(self.path_to_cache, 'cache_ood', model.model_name, self.dataset_out.__name__))
            if overwrite in {'no'}:
                predictions_ood = self.check_complete(save_path_ood, expected_samples=len(self.dataset_out))
            else:
                predictions_ood = None
            if not predictions_ood:
                print('OOD features ({}) not complete, extracting...'.format(self.dataset))
                extract_features(model, self.dataset_out, wo_head=False, savepath=save_path_ood)
                predictions_ood = self.check_complete(save_path_ood, expected_samples=len(self.dataset_out))
            self.feature_ood = predictions_ood['features'].astype(np.float64)
            self.logits_ood = predictions_ood['logits'].astype(np.float64)
            self.labels_ood = predictions_ood['labels_true']
            print('Computing softmax...')
            self.softmax_ood = softmax(self.logits_ood, axis=-1)
            print('Done')

    @staticmethod
    def openood_val_imagenet_mask(dataset_in1k_val):
        """Boolean mask over the rows of an ImageFolder of ImageNet-1K val/ (files
        ILSVRC2012_val_XXXXXXXX_<wnid>.JPEG): True for the 5k images of OpenOOD's
        val_imagenet.txt (tuning split), False for test_imagenet.txt (45k).
        Labels are checked against OpenOOD's imglists."""
        def read(name):
            with open(os.path.join(OPENOOD_IMGLIST, name)) as fh:
                rows = [l.split() for l in fh if l.strip()]
            return {os.path.basename(r[0])[:23]: int(r[1]) for r in rows}
        val5k, test45k = read('val_imagenet.txt'), read('test_imagenet.txt')
        ids = [os.path.basename(p)[:23] for p, _ in dataset_in1k_val.samples]
        labels = np.array([t for _, t in dataset_in1k_val.samples])
        if not all(i in val5k or i in test45k for i in ids) or len(set(ids)) != len(ids):
            raise RuntimeError('ImageNet-1K val rows do not map one-to-one onto OpenOOD val/test_imagenet')
        mask = np.array([i in val5k for i in ids])
        ref = np.array([val5k[i] if m else test45k[i] for i, m in zip(ids, mask)])
        if (ref != labels).any():
            raise RuntimeError(f'{(ref != labels).sum()} ImageNet-1K val labels disagree with OpenOOD imglists')
        print(f'[OpenOOD split] ImageNet-1K val: {mask.sum()} val_imagenet (tuning) + {(~mask).sum()} test_imagenet')
        return mask

    def _cached_features(self, model, dataset, name, overwrite):
        """Features / logits of ``dataset`` from <id_test_cache>/cache_openood_val/<model>/<name>,
        extracted (utils.extract_features, as for the ID/OOD sets) when incomplete or
        overwrite='all'."""
        save_path = os.path.join(self.id_test_feature_dir('cache_openood_val'), model.model_name, name)
        sources = ['features', 'labels_true', 'logits']
        pred = self.check_complete(save_path, expected_samples=len(dataset), sources=sources) \
            if overwrite != 'all' else None
        if not pred:
            print(f'Tuning-set outputs ({name}) not complete, extracting...')
            extract_features(model, dataset, wo_head=False, savepath=save_path)
            pred = self.check_complete(save_path, expected_samples=len(dataset), sources=sources)
        return pred

    def get_openood_tune_split(self, model, overwrite='no'):
        """Val-tuned scenario data (OpenOOD v1.5): the val_imagenet mask over the ID test
        rows (ImageNet-1K val JPEGs, for both ID sets) and the val_openimage_o dataset and
        outputs, cached in <id_test_cache>/cache_openood_val/<model>/val_openimage_o."""
        self.tune_mask = self.openood_val_imagenet_mask(self.dataset_in_val)
        with open(os.path.join(OPENOOD_IMGLIST, 'val_openimage_o.txt')) as fh:
            rels = [l.split()[0] for l in fh if l.strip()]
        oio_val = datasets.ImageDictDataset({r: 'val_openimage_o' for r in rels},
                                            paths_prefix=os.path.join(OPENOOD_DATA, 'images_largescale'),
                                            name='val_openimage_o', transform=self.test_transform)
        pred = self._cached_features(model, oio_val, 'val_openimage_o', overwrite)
        logits = pred['logits'].astype(np.float64)
        self.tune_ood = {'dataset_out': oio_val,
                         'feature_ood': pred['features'].astype(np.float64),
                         'logits_ood': logits,
                         'softmax_ood': softmax(logits, axis=-1),
                         'labels_ood': pred['labels_true']}

    @contextlib.contextmanager
    def _ood_is_tuning_set(self):
        """Temporarily make val_openimage_o the OOD set seen by _dispatch_method."""
        saved = {k: getattr(self, k) for k in self.tune_ood}
        try:
            for k, v in self.tune_ood.items():
                setattr(self, k, v)
            yield
        finally:
            for k, v in saved.items():
                setattr(self, k, v)

    def fixed_hparams(self, method):
        """Hyperparameters used when not tuned (and the base of every tuned call)."""
        if method == 'knn':
            # K = 1000 (paper, ImageNet-1K), 50 (OpenOOD default, ImageNet-LT).
            return {'K': 50 if self.id_dataset_name == 'ImageNet-LT' else 1000}
        return dict(FIXED_HPARAMS.get(method, {}))

    def tuning_grid(self, method):
        """All hyperparameter combinations of TUNING_GRIDS[method] (ViM: dim < D only)."""
        grid = dict(TUNING_GRIDS.get(method, {}))
        if method == 'ViM':
            grid['dim'] = [d for d in grid['dim'] if d < self.feature_id_val.shape[1]]
        if not grid or not all(grid.values()):
            return []
        keys = list(grid)
        return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]

    def _tune_hparams(self, method, model, w, b, path):
        """Grid search on OpenOOD val: AUROC of the val_imagenet rows of the ID scores
        vs the val_openimage_o scores; strict > keeps the first best combination. The
        choice depends on the model and the ID fit only, so it is cached in
        <cache_methods>/<model>/valtuned_<method>.json and reused for every OOD test set."""
        grid = self.tuning_grid(method)
        sel_path = os.path.join(path, f'valtuned_{method}.json')
        if os.path.exists(sel_path):
            with open(sel_path) as fh:
                sel = json.load(fh)
            if sel.get('grid') == grid and sel.get('n_id_tune') == int(self.tune_mask.sum()):
                print(f'[val_tuned] {method}: cached choice {sel["hparams"]} '
                      f'(val AUROC {100 * sel["val_auroc"]:.2f})')
                return sel['hparams'], sel['val_auroc']
        best, best_auroc = None, -np.inf
        for hp in grid:
            with self._ood_is_tuning_set():
                s_id, s_ood = self._dispatch_method(method, model, w, b, path, hp=hp)
            a = auroc_ood(s_id[self.tune_mask], s_ood)
            print(f'[val_tuned] {method} {hp}: val AUROC {100 * a:.2f}')
            if a > best_auroc:
                best, best_auroc = hp, a
        if best is not None:
            with open(sel_path, 'w') as fh:
                json.dump({'method': method, 'hparams': best, 'val_auroc': float(best_auroc),
                           'grid': grid, 'n_id_tune': int(self.tune_mask.sum()),
                           'n_ood_tune': int(len(self.tune_ood['feature_ood']))}, fh, indent=2)
        return best, float(best_auroc)

    def get_intermediate_features(self, model, train=True, val=True, ood=True, overwrite='no'):
        """Extract and cache intermediate (per-layer) features for MM++."""
        n_layers = len(utils.get_layer_config(model, model.model_name))

        if train:
            # The MM++ evaluators stream train features from inter_train_path one
            # layer at a time, so we only need a completeness check here -- never
            # the full train array in RAM (that is ~100+ GB for ImageNet-1K and
            # is what OOM-kills the job). Use the mmap-based header check.
            save_path = os.path.join(self.path_to_cache, 'cache_train_inter', model.model_name)
            complete = utils.intermediate_features_complete(
                save_path, n_expected=len(self.dataset_in_train), n_layers=n_layers)
            if not complete or overwrite not in {'no', 'ood', 'notrain'}:
                print('[MM++] Train intermediate features not complete, extracting...')
                extract_intermediate_features(model, self.dataset_in_train, save_path)
            self.inter_train_path   = save_path
            self.inter_feats_train  = None  # streamed from disk by MM++ evaluators

        if val:
            save_path = os.path.join(self.id_test_feature_dir('cache_val_inter'), model.model_name)
            inter = load_intermediate_features(save_path, n_expected=len(self.dataset_in_val))
            if inter is None or len(inter) != n_layers or overwrite not in {'no', 'ood'}:
                print('[MM++] Val intermediate features not complete, extracting...')
                extract_intermediate_features(model, self.dataset_in_val, save_path)
                inter = load_intermediate_features(save_path, n_expected=len(self.dataset_in_val))
            self.inter_feats_val = inter  # list of [N_val, D_l]

        if ood:
            save_path = os.path.join(self.path_to_cache, 'cache_ood_inter',
                                     model.model_name, self.dataset_out.__name__)
            inter = load_intermediate_features(save_path, n_expected=len(self.dataset_out))
            if inter is None or len(inter) != n_layers or overwrite not in {'no'}:
                print(f'[MM++] OOD intermediate features ({self.dataset}) not complete, extracting...')
                extract_intermediate_features(model, self.dataset_out, save_path)
                inter = load_intermediate_features(save_path, n_expected=len(self.dataset_out))
            self.inter_feats_ood = inter  # list of [N_ood, D_l]

    def get_patch_features(self, model, train=True, val=True, ood=True, overwrite='no'):
        """Load (extracting when missing) the PatchMaha F2 features: per-dim max over
        the final-normed patch tokens, cached as ``patchmax_{i}.npy`` next to each
        split's ``features_{i}.npy`` (cache_train / cache_val / cache_ood)."""
        splits = []
        if train:
            splits.append(('train', self.dataset_in_train,
                           os.path.join(self.path_to_cache, 'cache_train', model.model_name),
                           {'no', 'ood', 'notrain'}))
        if val:
            splits.append(('val', self.dataset_in_val,
                           os.path.join(self.id_test_feature_dir('cache_val'), model.model_name),
                           {'no', 'ood'}))
        if ood:
            splits.append(('ood', self.dataset_out,
                           os.path.join(self.path_to_cache, 'cache_ood', model.model_name,
                                        self.dataset_out.__name__),
                           {'no'}))
        if self.val_tuned and self.tune_ood is not None:   # OOD tuning set, for PatchMaha's sigmas
            splits.append(('tune_ood', self.tune_ood['dataset_out'],
                           os.path.join(self.id_test_feature_dir('cache_openood_val'), model.model_name,
                                        self.tune_ood['dataset_out'].__name__),
                           {'no', 'ood', 'notrain'}))
        for split, dataset, save_path, reuse_modes in splits:
            cached = (self.check_complete(save_path, expected_samples=len(dataset),
                                          sources=['patchmax'])
                      if overwrite in reuse_modes else None)
            if not cached:
                print(f'[PatchMaha] {split} patch-max features not complete, extracting...')
                utils.extract_patchmax_features(model, dataset, save_path)
                cached = self.check_complete(save_path, expected_samples=len(dataset),
                                             sources=['patchmax'])
            if split == 'tune_ood':
                self.tune_patch_ood = cached['patchmax']
            else:
                setattr(self, f'patch_{split}', cached['patchmax'])

    def get_features_clip(self, model, train=False, val=True, ood=True, overwrite='no',openclip=False):
        if train:
            save_path_train = os.path.join(os.path.join(self.path_to_cache, 'cache_train', model.model_name))
            if overwrite in {'no', 'ood'}:
                predictions_train = self.check_complete(save_path_train, expected_samples=len(self.dataset_in_train),
                                                      sources=['features', 'labels_true'])
            else:
                predictions_train = None
            if not predictions_train:
                print('train features not complete, extracting...')
                if openclip:
                    extract_openclip_embeddings(model, self.dataset_in_train, text=None, savepath=save_path_train)
                else:
                    extract_clip_embeddings(model, self.dataset_in_train, text=None, savepath=save_path_train)
                predictions_train = self.check_complete(save_path_train, expected_samples=len(self.dataset_in_train),
                                                      sources=['features', 'labels_true'])
            self.feature_id_train = predictions_train['features'].astype(np.float64)
            self.labels_id_train = predictions_train['labels_true']
            self.clip_labels_true = predictions_train['labels_true']
            print('train done.')           
        if val:
            save_path_val = os.path.join(self.id_test_feature_dir('cache_val'), model.model_name)
            if overwrite in {'no', 'ood'}:
                predictions_val = self.check_complete(save_path_val, expected_samples=len(self.dataset_in_val),
                                                      sources=['features', 'labels_true', 'text_encoded'])
            else:
                predictions_val = None
            if not predictions_val:
                print('Val features not complete, extracting...')
                text_labels = np.load('model_outputs/im_class_clean.npy')
                if openclip:
                    extract_openclip_embeddings(model, self.dataset_in_val, text=text_labels, savepath=save_path_val)
                else:
                    extract_clip_embeddings(model, self.dataset_in_val, text=text_labels, savepath=save_path_val)
                predictions_val = self.check_complete(save_path_val, expected_samples=len(self.dataset_in_val),
                                                      sources=['features', 'labels_true', 'text_encoded'])
            self.feature_id_val = predictions_val['features'].astype(np.float64)
            self.labels_id_val = predictions_val['labels_true']
            self.labels_encoded_clip = predictions_val['text_encoded']
            self.clip_labels_true = predictions_val['labels_true']
            print('Val done.')
        if ood:
            save_path_ood = os.path.join(
                os.path.join(self.path_to_cache, 'cache_ood', model.model_name, self.dataset_out.__name__))
            if overwrite in {'no', }:
                predictions_ood = self.check_complete(save_path_ood, expected_samples=len(self.dataset_out),
                                                      sources=['features', 'labels_true'])
            else:
                predictions_ood = None
            if not predictions_ood:
                print('OOD features ({}) not complete, extracting...'.format(self.dataset_out.__name__))
                if openclip:
                    print('Using openclip...')
                    extract_openclip_embeddings(model, self.dataset_out, savepath=save_path_ood)
                else:
                    extract_clip_embeddings(model, self.dataset_out, savepath=save_path_ood)
                predictions_ood = self.check_complete(save_path_ood, expected_samples=len(self.dataset_out),
                                                      sources=['features', 'labels_true'])
            self.feature_ood = predictions_ood['features'].astype(np.float64)
            self.labels_ood = predictions_ood['labels_true']
            print('OOD done.')

    def _dispatch_method(self, method, model, w, b, path, hp=None):
        """Run a single OOD method and return (scores_id, scores_ood) over all ID test
        rows. ``hp`` overrides fixed_hparams(method) for the methods in TUNING_GRIDS."""
        hp = {**self.fixed_hparams(method), **(hp or {})}
        if method == 'MSP':
            return evaluate_MSP(self.softmax_id_val, self.softmax_ood)
        if method == 'MaxLogit':
            return evaluate_MaxLogit(self.logits_id_val, self.logits_ood)
        if method == 'KL_Matching':
            # train logits as a callable: only rebuilt when the class reference is not cached
            return evaluate_KL_Matching(
                lambda: self.logits_id_train, self.train_labels,
                self.logits_id_val, self.logits_ood, path)
        if method == 'Energy':
            return evaluate_Energy(self.logits_id_val, self.logits_ood)
        if method == 'Energy+React':
            return evaluate_Energy_React(
                self.feature_id_train, self.feature_id_val, self.feature_ood, w, b, path,
                clip_quantile=hp['clip_quantile'])
        if method == 'ODIN':
            # The perturbation is rescaled by the model's own input std.
            input_std = resolve_data_config({}, model=model, use_test_size=True)['std']
            return evaluate_ODIN(
                model, self.dataset_in_val, self.dataset_out, path,
                T=hp['T'], epsilon=hp['epsilon'], batch_size=model.batch_size,
                input_std=input_std)
        if method == 'PatchMaha':
            # val-tuned: S = s_g/sigma_g + s_p/sigma_p, sigmas = score stds over the OpenOOD
            # val set (5k val_imagenet + val_openimage_o); not tuned: uniform sum
            tune = ((self.tune_mask, self.tune_ood['feature_ood'], self.tune_patch_ood)
                    if self.val_tuned else None)
            return evaluate_PatchMaha(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.patch_train, self.patch_val, self.patch_ood,
                self.train_labels, path, tune=tune, info=self.method_info.setdefault(method, {}))
        if method == 'ViM':
            return evaluate_ViM(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                w, b, path, dim=hp['dim'])  # dim None: released D-dependent rule
        if method == 'GEN':
            return evaluate_GEN(self.softmax_id_val, self.softmax_ood,
                                gamma=hp['gamma'], M=hp['M'])
        if method == 'NECO':
            return evaluate_NECO(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.logits_id_val, self.logits_ood, path,
                neco_dim=100, arch=neco_arch_type(model.model_name))
        if method == 'NCI':
            return evaluate_NCI(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.logits_id_val, self.logits_ood, w, path, alpha=hp['alpha'])
        if method == 'fDBD':
            return evaluate_fDBD(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.logits_id_val, self.logits_ood, w, path,
                distance_as_normalizer=hp['distance_as_normalizer'])
        if method == 'Mahalanobis':
            return evaluate_Mahalanobis(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.train_labels, path)
        if method == 'Mahalanobis_norm':
            return evaluate_Mahalanobis_norm(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.train_labels, path)
        # RS-Maha disabled (beta-selection split unclear; see detection_methods.py):
        # if method == 'Maha_radial_norm':
        #     return evaluate_Maha_radial_norm(
        #         self.feature_id_train, self.feature_id_val, self.feature_ood,
        #         self.train_labels, path)
        # if method.startswith('Maha_radial_norm_b'):
        #     return evaluate_Maha_radial_norm(
        #         self.feature_id_train, self.feature_id_val, self.feature_ood,
        #         self.train_labels, path,
        #         beta=float(method[len('Maha_radial_norm_b'):].replace('m', '-')))
        if method == 'Relative_Mahalanobis':
            return evaluate_Relative_Mahalanobis(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.train_labels, path)
        if method == 'MahaVar':
            # Reference protocol (external/mahavar): covariance + 1e-3 I, alpha selected
            # on OpenOOD val_imagenet vs val_openimage_o inside evaluate_MahaVar (its own
            # grid); scores_id holds the 45k test_imagenet rows only. Val-tuned only.
            if not self.val_tuned:
                raise ValueError('MahaVar has no fixed alpha: run it with --val_tuned.')
            return evaluate_MahaVar(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.train_labels, path, reg=1e-3, info=self.method_info.setdefault(method, {}),
                tune=(self.tune_mask, self.tune_ood['feature_ood']))
        if method == 'Relative_Mahalanobis_norm':
            return evaluate_Relative_Mahalanobis_norm(
                self.feature_id_train, self.feature_id_val, self.feature_ood,
                self.train_labels, path)
        if method in NONPARAM_BASES:
            return self._nonparametric(method, self.feature_id_train, self.feature_id_val,
                                       self.feature_ood, path, hp)
        if method == 'KPCA_CoP':
            return evaluate_KPCA(
                self.feature_id_train, self.feature_id_val, self.feature_ood, path,
                method='CoP', exp_var_ratio=0.99)
        if method == 'SCALE':
            return evaluate_SCALE(
                self.feature_id_val, self.feature_ood, w, b, path, percentile=hp['percentile'])
        if method == 'ASH-S':
            return evaluate_ASH_S(
                self.feature_id_val, self.feature_ood, w, b, path, percentile=hp['percentile'])
        if method == 'AdaSCALE':
            return evaluate_AdaSCALE(
                model, self.dataset_in_val, self.dataset_out, w, b, path,
                variant='A', min_percentile=hp['percentiles'][0], max_percentile=hp['percentiles'][1],
                k1=1, k2=5, lmbda=10, perturb_ratio=0.05,
                perturb_magnitude=0.5, num_calibration_samples=5000,
                batch_size=model.batch_size, seed=0)
        if method == 'MM_plus_plus':
            return evaluate_MM_plus_plus_topk_gating(
                train_inter_path=self.inter_train_path,
                layer_feats_val=self.inter_feats_val,
                layer_feats_ood=self.inter_feats_ood,
                train_labels=self.train_labels,
                path=path,
                K=2,
            )
        if method == 'MM_plus_plus_BD':
            # MM_plus_plus with its covariance made block-diagonal (cross-layer
            # blocks zeroed); reuses the MM_plus_plus fit.
            return evaluate_MM_plus_plus_topk_gating(
                train_inter_path=self.inter_train_path,
                layer_feats_val=self.inter_feats_val,
                layer_feats_ood=self.inter_feats_ood,
                train_labels=self.train_labels,
                path=path,
                K=2,
                block_diagonal=True,
            )
        if method == 'XMaha':
            return evaluate_XMaha(
                train_inter_path=self.inter_train_path,
                layer_feats_val=self.inter_feats_val,
                layer_feats_ood=self.inter_feats_ood,
                train_labels=self.train_labels,
                path=path,
            )
        if method == 'XMaha_ln':
            # Upstream-faithful X-Maha: the model's final LayerNorm on every
            # block's pooled feature (peft_vit.py:425 applies ln_post to each
            # block's CLS). Upstream only covers token-pooled ViTs; for
            # avg-pooled ones (EVA-02, BEiT-v2) the cached block features are
            # already the patch-token mean, so fc_norm on them is the same
            # per-block pre-logit map (fc_norm(block_last) == cached 'norm').
            global_pool = getattr(model, 'global_pool', 'token')
            if global_pool == 'avg':
                norm = getattr(model, 'fc_norm', None)
            elif global_pool == 'token':
                norm = getattr(model, 'norm', None)
            else:
                norm = None
            if not isinstance(norm, torch.nn.LayerNorm):
                raise NotImplementedError(
                    f'XMaha_ln needs a token-pooled ViT with a LayerNorm model.norm '
                    f'or an avg-pooled one with a LayerNorm fc_norm; '
                    f'{model.model_name} (global_pool={global_pool!r}) does not qualify.')
            if _xmaha_stream():
                # No per-block feature caches: one streaming train pass (xmaha_stream.py).
                from xmaha_stream import evaluate_XMaha_ln_stream
                return evaluate_XMaha_ln_stream(model, self, path, norm)
            return evaluate_XMaha(
                train_inter_path=self.inter_train_path,
                layer_feats_val=self.inter_feats_val,
                layer_feats_ood=self.inter_feats_ood,
                train_labels=self.train_labels,
                path=path,
                final_norm={'weight': norm.weight.detach().cpu().numpy(),
                            'bias': norm.bias.detach().cpu().numpy(),
                            'eps': norm.eps},
            )
        raise NotImplementedError(f'Method {method} not implemented.')

    def _nonparametric(self, method, f_train, f_val, f_ood, path, hp):
        """knn / NNGuide / KPCA_CoRP on the given (train, ID-test, OOD) features. knn's K and
        NNGuide's k / bank_ratio come from ``hp`` (fixed_hparams or the val-tuned values)."""
        if method == 'knn':
            return evaluate_KNN(f_train, f_val, f_ood, path, K=hp['K'])
        if method == 'NNGuide':
            # The energy factor always comes from the model's logits (F2 has no head);
            # only the guidance (bank of energy-scaled train features) changes with F.
            # train logits as a callable: only rebuilt when the guidance bank is not cached
            return evaluate_NNGuide(f_train, lambda: self.logits_id_train, f_val, self.logits_id_val,
                                    f_ood, self.logits_ood, path,
                                    k=hp['k'], bank_ratio=hp['bank_ratio'])
        if method == 'KPCA_CoRP':
            return evaluate_KPCA(f_train, f_val, f_ood, path,
                                 method='CoRP', exp_var_ratio=0.5, gamma=3.0, M=4096)
        raise NotImplementedError(f'{method} is not a non-parametric base.')

    def evaluate(self, model, OOD_classes, methods=['MSP'], n_bootstrap_seeds=3):
        # patly adapted from https://github.com/haoqiwang/vim/blob/master/benchmark.py
        methods = self.pending_methods(model.model_name, methods)
        if not methods:
            print(
                f'No pending methods for id={self.id_dataset_name}, '
                f'ood={self.dataset_out.__name__}, model={model.model_name}.'
            )
            return {}

        path = os.path.join(self.id_cache('cache_methods'), model.model_name)
        if not os.path.exists(path):
            os.makedirs(path)

        # Classifier head weights of the checkpoint, for the methods that re-apply
        # the head to reshaped features (Energy+React, SCALE, ASH-S, AdaSCALE, ViM, NCI, fDBD).
        w, b = None, None
        if {'Energy+React', 'SCALE', 'ASH-S', 'AdaSCALE', 'ViM', 'NCI', 'fDBD'} & set(methods):
            try:
                # utils.classifier_head: timm's get_classifier(), else the
                # .fc / .classifier / .head.fc / .head chain (EfficientNetV2 has
                # .classifier and no .head).
                w, b = utils.classifier_weights(model)
            except Exception as e:
                print(f'[Warning] Could not extract w/b for Energy+React: {e}')
                w, b = None, None

        methods_results = {}
        for method in methods:
            method_batch_size = getattr(model, 'batch_size', None)
            try:
                while True:
                    try:
                        # fresh per (model, OOD set, method): merged into its metrics entry
                        info = self.method_info[method] = {'val_tuned': self.val_tuned}
                        hp = None
                        if self.val_tuned and method in TUNING_GRIDS:
                            hp, val_auroc = self._tune_hparams(method, model, w, b, path)
                            if hp is not None:
                                info.update({'hparam_val_auroc': val_auroc,
                                             'hparam_selection': 'openood_v1.5_val'})
                        if method in TUNING_GRIDS:
                            info['hparams'] = {**self.fixed_hparams(method), **(hp or {})}
                        scores_id, scores_ood = self._dispatch_method(method, model, w, b, path, hp=hp)
                        if self.val_tuned and method != 'MahaVar':   # MahaVar returns the test rows itself
                            scores_id = scores_id[~self.tune_mask]
                        info['id_test'] = ('openood_v1.5_test_imagenet' if self.val_tuned
                                           else 'imagenet1k_val_all')
                        info['n_id_test'] = int(len(scores_id))
                        break
                    except Exception as inner_exc:
                        if is_cuda_oom(inner_exc) and halve_batch_size(
                            model, f'method={method} model={model.model_name}'
                        ):
                            continue
                        raise

                print('s-id finite:',np.isfinite(scores_id).all())
                print('s-ood finite:',np.isfinite(scores_ood).all())
                methods_results[method] = {'scores_id': scores_id,
                                           'scores_ood': scores_ood}
                if self.val_tuned:   # scores_id: OpenOOD test_imagenet rows of ImageNet-1K val only
                    methods_results[method]['id_rows'] = ~self.tune_mask

                for c in OOD_classes:
                    class_indices = np.where(self.labels_ood == self.dataset_out.class_to_idx[c])
                    scores_on_ood_class = scores_ood[class_indices]
                    methods_results[method][c] = {'auroc': auroc_ood(scores_id, scores_on_ood_class),
                                                  'fpr_at_95': fpr_at_tpr(scores_id, scores_on_ood_class, 0.95)}
                methods_results[method]['samples_mean_auroc'] = auroc_ood(scores_id, scores_ood)
                methods_results[method]['samples_mean_fpr_at_95'] = fpr_at_tpr(scores_id, scores_ood, 0.95)
                methods_results[method]['ood_classes_mean_auroc'] = np.mean(
                    np.array([methods_results[method][c]['auroc'] for c in OOD_classes]))
                methods_results[method]['ood_classes_mean_fpr_at_95'] = np.mean(
                    np.array([methods_results[method][c]['fpr_at_95'] for c in OOD_classes]))

                auroc_pt  = methods_results[method]['ood_classes_mean_auroc']
                fpr_pt    = methods_results[method]['ood_classes_mean_fpr_at_95']
                ci = bootstrap_ci(scores_id, scores_ood,
                                  seeds=tuple(range(n_bootstrap_seeds)), n_bootstrap=1000)
                methods_results[method]['bootstrap_ci'] = ci
                self._store_method_metrics(model, method, methods_results[method], ci)
                print(
                    '{} on {} evaluated with {}.\n'
                    'Auroc: {:.4f}  95% CI [{:.4f}, {:.4f}]\n'
                    'fpr at 95: {:.4f}  95% CI [{:.4f}, {:.4f}]\n'
                    'accuracy val: {}\n accuracy train: {}'.format(
                        method, self.dataset, model.model_name,
                        auroc_pt,  ci['auroc_ci'][0], ci['auroc_ci'][1],
                        fpr_pt,    ci['fpr_ci'][0],   ci['fpr_ci'][1],
                        self.val_acc, self.train_acc,
                    )
                )
            except Exception as e:
                print(f'[ERROR] Method {method} failed on {model.model_name} / {self.dataset}: {e}')
                traceback.print_exc()
                methods_results.pop(method, None)
                continue
            finally:
                if method_batch_size is not None and getattr(model, 'batch_size', None) != method_batch_size:
                    print(
                        f'[OOM] method={method} model={model.model_name} '
                        f'ood={self.dataset}: restoring batch_size to {method_batch_size}.'
                    )
                    model.batch_size = method_batch_size
        # save results
        savepath = os.path.join(self.scores_dir, model.model_name, self.dataset_out.__name__)
        if not os.path.exists(savepath):
            os.makedirs(savepath)
        eval_time = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        id_labels = self.labels_id_val[~self.tune_mask] if self.val_tuned else self.labels_id_val
        np.savez(os.path.join(savepath, f'E{eval_time}.npz'), methods_results=methods_results,
                 id_labels=id_labels, ood_labels=self.labels_ood, ood_classes=OOD_classes,
                 val_acc=self.val_acc, train_acc=self.train_acc)


def bootstrap_ci(scores_id, scores_ood, seeds=(0, 1, 2), n_bootstrap=1000):
    """
    Bootstrap 95% CI for AUROC and FPR@95 across multiple random seeds.

    Each seed draws n_bootstrap independent resamples (with replacement) of the
    ID and OOD score vectors, producing a total of len(seeds)*n_bootstrap estimates.
    The 2.5th / 97.5th percentiles of all estimates form the 95% CI.

    Args:
        scores_id:   [N_id] ID validation scores
        scores_ood:  [N_ood] OOD test scores
        seeds:       iterable of integer RNG seeds (paper requires ≥ 3)
        n_bootstrap: number of resamples per seed

    Returns:
        dict with keys auroc_mean, auroc_ci, fpr_mean, fpr_ci
    """
    aurocs, fprs = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for _ in range(n_bootstrap):
            sid = scores_id[rng.integers(0, len(scores_id), len(scores_id))]
            sod = scores_ood[rng.integers(0, len(scores_ood), len(scores_ood))]
            aurocs.append(auroc_ood(sid, sod))
            fprs.append(fpr_at_tpr(sid, sod, 0.95))
    return {
        'auroc_mean': float(np.mean(aurocs)),
        'auroc_ci':   (float(np.percentile(aurocs, 2.5)),
                       float(np.percentile(aurocs, 97.5))),
        'fpr_mean':   float(np.mean(fprs)),
        'fpr_ci':     (float(np.percentile(fprs, 2.5)),
                       float(np.percentile(fprs, 97.5))),
    }


methods_train_usage = {
    'MSP':                      False,
    'MaxLogit':                 False,
    'KL_Matching':              True,
    'Energy':                   False,
    'Energy+React':             True,
    'ODIN':                     False,
    'Mahalanobis':              True,
    'Mahalanobis_norm':         True,
    # 'Maha_radial_norm':       True,   # RS-Maha disabled
    'Relative_Mahalanobis':     True,
    'Relative_Mahalanobis_norm': True,
    'MahaVar':                  True,
    'knn':                      True,
    'NNGuide':                  True,
    'KPCA_CoP':                 True,
    'KPCA_CoRP':                True,
    'SCALE':                    False,
    'ASH-S':                    False,
    'AdaSCALE':                 False,
    'MM_plus_plus':             True,
    'MM_plus_plus_BD':          True,
    'XMaha':                    True,
    'XMaha_ln':                 True,
    'ViM':                      True,
    'GEN':                      False,
    'NECO':                     True,
    'NCI':                      True,
    'fDBD':                     True,
    'PatchMaha':                True,
}

# Parameterised method families (prefix -> uses train), e.g. the disabled 'Maha_radial_norm_b0.5'.
methods_train_usage_prefixes = {
    # 'Maha_radial_norm_b':     True,   # RS-Maha disabled
}


def method_uses_train(method):
    """methods_train_usage lookup that also resolves parameterised names.
    Raises KeyError for an unknown method."""
    if method in methods_train_usage:
        return methods_train_usage[method]
    for prefix, uses_train in methods_train_usage_prefixes.items():
        if method.startswith(prefix):
            return uses_train
    raise KeyError(method)

parser = argparse.ArgumentParser(description='OOD evaluation (ImageNet-1K or ImageNet-LT as ID)')
parser.add_argument('--path_to_weights', default='model_weights', )
parser.add_argument('--model_name', default='convnext_base_in22ft1k')
parser.add_argument('--dataset', type=str, default='NINCO') #choices=['NINCO', 'NINCO_OOD_unit_tests', 'NINCO_popular_datasets_subsamples' ...csv],
parser.add_argument('--dataset_paths_prefix', type=str) #choices=['NINCO', 'NINCO_OOD_unit_tests', 'NINCO_popular_datasets_subsamples' ...csv],
parser.add_argument('--overwrite_model_outputs', type=str, choices=['no', 'all', 'notrain', 'ood'], default='no')
parser.add_argument('--method', default='MM_plus_plus')
parser.add_argument('--id', choices=sorted(ID_BY_CLI), default=None,
                    help='In-distribution set: sets the default --path_to_imagenet, '
                         '--path_to_cache, ID test split, label mapping and the '
                         '--method all list. Default: inferred from --path_to_imagenet, '
                         'else imagenet1k.')
parser.add_argument('--path_to_imagenet', default=None,
                    help='ID dataset root (default: from --id).')
parser.add_argument('--path_to_cache', default=None,
                    help='Cache root (default: from --id).')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--seed', type=int, default=99)
parser.add_argument('--val_dir', type=str, default=None,
                    help='Override the ImageNet val directory (e.g. for test set evaluation)')
parser.add_argument('--train_dir', type=str, default=None,
                    help='Override the ImageNet train directory (e.g. for ImageNet-LT)')
parser.add_argument('--val_tuned', action='store_true',
                    help='Tune hyperparameters on OpenOOD val_imagenet (5k) vs val_openimage_o '
                         'and test on the other 45k ID val images (scores_*valtuned/). '
                         'Default: fixed hyperparameters, all 50k ID val images.')
parser.add_argument('--n_bootstrap_seeds', type=int, default=3,
                    help='Number of RNG seeds for bootstrap CI (paper requires ≥ 3)')


def _xmaha_stream():
    """XMAHA_STREAM=1: XMaha_ln without cache_*_inter feature files (xmaha_stream.py)."""
    return os.environ.get('XMAHA_STREAM', '0') == '1'


def _run_model_pipeline(model, current_dataset, args, task, methods):
    """Set up task, extract features, and evaluate methods for a single model/dataset."""
    task.setup(current_dataset, model,
               ood_dataset_paths_prefix=args.dataset_paths_prefix,
               clip_model=False,
               val_dir_override=args.val_dir,
               train_dir_override=args.train_dir)
    print('Task is set up.')
    pending_methods = task.pending_methods(model.model_name, methods)
    if not pending_methods:
        print(
            f'All requested methods already evaluated for '
            f'id={task.id_dataset_name}, ood={task.dataset_out.__name__}, model={model.model_name}.'
        )
        return
    # Streamed XMaha_ln only needs the train labels (and train_acc for the metrics
    # record), not the ~10 GB of cached train features/logits.
    light = {'XMaha_ln'} if _xmaha_stream() else set()
    need_train_outputs = any([method_uses_train(m) for m in pending_methods if m not in light])
    task.get_features_and_logits(model, ood=True, train=need_train_outputs,
                                 overwrite=args.overwrite_model_outputs)
    if not need_train_outputs and light & set(pending_methods):
        task.load_train_labels_and_acc(model)
    streamed = {'XMaha_ln'} if _xmaha_stream() else set()
    if any(m.startswith('MM_plus_plus') or (m.startswith('XMaha') and m not in streamed)
           for m in pending_methods):
        task.get_intermediate_features(model, ood=True, train=True,
                                       overwrite=args.overwrite_model_outputs)
    if task.val_tuned:
        task.get_openood_tune_split(model, overwrite=args.overwrite_model_outputs)
    if PATCH_METHODS & set(pending_methods):
        try:
            task.get_patch_features(model, train=True, overwrite=args.overwrite_model_outputs)
        except NotImplementedError as e:   # CNNs: no token sequence to pool
            print(f'[PatchMaha] skipped for {model.model_name}: {e}')
            pending_methods = [m for m in pending_methods if m not in PATCH_METHODS]
    OOD_classes = task.dataset_out.classes
    task.evaluate(model, OOD_classes=OOD_classes, methods=pending_methods,
                  n_bootstrap_seeds=args.n_bootstrap_seeds)
    print(f'# ood classes: {len(OOD_classes)}')


def _run_model_with_oom_retry(model, current_dataset, args, task, methods):
    """Run the per-model pipeline; on CUDA OOM, halve batch_size and retry."""
    while True:
        try:
            _run_model_pipeline(model, current_dataset, args, task, methods)
            return
        except Exception as e:
            if is_cuda_oom(e) and halve_batch_size(
                model, f'model={model.model_name} ood={current_dataset}'
            ):
                continue
            print(f'[ERROR] Failed on model={model.model_name} ood={current_dataset}: {e}')
            traceback.print_exc()
            return


def main():
    args = parser.parse_args()
    set_seed(args.seed)
    torch.hub.set_dir(args.path_to_weights)
    task = OODScore(path_to_cache=args.path_to_cache, path_to_imagenet=args.path_to_imagenet,
                    id_set=args.id, val_tuned=args.val_tuned)
    print(f'ID set: {task.id_dataset_name} | data: {task.path_to_imagenet} | '
          f'cache: {task.path_to_cache} | ID test: {task.test_dir} '
          f'({"OpenOOD test_imagenet 45k, val-tuned" if task.val_tuned else "all images, fixed hyperparameters"}) | '
          f'metrics: {task.metrics_json_path}')
    # --method accepts 'all', a single name, or a comma-separated list. A list
    # keeps one process for several methods so the ID train features are loaded
    # once instead of once per method.
    methods = (task.methods if args.method == 'all'
               else [m.strip() for m in args.method.split(',') if m.strip()])
    if not task.val_tuned:
        if args.method != 'all' and TUNED_ONLY & set(methods):
            raise SystemExit(f'{sorted(TUNED_ONLY & set(methods))} need --val_tuned.')
        methods = [m for m in methods if m not in TUNED_ONLY]
    if args.model_name=='all':
        model_names=list(timm_models.keys())
    else:
        model_names = [args.model_name]
    ood_datasets=['./data/ssb_hard.csv', './data/places.csv', './data/texture.csv', './data/openimages_o.csv', './data/inaturalist.csv'] if args.dataset=='openood-datasets' else [args.dataset]
    ood_datasets=['NINCO', 'NINCO_OOD_unit_tests', 'NINCO_popular_datasets_subsamples'] if args.dataset=='ninco-datasets' else ood_datasets
    for method in methods:
        _ = method_uses_train(method)  # raises KeyError if a method is not available
    for ood_dataset_name in ood_datasets:
        current_dataset = ood_dataset_name
        for model_name in model_names:
            if model_name in timm_models.keys():
                model = timm.create_model(**timm_models[model_name]['config']).cuda().eval()
            elif model_name in utils.DINOV3_HUB_ENTRYPOINTS:
                model = utils.create_dinov3_model(model_name, num_classes=1000).cuda().eval()
            else:
                raise NotImplementedError(
                    '{} is not implemented. Please add it to the model-dictionary.'.format(model_name))
            model.model_name = model_name
            model.batch_size = args.batch_size
            model.project_features = False
            print('Created model {}.'.format(model.model_name))
            _run_model_with_oom_retry(model, current_dataset, args, task, methods)


if __name__ == "__main__":
    with torch.no_grad():
        main()
