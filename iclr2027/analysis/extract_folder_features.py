"""
Extract per-layer CLS features (all blocks + final norm) for an image folder, using the
same timm model / test transform / hooks as utils.extract_intermediate_features.
Output layout matches the repo cache: <out>/layer_<name>_features_0.npy + layer_names.json.
Usage: python extract_folder_features.py <model> <image_root> <out_dir>
"""
import json
import os
import sys

import numpy as np
import timm
import torch
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from torchvision.datasets.folder import default_loader

model_name, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
model = timm.create_model(model_name, pretrained=True).cuda().eval()
tf = create_transform(**resolve_data_config({}, model=model, use_test_size=True))
files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs)
layers = [(f'block_{i:02d}', b) for i, b in enumerate(model.blocks)] + [('norm', model.norm)]
cap = {n: [] for n, _ in layers}
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: cap[n].append(o[:, 0].float().cpu().numpy()))
         for n, m in layers]


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(files)

    def __getitem__(self, i):
        return tf(default_loader(files[i]))


dl = torch.utils.data.DataLoader(DS(), batch_size=128, num_workers=8)
with torch.no_grad():
    for x in dl:
        model(x.cuda())
for n, _ in layers:
    np.save(os.path.join(out, f'layer_{n}_features_0.npy'), np.concatenate(cap[n]))
json.dump([n for n, _ in layers], open(os.path.join(out, 'layer_names.json'), 'w'))
print('done', len(files), 'images ->', out)
