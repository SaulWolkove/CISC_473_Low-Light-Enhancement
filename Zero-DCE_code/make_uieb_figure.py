"""Makes the UIEB figure: input, original, control (E = 0.65), SNR smoothness and reference.

By default it picks three images: a darker one, a middle one and a brighter one.

    python make_uieb_figure.py
    python make_uieb_figure.py --images 10139.png 100_img_.png
"""
import argparse
import os
from glob import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import model
from eval_snr_variants import get_device
from eval_uieb import load_img, to_t

MODELS = [('Original Zero-DCE', 'snapshots_seed42/Epoch99.pth'),
          ('Control (E = 0.65)', 'snapshots_ablation/orig_E0.65_s42/Epoch99.pth'),
          ('SNR smoothness', 'snapshots_ablation/snr_tv_s42/Epoch99.pth')]


def main(config):
	device = get_device()
	raw = os.path.join(config.uieb_dir, 'raw-890')
	if config.images:
		names = config.images
	else:
		files = sorted(glob(os.path.join(raw, '*')))
		b = np.array([load_img(f, 160).mean() for f in files])
		names = [os.path.basename(files[np.argsort(b)[int(q * (len(b) - 1))]]) for q in (0.25, 0.5, 0.75)]
	nets = []
	for _, p in MODELS:
		n = model.enhance_net_nopool().to(device).eval()
		n.load_state_dict(torch.load(p, map_location=device))
		nets.append(n)

	fig, axes = plt.subplots(len(names), len(MODELS) + 2, figsize=(3.0 * (len(MODELS) + 2), 2.4 * len(names)))
	for r, name in enumerate(names):
		xa = load_img(os.path.join(raw, name), config.max_side)
		ref = load_img(os.path.join(config.uieb_dir, 'reference-890', name), config.max_side)
		panels = [('Underwater input', xa)]
		with torch.no_grad():
			for (label, _), n in zip(MODELS, nets):
				_, y, _ = n(to_t(xa).to(device))
				panels.append((label, (y.clamp(0, 1).cpu()[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)))
		panels.append(('Reference', ref))
		for c, (label, img) in enumerate(panels):
			ax = axes[r, c]
			ax.imshow(img)
			ax.set_xticks([]); ax.set_yticks([])
			ax.set_xlabel(f'brightness {img.mean():.0f}', fontsize=8)
			if r == 0:
				ax.set_title(label, fontsize=9)
	plt.tight_layout()
	os.makedirs(config.out_dir, exist_ok=True)
	for ext, kw in (('png', {'dpi': 150}), ('pdf', {})):
		plt.savefig(os.path.join(config.out_dir, f'uieb_transfer.{ext}'), bbox_inches='tight', **kw)
	print('images:', names)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--uieb_dir', type=str, default='data/UIEB')
	parser.add_argument('--images', nargs='*')
	parser.add_argument('--max_side', type=int, default=640)
	parser.add_argument('--out_dir', type=str, default='figures')
	main(parser.parse_args())
