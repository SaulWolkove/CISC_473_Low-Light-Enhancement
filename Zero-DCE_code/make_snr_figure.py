"""Makes the SNR map figure: SNR-Aware's map and ours, next to a reference map.

Two LOL training images (which have a reference) and one SICE training image (which
doesn't). The low-light inputs are brightened so they can be seen.

    python make_snr_figure.py
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from snr import box_filter, luminance, snr_map
from validate_snr import load, tone_match


def reference_snr(x, y):
	"""Reference SNR map from a low/normal pair, processed the same way as ours."""
	lg = luminance(x)[0, 0].numpy()
	clean = tone_match(luminance(y)[0, 0].numpy(), lg)
	noise = box_filter(torch.from_numpy(np.abs(lg - clean))[None, None].float(), 5)[0, 0].numpy()
	s = np.log1p(clean / (noise + 1e-4))
	return np.clip(s / (np.quantile(s, 0.99) + 1e-4), 0, 1)


def show_low(x):
	a = x[0].permute(1, 2, 0).numpy()
	return np.clip(a / (np.quantile(a, 0.99) + 1e-6), 0, 1)


def main(config):
	rows = [(os.path.join(config.lol_dir, 'low', n), os.path.join(config.lol_dir, 'high', n)) for n in config.lol_images]
	rows.append((os.path.join(config.sice_dir, config.sice_image), None))
	titles = ['Low-light input (brightened)', 'Reference SNR', 'SNR-Aware (as published)', 'Ours: guided + smoothing + log + floor']

	fig, axes = plt.subplots(len(rows), 4, figsize=(13, 2.6 * len(rows)))
	for r, (lp, hp) in enumerate(rows):
		x = load(lp)
		with torch.no_grad():
			panels = [
				show_low(x),
				reference_snr(x, load(hp)) if hp else None,
				snr_map(x, 'snraware', 'max', noise_k=1)[0, 0].numpy(),
				snr_map(x, 'guided', 'log', noise_k=5, noise_floor=1/255)[0, 0].numpy(),
			]
		for c, p in enumerate(panels):
			ax = axes[r, c]
			ax.set_xticks([]); ax.set_yticks([])
			if p is None:
				ax.text(0.5, 0.5, 'no reference\n(SICE training image)', ha='center', va='center', fontsize=9)
				ax.set_facecolor('#eeeeee')
			elif p.ndim == 3:
				ax.imshow(p)
			else:
				ax.imshow(p, cmap='magma', vmin=0, vmax=1)
			if r == 0:
				ax.set_title(titles[c], fontsize=9)
		axes[r, 0].set_ylabel(('LOL ' if hp else 'SICE ') + os.path.basename(lp).split('.')[0], fontsize=9)
	plt.tight_layout()
	os.makedirs(config.out_dir, exist_ok=True)
	plt.savefig(os.path.join(config.out_dir, 'snr_maps.pdf'), bbox_inches='tight')
	plt.savefig(os.path.join(config.out_dir, 'snr_maps.png'), dpi=150, bbox_inches='tight')


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--lol_dir', type=str, default='data/LOL/our485')
	parser.add_argument('--lol_images', nargs='+', default=['2.png', '100.png'])
	parser.add_argument('--sice_dir', type=str, default='data/train_data')
	parser.add_argument('--sice_image', type=str, default='10.jpg')
	parser.add_argument('--out_dir', type=str, default='figures')
	config = parser.parse_args()
	main(config)
