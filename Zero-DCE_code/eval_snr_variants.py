"""Quick evaluation used while tuning the SNR losses.

Scores each checkpoint on held-out LOL training pairs (not the test images): PSNR, SSIM,
brightness, and visible noise in the regions the input's SNR map marks as noisy. Darker
images always have less visible noise, so compare models at similar brightness
(tune_report.py does this). The out_snr columns are an older measure, kept in the output.

    python eval_snr_variants.py --ckpt baseline=snapshots_seed42/Epoch99.pth --ckpt snr=path/Epoch99.pth
"""
import argparse
import csv
import json
import os
from glob import glob

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
from snr import box_filter, estimate_noise, luminance, snr_map
from validate_snr import load


def get_device():
	if torch.cuda.is_available():
		return torch.device('cuda')
	if torch.backends.mps.is_available():
		return torch.device('mps')
	return torch.device('cpu')


def local_snr(x, floor=1e-4):
	# bring every image to the same brightness first, otherwise the guided filter
	# treats bright and dark images differently
	x = x * (0.4 / (luminance(x).mean() + 1e-8))
	den, noise = estimate_noise(x, 'guided')
	return (den / (box_filter(noise, 5) + floor))[0, 0].numpy()


def abs_noise(x):
	"""Noise level at each pixel in 0-255 units. It goes up and down exactly with brightness."""
	_, noise = estimate_noise(x, 'snraware')
	return box_filter(noise, 5)[0, 0].numpy() * 255


def main(config):
	device = get_device()
	paths = sorted(glob(os.path.join(config.lol_dir, 'low', '*.png')))[::config.stride]
	ckpts = [c.split('=', 1) for c in config.ckpt]
	rows = []
	for name, path in ckpts:
		net = model.enhance_net_nopool().to(device).eval()
		net.load_state_dict(torch.load(path, map_location=device))
		m = {k: [] for k in ['psnr', 'ssim', 'bright_all', 'bright_noisy', 'out_snr_noisy', 'out_snr_all', 'noise_noisy', 'noise_all']}
		with torch.no_grad():
			for p in paths:
				x = load(p)
				gt = (load(p.replace('/low/', '/high/'))[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
				_, y, _ = net(x.to(device))
				y = y.clamp(0, 1).cpu()
				out = (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
				noisy = (1 - snr_map(x, 'guided', 'log', noise_k=5, noise_floor=1 / 255))[0, 0].numpy() > 0.5
				lum = luminance(y)[0, 0].numpy() * 255
				osnr = local_snr(y)
				anoise = abs_noise(y)
				m['psnr'].append(peak_signal_noise_ratio(gt, out, data_range=255))
				m['ssim'].append(structural_similarity(gt, out, data_range=255, channel_axis=2))
				m['bright_all'].append(lum.mean())
				m['out_snr_all'].append(np.median(osnr))
				m['noise_all'].append(anoise.mean())
				if noisy.any():
					m['bright_noisy'].append(lum[noisy].mean())
					m['out_snr_noisy'].append(np.median(osnr[noisy]))
					m['noise_noisy'].append(anoise[noisy].mean())
		row = {'model': name, 'n_images': len(paths), **{k: float(np.mean(v)) for k, v in m.items()}}
		rows.append(row)
		print(f"{name:12s} PSNR {row['psnr']:.2f}  SSIM {row['ssim']:.3f}  bright {row['bright_all']:.1f}  "
		      f"bright_noisy {row['bright_noisy']:.1f}  noise_noisy {row['noise_noisy']:.2f}  outSNR_noisy {row['out_snr_noisy']:.2f}")
	if config.out_dir:
		os.makedirs(config.out_dir, exist_ok=True)
		with open(os.path.join(config.out_dir, 'variants.csv'), 'w', newline='') as f:
			writer = csv.DictWriter(f, fieldnames=rows[0].keys())
			writer.writeheader()
			writer.writerows(rows)
		with open(os.path.join(config.out_dir, 'variants.json'), 'w') as f:
			json.dump({'checkpoints': dict(ckpts), 'results': rows}, f, indent=2)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--ckpt', action='append', required=True, help='name=path/to/checkpoint.pth (repeatable)')
	parser.add_argument('--lol_dir', type=str, default='data/LOL/our485')
	parser.add_argument('--stride', type=int, default=10, help='use every Nth image of our485 (10 -> 49 images)')
	parser.add_argument('--out_dir', type=str, default='')
	config = parser.parse_args()
	main(config)
