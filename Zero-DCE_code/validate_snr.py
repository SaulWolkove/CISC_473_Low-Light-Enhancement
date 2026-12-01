"""Checks how well each SNR estimator finds the real noise in LOL images (485 training pairs).

For each pair, the normal-light photo is brightness-matched to the low-light one and the
difference is treated as the real noise. The noise each estimator finds in the low-light
photo alone is compared with it in 8x8 blocks: agreement (Spearman correlation), edge_bias
(1 means edges are not counted as noise) and the spread of the 0-1 SNR values.

    python validate_snr.py --lol_dir data/LOL/our485 --out_dir results/snr_validation
"""
import argparse
import csv
import json
import os
from glob import glob

import numpy as np
import torch
from PIL import Image

from snr import estimate_noise, luminance, snr_map, box_filter

BLOCK = 8
METHODS = ['snraware', 'guided', 'edgeaware']
NOISE_K = [1, 5]
NORMS = ['max', 'p99', 'log']


def load(path):
	a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
	return torch.from_numpy(a).permute(2, 0, 1)[None]


def tone_match(src, dst, bins=64):
	"""Maps the brightness of src onto dst with a curve that only goes up."""
	s, d = src.ravel(), dst.ravel()
	edges = np.unique(np.quantile(s, np.linspace(0, 1, bins + 1)))
	idx = np.clip(np.searchsorted(edges, s, side='right') - 1, 0, len(edges) - 2)
	centres = np.array([s[idx == i].mean() for i in range(len(edges) - 1) if np.any(idx == i)])
	means = np.array([d[idx == i].mean() for i in range(len(edges) - 1) if np.any(idx == i)])
	means = np.maximum.accumulate(means)  # keep the curve monotonic
	return np.interp(src, centres, means)


def blocks(a):
	h, w = (a.shape[0] // BLOCK) * BLOCK, (a.shape[1] // BLOCK) * BLOCK
	return a[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3)).ravel()


def spearman(a, b):
	if len(a) < 3:
		return np.nan
	ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
	return float(np.corrcoef(ra, rb)[0, 1])


def gradient(a):
	gy, gx = np.gradient(a)
	return np.hypot(gx, gy)


def main(config):
	low_paths = sorted(glob(os.path.join(config.lol_dir, 'low', '*.png')))
	if config.limit:
		low_paths = low_paths[:config.limit]
	configs = [(m, k) for m in METHODS for k in NOISE_K]
	noise_stats = {c: {'rho_all': [], 'rho_flat': [], 'rho_edge': [], 'edge_bias': []} for c in configs}
	snr_stats = {(m, k, n): {'rho_snr': [], 'frac_lt_0.1': [], 'frac_gt_0.9': [], 'mean': []}
	             for m, k in configs for n in NORMS}

	for i, lp in enumerate(low_paths):
		x = load(lp)
		y = load(os.path.join(config.lol_dir, 'high', os.path.basename(lp)))
		lg = luminance(x)[0, 0].numpy()
		hg = luminance(y)[0, 0].numpy()
		clean = tone_match(hg, lg)
		real_noise = np.abs(lg - clean)

		rn_b = blocks(real_noise)
		ref_snr_b = blocks(clean) / (rn_b + 1e-4)
		g_b = blocks(gradient(hg))
		flat = g_b <= np.quantile(g_b, 0.5)
		edge = g_b >= np.quantile(g_b, 0.8)

		with torch.no_grad():
			for (m, k) in configs:
				_, noise = estimate_noise(x, m)
				if k > 1:
					noise = box_filter(noise, k)
				en_b = blocks(noise[0, 0].numpy())
				s = noise_stats[(m, k)]
				s['rho_all'].append(spearman(en_b, rn_b))
				s['rho_flat'].append(spearman(en_b[flat], rn_b[flat]))
				s['rho_edge'].append(spearman(en_b[edge], rn_b[edge]))
				r_edge = en_b[edge].mean() / (rn_b[edge].mean() + 1e-8)
				r_flat = en_b[flat].mean() / (rn_b[flat].mean() + 1e-8)
				s['edge_bias'].append(r_edge / (r_flat + 1e-8))
				for n in NORMS:
					sm = snr_map(x, m, n, noise_k=k)[0, 0].numpy()
					t = snr_stats[(m, k, n)]
					t['rho_snr'].append(spearman(blocks(sm), ref_snr_b))
					t['frac_lt_0.1'].append(float((sm < 0.1).mean()))
					t['frac_gt_0.9'].append(float((sm > 0.9).mean()))
					t['mean'].append(float(sm.mean()))
		if (i + 1) % 50 == 0:
			print(f'{i + 1}/{len(low_paths)} images')

	os.makedirs(config.out_dir, exist_ok=True)
	noise_rows = [{'method': m, 'noise_k': k, **{key: float(np.nanmean(v)) for key, v in noise_stats[(m, k)].items()}}
	              for (m, k) in configs]
	snr_rows = [{'method': m, 'noise_k': k, 'norm': n, **{key: float(np.nanmean(v)) for key, v in snr_stats[(m, k, n)].items()}}
	            for (m, k, n) in snr_stats]
	for name, rows in [('noise_accuracy.csv', noise_rows), ('snr_map_usability.csv', snr_rows)]:
		with open(os.path.join(config.out_dir, name), 'w', newline='') as f:
			writer = csv.DictWriter(f, fieldnames=rows[0].keys())
			writer.writeheader()
			writer.writerows(rows)
	with open(os.path.join(config.out_dir, 'summary.json'), 'w') as f:
		json.dump({'n_images': len(low_paths), 'noise_accuracy': noise_rows, 'snr_map_usability': snr_rows}, f, indent=2)

	print('\nNoise estimate vs real noise (higher rho better; edge_bias closer to 1 better)')
	for r in noise_rows:
		print(f"  {r['method']:10s} noise_k={r['noise_k']}  rho_all {r['rho_all']:.3f}  rho_flat {r['rho_flat']:.3f}  "
		      f"rho_edge {r['rho_edge']:.3f}  edge_bias {r['edge_bias']:.2f}")
	print('\nSNR map vs reference SNR, and value spread')
	for r in snr_rows:
		print(f"  {r['method']:10s} k={r['noise_k']} {r['norm']:4s}  rho_snr {r['rho_snr']:.3f}  mean {r['mean']:.3f}  "
		      f"<0.1 {r['frac_lt_0.1']:.2f}  >0.9 {r['frac_gt_0.9']:.2f}")


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--lol_dir', type=str, default='data/LOL/our485')
	parser.add_argument('--out_dir', type=str, default='results/snr_validation')
	parser.add_argument('--limit', type=int, default=0, help='use only the first N images (0 = all)')
	config = parser.parse_args()
	main(config)
