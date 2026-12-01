"""Evaluates the ablation models on LOL (3 seeds each, epoch 99).

Scores each model on the LOL test set and on 97 held-out training pairs (PSNR, SSIM,
LPIPS, NIQE, brightness and visible noise), averages over the seeds, and compares each
model with the original image by image (Wilcoxon signed-rank test, share of images better).

The default models are the ones from ablation_runs.sh. Add others with --variant name=path,
with {seed} where the seed goes. Add '@abs4' (SNR-guided denoising) or '@uniform'
(denoising everywhere) to the end of a path to denoise the model's output:

    python eval_ablation.py --out_dir results/ablation --variant 'snr_all_bm=snapshots_ablation/snr_all_bm_s{seed}/Epoch99.pth'
"""
import argparse
import json
import os
from glob import glob

import numpy as np
import torch
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
from eval_snr_variants import abs_noise, get_device
from snr import luminance, snr_map
from validate_snr import load

SEEDS = [42, 123, 7]
DEFAULT_VARIANTS = {
	'orig': 'snapshots_ablation/orig_s{seed}/Epoch99.pth',
	'orig_E0.65': 'snapshots_ablation/orig_E0.65_s{seed}/Epoch99.pth',
	'snr_tv': 'snapshots_ablation/snr_tv_s{seed}/Epoch99.pth',
	'snr_exp': 'snapshots_ablation/snr_exp_s{seed}/Epoch99.pth',
	'snr_mag': 'snapshots_ablation/snr_mag_s{seed}/Epoch99.pth',
	'snr_all': 'snapshots_ablation/snr_all_s{seed}/Epoch99.pth',
}
# seeds 42 and 123 of the original come from our reproduction (see ablation_runs.sh)
ORIG_OVERRIDE = {42: 'snapshots_seed42/Epoch99.pth', 123: 'snapshots_seed123/Epoch99.pth'}
METRICS = ['psnr', 'ssim', 'lpips', 'niqe', 'bright', 'noise_noisy']
HIGHER_BETTER = {'psnr': True, 'ssim': True, 'lpips': False, 'niqe': False, 'noise_noisy': False}


# denoising settings (snr_fusion.py), picked with '@name' at the end of a model path
POST = {'abs4': dict(eps_y=4e-3, r_c=3, strength=4, absolute=True),   # SNR-guided denoising
        'uniform': dict(eps_y=4e-3, r_c=3, uniform=True)}             # denoising everywhere, for comparison


def ckpt_path(variant, pattern, seed):
	base, _, post = pattern.partition('@')
	if base == DEFAULT_VARIANTS['orig'] and seed in ORIG_OVERRIDE:
		path = ORIG_OVERRIDE[seed]
	else:
		path = base.format(seed=seed)
	return path + ('@' + post if post else '')


def evaluate(path, images, device, lpips_fn, niqe_fn):
	from snr_fusion import fuse
	path, _, post = path.partition('@')
	net = model.enhance_net_nopool().to(device).eval()
	net.load_state_dict(torch.load(path, map_location=device))
	res = {k: [] for k in METRICS}
	with torch.no_grad():
		for x, gt, noisy in images:
			_, y, _ = net(x.to(device))
			y = y.clamp(0, 1).cpu()
			if post:
				y = fuse(y, x, **POST[post])
			out = (y[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
			out_t = torch.from_numpy(out / 255.0).float().permute(2, 0, 1)[None]
			gt_t = torch.from_numpy(gt / 255.0).float().permute(2, 0, 1)[None]
			res['psnr'].append(peak_signal_noise_ratio(gt, out, data_range=255))
			res['ssim'].append(structural_similarity(gt, out, data_range=255, channel_axis=2))
			res['lpips'].append(lpips_fn(out_t * 2 - 1, gt_t * 2 - 1).item())
			res['niqe'].append(niqe_fn(out_t).item())
			res['bright'].append(float(luminance(y).mean() * 255))
			res['noise_noisy'].append(float(abs_noise(y)[noisy].mean()) if noisy.any() else np.nan)
	return {k: np.array(v) for k, v in res.items()}


def load_split(lol_dir, stride):
	images = []
	for p in sorted(glob(os.path.join(lol_dir, 'low', '*.png')))[::stride]:
		x = load(p)
		gt = (load(p.replace('/low/', '/high/'))[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
		noisy = (1 - snr_map(x, 'guided', 'log', noise_k=5, noise_floor=1 / 255))[0, 0].numpy() > 0.5
		images.append((x, gt, noisy))
	return images


def main(config):
	import lpips
	import pyiqa
	device = get_device()
	lpips_fn = lpips.LPIPS(net='alex', verbose=False)
	niqe_fn = pyiqa.create_metric('niqe', device='cpu')
	variants = dict(DEFAULT_VARIANTS)
	for v in config.variant or []:
		k, p = v.split('=', 1)
		variants[k] = p
	splits = {'test_eval15': load_split(config.test_dir, 1), 'val_our485': load_split(config.val_dir, config.val_stride)}

	report = {}
	for split, images in splits.items():
		per = {}  # per[variant][seed][metric] = per-image scores
		for v, pattern in variants.items():
			for s in SEEDS:
				path = ckpt_path(v, pattern, s)
				if not os.path.exists(path.partition('@')[0]):
					print(f'  missing {v} seed {s}: {path}')
					continue
				per.setdefault(v, {})[s] = evaluate(path, images, device, lpips_fn, niqe_fn)
		summary = {}
		for v, seeds in per.items():
			row = {'seeds': sorted(seeds)}
			for m in METRICS:
				means = [np.nanmean(seeds[s][m]) for s in seeds]
				row[m] = {'mean': float(np.mean(means)), 'std': float(np.std(means, ddof=1)) if len(means) > 1 else None}
			if v != 'orig' and 'orig' in per:
				common = sorted(set(seeds) & set(per['orig']))
				row['vs_orig'] = {'seeds': common}
				for m in METRICS:
					d = np.nanmean([seeds[s][m] - per['orig'][s][m] for s in common], axis=0)
					d = d[~np.isnan(d)]
					entry = {'mean_diff': float(d.mean())}
					if m in HIGHER_BETTER and len(d) >= 5 and np.any(d != 0):
						entry['p_wilcoxon'] = float(wilcoxon(d).pvalue)
						entry['share_better'] = float(np.mean(d > 0) if HIGHER_BETTER[m] else np.mean(d < 0))
					row['vs_orig'][m] = entry
			summary[v] = row
		report[split] = summary

		print(f'\n=== {split} ({len(images)} images) ===')
		print(f"{'variant':11s} {'seeds':>5s} " + ' '.join(f'{m:>15s}' for m in METRICS))
		for v, row in summary.items():
			cells = []
			for m in METRICS:
				sd = row[m]['std']
				cells.append(f"{row[m]['mean']:7.3f}±{sd:.3f}" if sd is not None else f"{row[m]['mean']:7.3f}      ")
			print(f"{v:11s} {len(row['seeds']):5d} " + ' '.join(f'{c:>15s}' for c in cells))
		print('Paired vs original (diff, Wilcoxon p, share of images better):')
		for v, row in summary.items():
			if 'vs_orig' not in row:
				continue
			parts = []
			for m in ['psnr', 'ssim', 'lpips', 'niqe', 'noise_noisy']:
				e = row['vs_orig'][m]
				parts.append(f"{m} {e['mean_diff']:+.3f}" + (f" (p={e['p_wilcoxon']:.3f}, {100 * e['share_better']:.0f}%)" if 'p_wilcoxon' in e else ''))
			print(f'  {v:11s} ' + ' | '.join(parts))

	os.makedirs(config.out_dir, exist_ok=True)
	with open(os.path.join(config.out_dir, 'ablation.json'), 'w') as f:
		json.dump({'seeds': SEEDS, 'variants': {v: [ckpt_path(v, p, s) for s in SEEDS] for v, p in variants.items()},
		           'results': report}, f, indent=2)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--variant', action='append', help='name=path pattern with {seed} (adds or overrides)')
	parser.add_argument('--test_dir', type=str, default='data/LOL/eval15')
	parser.add_argument('--val_dir', type=str, default='data/LOL/our485')
	parser.add_argument('--val_stride', type=int, default=5)
	parser.add_argument('--out_dir', type=str, default='results/ablation')
	config = parser.parse_args()
	main(config)
