"""Compares Zero-DCE++ with Zero-DCE and our SNR models on LOL (3 seeds each, epoch 99).

Uses the same images, metrics and statistics as eval_ablation.py, and compares every model
image by image with both our retrained Zero-DCE and our retrained Zero-DCE++.

Zero-DCE++ estimates its curves on a 12x smaller copy of the input, so the image size must
be a multiple of 12. The authors' test script crops the image (LOL 600x400 -> 600x396).
We pad it instead (reflect, to 600x408) and crop the output back to 600x400, so every model
is scored on exactly the same pixels.

    python eval_zerodce_pp.py --out_dir results/zero_dce_pp
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
import model_pp
from eval_ablation import HIGHER_BETTER, METRICS, POST, SEEDS, load_split
from eval_snr_variants import abs_noise, get_device
from snr import luminance
from snr_fusion import fuse

# name: (network, checkpoint pattern, seeds). Single models use seeds = [None].
MODELS = {
	'zero_dce': ('dce', 'snapshots_seed{seed}/Epoch99.pth', SEEDS),
	'zero_dce_released': ('dce', 'snapshots/Epoch99.pth', [None]),
	'zero_dce_pp': ('pp', 'snapshots_pp/seed{seed}/Epoch99.pth', SEEDS),
	'zero_dce_pp_released': ('pp', 'snapshots_pp/released/Epoch99.pth', [None]),
	'snr_loss': ('dce', 'snapshots_ablation/snr_tv_s{seed}/Epoch99.pth', SEEDS),
	'snr_loss_denoise': ('dce', 'snapshots_ablation/snr_tv_s{seed}/Epoch99.pth@abs4', SEEDS),
}
# Zero-DCE with seed 7 was trained for the ablation (seeds 42 and 123 are the reproduction models).
SEED_PATH = {('zero_dce', 7): 'snapshots_ablation/orig_s7/Epoch99.pth'}
REFERENCES = ['zero_dce', 'zero_dce_pp']
PP_SCALE = 12


def load_net(kind, path, device):
	net = model.enhance_net_nopool() if kind == 'dce' else model_pp.enhance_net_nopool(PP_SCALE)
	net.load_state_dict(torch.load(path, map_location=device))
	return net.to(device).eval()


def enhance(net, kind, x):
	if kind == 'dce':
		return net(x)[1]
	h, w = x.shape[2:]
	ph, pw = -h % PP_SCALE, -w % PP_SCALE
	y, _ = net(F.pad(x, (0, pw, 0, ph), mode='reflect'))
	return y[:, :, :h, :w]


def evaluate(kind, path, images, device, lpips_fn, niqe_fn):
	path, _, post = path.partition('@')
	net = load_net(kind, path, device)
	res = {k: [] for k in METRICS}
	with torch.no_grad():
		for x, gt, noisy in images:
			y = enhance(net, kind, x.to(device)).clamp(0, 1).cpu()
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


def paired(runs, ref_runs):
	"""Per-image difference of the seed-averaged scores, with a Wilcoxon test."""
	out = {}
	for m in METRICS:
		a = np.nanmean([r[m] for r in runs.values()], axis=0)
		b = np.nanmean([r[m] for r in ref_runs.values()], axis=0)
		d = (a - b)[~np.isnan(a - b)]
		entry = {'mean_diff': float(d.mean())}
		if m in HIGHER_BETTER and len(d) >= 5 and np.any(d != 0):
			entry['p_wilcoxon'] = float(wilcoxon(d).pvalue)
			entry['share_better'] = float(np.mean(d > 0) if HIGHER_BETTER[m] else np.mean(d < 0))
		out[m] = entry
	return out


def main(config):
	import lpips
	import pyiqa
	device = get_device()
	lpips_fn = lpips.LPIPS(net='alex', verbose=False)
	niqe_fn = pyiqa.create_metric('niqe', device='cpu')
	splits = {'test_eval15': load_split(config.test_dir, 1), 'val_our485': load_split(config.val_dir, config.val_stride)}

	report, used = {}, {}
	for split, images in splits.items():
		per = {}  # model -> seed -> metric -> per-image scores
		for name, (kind, pattern, seeds) in MODELS.items():
			for s in seeds:
				path = SEED_PATH.get((name, s), pattern.format(seed=s))
				if path not in used.setdefault(name, []):
					used[name].append(path)
				per.setdefault(name, {})[s] = evaluate(kind, path, images, device, lpips_fn, niqe_fn)
				print(f'{split} {name} seed {s}: PSNR {per[name][s]["psnr"].mean():.2f}  SSIM {per[name][s]["ssim"].mean():.3f}', flush=True)

		summary = {}
		for name, runs in per.items():
			row = {'seeds': [s for s in runs if s is not None]}
			for m in METRICS:
				means = [np.nanmean(r[m]) for r in runs.values()]
				row[m] = {'mean': float(np.mean(means)), 'std': float(np.std(means, ddof=1)) if len(means) > 1 else None}
			for ref in REFERENCES:
				if ref != name:
					row['vs_' + ref] = paired(runs, per[ref])
			summary[name] = row
		report[split] = summary

		print(f'\n=== {split} ({len(images)} images) ===')
		print(f"{'model':22s} " + ' '.join(f'{m:>15s}' for m in METRICS))
		for name, row in summary.items():
			cells = [f"{row[m]['mean']:7.3f}±{row[m]['std']:.3f}" if row[m]['std'] is not None else f"{row[m]['mean']:7.3f}      "
			         for m in METRICS]
			print(f'{name:22s} ' + ' '.join(f'{c:>15s}' for c in cells))
		for ref in REFERENCES:
			print(f'Paired vs {ref} (diff, Wilcoxon p, share of images better):')
			for name, row in summary.items():
				if 'vs_' + ref not in row:
					continue
				parts = []
				for m in ['psnr', 'ssim', 'lpips', 'niqe', 'noise_noisy']:
					e = row['vs_' + ref][m]
					parts.append(f"{m} {e['mean_diff']:+.3f}" + (f" (p={e['p_wilcoxon']:.3f}, {100 * e['share_better']:.0f}%)" if 'p_wilcoxon' in e else ''))
				print(f'  {name:22s} ' + ' | '.join(parts))

	os.makedirs(config.out_dir, exist_ok=True)
	with open(os.path.join(config.out_dir, 'zero_dce_pp.json'), 'w') as f:
		json.dump({'seeds': SEEDS, 'models': used, 'pp_scale_factor': PP_SCALE, 'results': report}, f, indent=2)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--test_dir', type=str, default='data/LOL/eval15')
	parser.add_argument('--val_dir', type=str, default='data/LOL/our485')
	parser.add_argument('--val_stride', type=int, default=5)
	parser.add_argument('--out_dir', type=str, default='results/zero_dce_pp')
	config = parser.parse_args()
	main(config)
