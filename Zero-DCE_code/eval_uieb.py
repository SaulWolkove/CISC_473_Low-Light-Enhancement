"""Transfer test on UIEB underwater images, without retraining.

Uses the 890 images that have references (all metrics) and the 60 challenging images that
don't (NIQE, brightness and noise only). 'input' is the image with no enhancement. Images
are shrunk until the longer side is at most 640 pixels. The statistics are the same as in
eval_ablation.py.

    python eval_uieb.py --out_dir results/uieb
"""
import argparse
import csv
import json
import os
from glob import glob

import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
from eval_snr_variants import abs_noise, get_device
from eval_ablation import POST
from snr import luminance, snr_map
from snr_fusion import fuse

SEEDS = [42, 123, 7]
VARIANTS = {
	'orig': {42: 'snapshots_seed42/Epoch99.pth', 123: 'snapshots_seed123/Epoch99.pth',
	         7: 'snapshots_ablation/orig_s7/Epoch99.pth'},
	'orig_E0.65': {s: f'snapshots_ablation/orig_E0.65_s{s}/Epoch99.pth' for s in SEEDS},
	'snr_tv': {s: f'snapshots_ablation/snr_tv_s{s}/Epoch99.pth' for s in SEEDS},
	'snr_all_bm': {s: f'snapshots_ablation/snr_all_bm_s{s}/Epoch99.pth' for s in SEEDS},
}
# models with denoising: name: (model it starts from, denoising setting in eval_ablation.POST)
POST_VARIANTS = {'orig_pp': ('orig', 'abs4'), 'snr_tv_pp': ('snr_tv', 'abs4'), 'orig_uniform': ('orig', 'uniform')}
METRICS = ['psnr', 'ssim', 'lpips', 'niqe', 'bright', 'noise_noisy']
HIGHER_BETTER = {'psnr': True, 'ssim': True, 'lpips': False, 'niqe': False, 'noise_noisy': False}


def load_img(path, max_side):
	im = Image.open(path).convert('RGB')
	s = max_side / max(im.size)
	if s < 1:
		im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
	return np.asarray(im)


def to_t(a):
	return torch.from_numpy(a / 255.0).float().permute(2, 0, 1)[None]


def main(config):
	import lpips
	import pyiqa
	device = get_device()
	lpips_fn = lpips.LPIPS(net='alex', verbose=False)
	niqe_fn = pyiqa.create_metric('niqe', device='cpu')
	nets = {}
	for v, paths in VARIANTS.items():
		for s, p in paths.items():
			net = model.enhance_net_nopool().to(device).eval()
			net.load_state_dict(torch.load(p, map_location=device))
			nets[(v, s)] = net

	splits = {'raw890': (os.path.join(config.uieb_dir, 'raw-890'), os.path.join(config.uieb_dir, 'reference-890')),
	          'challenging60': (os.path.join(config.uieb_dir, 'challenging-60'), None)}
	if config.limit:
		print(f'LIMIT: first {config.limit} images per split')
	report, os_rows = {}, []
	for split, (raw_dir, ref_dir) in splits.items():
		files = sorted(glob(os.path.join(raw_dir, '*')))[:config.limit or None]
		# per[variant][seed][metric] = per-image scores
		per = {v: {s: {m: [] for m in METRICS} for s in SEEDS} for v in list(VARIANTS) + list(POST_VARIANTS)}
		per['input'] = {0: {m: [] for m in METRICS}}
		for i, f in enumerate(files):
			name = os.path.basename(f)
			xa = load_img(f, config.max_side)
			x = to_t(xa)
			gt = None
			if ref_dir:
				g = Image.open(os.path.join(ref_dir, name)).convert('RGB').resize((xa.shape[1], xa.shape[0]), Image.LANCZOS)
				gt = np.asarray(g)
			noisy = (1 - snr_map(x, 'guided', 'log', noise_k=5, noise_floor=1 / 255))[0, 0].numpy() > 0.5

			def score(out, slot):
				out_t = to_t(out)
				r = {'niqe': niqe_fn(out_t).item(), 'bright': float(luminance(out_t).mean() * 255),
				     'noise_noisy': float(abs_noise(out_t)[noisy].mean()) if noisy.any() else np.nan}
				if gt is not None:
					r['psnr'] = peak_signal_noise_ratio(gt, out, data_range=255)
					r['ssim'] = structural_similarity(gt, out, data_range=255, channel_axis=2)
					r['lpips'] = lpips_fn(out_t * 2 - 1, to_t(gt) * 2 - 1).item()
				for m in METRICS:
					slot[m].append(r.get(m, np.nan))
				return r

			r = score(xa, per['input'][0])
			os_rows.append({'split': split, 'image': name, 'variant': 'input', 'seed': '', **r})
			with torch.no_grad():
				for (v, s), net in nets.items():
					_, y, _ = net(x.to(device))
					y = y.clamp(0, 1).cpu()
					outs = {v: y}
					for pv, (base, key) in POST_VARIANTS.items():
						if base == v:
							outs[pv] = fuse(y, x, **POST[key])
					for vv, yy in outs.items():
						out = (yy[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
						r = score(out, per[vv][s])
						os_rows.append({'split': split, 'image': name, 'variant': vv, 'seed': s, **r})
			if (i + 1) % 50 == 0:
				print(f'  {split}: {i + 1}/{len(files)}', flush=True)

		summary = {}
		for v, seeds in per.items():
			arr = {s: {m: np.array(seeds[s][m], dtype=float) for m in METRICS} for s in seeds}
			row = {'seeds': sorted(seeds)}
			for m in METRICS:
				means = [np.nanmean(arr[s][m]) if not np.all(np.isnan(arr[s][m])) else np.nan for s in arr]
				row[m] = {'mean': float(np.mean(means)), 'std': float(np.std(means, ddof=1)) if len(means) > 1 else None}
			if v not in ('orig', 'input'):
				row['vs_orig'] = {}
				for m in HIGHER_BETTER:
					with np.errstate(all='ignore'):
						d = np.nanmean([arr[s][m] - np.array(per['orig'][s][m], dtype=float) for s in SEEDS], axis=0)
					d = d[~np.isnan(d)]
					if len(d) < 5:
						continue
					row['vs_orig'][m] = {'mean_diff': float(d.mean()), 'p_wilcoxon': float(wilcoxon(d).pvalue),
					                     'share_better': float(np.mean(d > 0) if HIGHER_BETTER[m] else np.mean(d < 0))}
			summary[v] = row
		report[split] = summary

		print(f'\n=== {split} ({len(files)} images) ===')
		print(f"{'variant':11s} " + ' '.join(f'{m:>15s}' for m in METRICS))
		for v, row in summary.items():
			cells = []
			for m in METRICS:
				mu, sd = row[m]['mean'], row[m]['std']
				cells.append('-' if np.isnan(mu) else (f'{mu:7.3f}±{sd:.3f}' if sd is not None else f'{mu:7.3f}'))
			print(f'{v:11s} ' + ' '.join(f'{c:>15s}' for c in cells))
		print('Paired vs original (diff, Wilcoxon p, share of images better):')
		for v, row in summary.items():
			if 'vs_orig' in row:
				print(f'  {v:11s} ' + ' | '.join(f"{m} {e['mean_diff']:+.3f} (p={e['p_wilcoxon']:.3f}, {100 * e['share_better']:.0f}%)"
				                                 for m, e in row['vs_orig'].items()))

	os.makedirs(config.out_dir, exist_ok=True)
	with open(os.path.join(config.out_dir, 'uieb.json'), 'w') as f:
		json.dump({'seeds': SEEDS, 'variants': VARIANTS, 'post_variants': POST_VARIANTS, 'max_side': config.max_side, 'results': report}, f, indent=2)
	with open(os.path.join(config.out_dir, 'per_image.csv'), 'w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=['split', 'image', 'variant', 'seed'] + METRICS)
		w.writeheader()
		w.writerows(os_rows)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--uieb_dir', type=str, default='data/UIEB')
	parser.add_argument('--max_side', type=int, default=640)
	parser.add_argument('--limit', type=int, default=0, help='only the first N images per split (smoke test)')
	parser.add_argument('--out_dir', type=str, default='results/uieb')
	main(parser.parse_args())
