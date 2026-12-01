"""Tunes the SNR-guided denoising on held-out images (never the LOL test set).

Uses the original and SNR smoothness models and scores PSNR, SSIM and LPIPS for
each setting. There are three rounds of settings (--grid 1, 2 and 3). The third one puts
the SNR map on a fixed scale and includes the setting we chose (strength 4). With --uieb
the same settings are scored on UIEB images instead of LOL.

    python tune_fusion.py --grid 3 --out results/fusion_tuning/grid3_lol
    python tune_fusion.py --grid 3 --uieb data/UIEB --stride 6 --out results/fusion_tuning/grid3_uieb
"""
import argparse
import itertools
import json
import os
from glob import glob

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
from eval_snr_variants import get_device
from snr_fusion import fuse
from validate_snr import load

MODELS = {'orig': 'snapshots_seed42/Epoch99.pth', 'snr_tv': 'snapshots_ablation/snr_tv_s42/Epoch99.pth'}


def u8(t):
	return (t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def main(config):
	import lpips
	lp = lpips.LPIPS(net='alex', verbose=False)
	device = get_device()
	if config.uieb:
		from eval_uieb import load_img, to_t
		from PIL import Image
		paths = sorted(glob(os.path.join(config.uieb, 'raw-890', '*')))[::config.stride]
		data = []
		for p in paths:
			xa = load_img(p, 640)
			g = Image.open(p.replace('raw-890', 'reference-890')).convert('RGB').resize((xa.shape[1], xa.shape[0]), Image.LANCZOS)
			data.append((to_t(xa), np.asarray(g)))
	else:
		paths = sorted(glob(os.path.join(config.lol_dir, 'low', '*.png')))[::config.stride]
		data = [(load(p), u8(load(p.replace('/low/', '/high/')))) for p in paths]

	settings = [{'name': 'none'}]
	if config.grid == 2:
		for eps_y in (4e-3, 1e-2, 3e-2):
			settings.append({'name': f'y{eps_y:g}_c3_uniform', 'eps_y': eps_y, 'r_c': 3, 'uniform': True})
			for s in (2, 4, 8):
				settings.append({'name': f'y{eps_y:g}_c3_x{s}', 'eps_y': eps_y, 'r_c': 3, 'strength': s})
		return run(config, device, lp, data, settings)
	if config.grid == 3:
		for eps_y in (4e-3, 1e-2):
			settings.append({'name': f'y{eps_y:g}_c3_uniform', 'eps_y': eps_y, 'r_c': 3, 'uniform': True})
			for s in (1, 2, 4, 8):
				settings.append({'name': f'y{eps_y:g}_c3_abs_x{s}', 'eps_y': eps_y, 'r_c': 3, 'strength': s, 'absolute': True})
		return run(config, device, lp, data, settings)
	for eps_y, r_c in itertools.product([0, 1e-3, 4e-3, 1e-2], [0, 3, 6, 10]):
		if eps_y == 0 and r_c == 0:
			continue
		settings.append({'name': f'y{eps_y:g}_c{r_c}', 'eps_y': eps_y, 'r_c': r_c})
	best = 'y0.004_c6'
	settings.append({'name': f'{best}_uniform', 'eps_y': 4e-3, 'r_c': 6, 'uniform': True})
	for s in (0.5, 2.0):
		settings.append({'name': f'{best}_x{s:g}', 'eps_y': 4e-3, 'r_c': 6, 'strength': s})

	return run(config, device, lp, data, settings)


def run(config, device, lp, data, settings):
	rows = []
	for mname, ckpt in MODELS.items():
		net = model.enhance_net_nopool().to(device).eval()
		net.load_state_dict(torch.load(ckpt, map_location=device))
		with torch.no_grad():
			outs = [net(x.to(device))[1].clamp(0, 1).cpu() for x, _ in data]
		for st in settings:
			kw = {k: v for k, v in st.items() if k != 'name'}
			m = {'psnr': [], 'ssim': [], 'lpips': []}
			for (x, gt), y in zip(data, outs):
				o = y if st['name'] == 'none' else fuse(y, x, **kw)
				ou = u8(o)
				m['psnr'].append(peak_signal_noise_ratio(gt, ou, data_range=255))
				m['ssim'].append(structural_similarity(gt, ou, data_range=255, channel_axis=2))
				ot = torch.from_numpy(ou / 255.).float().permute(2, 0, 1)[None]
				gtt = torch.from_numpy(gt / 255.).float().permute(2, 0, 1)[None]
				m['lpips'].append(lp(ot * 2 - 1, gtt * 2 - 1).item())
			row = {'model': mname, 'setting': st['name'], **{k: float(np.mean(v)) for k, v in m.items()}}
			rows.append(row)
			print(f"{mname:7s} {st['name']:22s} PSNR {row['psnr']:.3f}  SSIM {row['ssim']:.4f}  LPIPS {row['lpips']:.4f}", flush=True)
	os.makedirs(config.out, exist_ok=True)
	json.dump(rows, open(os.path.join(config.out, 'tuning.json'), 'w'), indent=2)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--lol_dir', type=str, default='data/LOL/our485')
	parser.add_argument('--stride', type=int, default=5)
	parser.add_argument('--grid', type=int, default=1)
	parser.add_argument('--uieb', type=str, default='', help='UIEB dir: tune on raw-890[::stride] instead of LOL')
	parser.add_argument('--out', type=str, default='results/fusion_tuning')
	main(parser.parse_args())
