"""Makes the LOL comparison figure: original Zero-DCE vs the SNR loss models.

Shows the input, the original, SNR smoothness, all three SNR losses (E = 0.73) and the
ground truth, with a zoom on the area where the original adds the most noise. Each title
gives the PSNR, SSIM and visible noise for that image.

    python make_snr_comparison.py
    python make_snr_comparison.py --images 23.png 179.png
"""
import argparse
import os
from glob import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
from eval_snr_variants import abs_noise, get_device
from snr import snr_map
from validate_snr import load

MODELS = [('Original Zero-DCE', 'snapshots_seed42/Epoch99.pth'),
          ('SNR smoothness', 'snapshots_ablation/snr_tv_s42/Epoch99.pth'),
          ('All three SNR terms', 'snapshots_ablation/snr_all_bm_s42/Epoch99.pth')]
CW, CH, ZOOM = 120, 80, 4


def run_all(paths, device):
	outs = {}
	for label, ckpt in MODELS:
		net = model.enhance_net_nopool().to(device).eval()
		net.load_state_dict(torch.load(ckpt, map_location=device))
		with torch.no_grad():
			for p in paths:
				_, y, _ = net(load(p).to(device))
				outs[(label, p)] = y.clamp(0, 1).cpu()
	return outs


def to_u8(t):
	return (t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def main(config):
	device = get_device()
	paths = sorted(glob(os.path.join(config.lol_dir, 'low', '*.png')))
	outs = run_all(paths, device)

	info = {}
	for p in paths:
		x = load(p)
		noisy = (1 - snr_map(x, 'guided', 'log', noise_k=5, noise_floor=1 / 255))[0, 0].numpy() > 0.5
		n = {m: abs_noise(outs[(m, p)]) for m, _ in MODELS}
		orig, snr = MODELS[0][0], MODELS[1][0]
		# find the area where the SNR model removes the most noise
		diff = torch.from_numpy(n[orig] - n[snr])[None, None]
		win = F.avg_pool2d(diff, (CH, CW), stride=8)[0, 0].numpy()
		iy, ix = np.unravel_index(win.argmax(), win.shape)
		info[p] = {'noise': {m: float(n[m][noisy].mean()) if noisy.any() else float(n[m].mean()) for m in n},
		           'box': (ix * 8, iy * 8), 'drop': float(win.max())}

	if config.images:
		chosen = [os.path.join(config.lol_dir, 'low', i) for i in config.images]
	else:
		chosen = sorted(paths, key=lambda p: info[p]['noise'][MODELS[0][0]] - info[p]['noise'][MODELS[1][0]],
		                reverse=True)[:config.n]

	ncol = len(MODELS) + 2
	fig, axes = plt.subplots(2 * len(chosen), ncol, figsize=(3.0 * ncol, 4.3 * len(chosen)),
	                         gridspec_kw={'height_ratios': [1, 1] * len(chosen)})
	for k, p in enumerate(chosen):
		name = os.path.basename(p)
		x, (bx, by) = load(p), info[p]['box']
		gt = to_u8(load(p.replace('/low/', '/high/')))
		panels = [('Low-light input', to_u8(x), None)]
		for m, _ in MODELS:
			o = to_u8(outs[(m, p)])
			sub = (f"PSNR {peak_signal_noise_ratio(gt, o, data_range=255):.2f} | "
			       f"SSIM {structural_similarity(gt, o, data_range=255, channel_axis=2):.3f}\n"
			       f"noise {info[p]['noise'][m]:.1f}")
			panels.append((m, o, sub))
		panels.append(('Ground truth', gt, None))
		for c, (title, img, sub) in enumerate(panels):
			top, bot = axes[2 * k, c], axes[2 * k + 1, c]
			top.imshow(img)
			top.add_patch(plt.Rectangle((bx, by), CW, CH, fill=False, ec='red', lw=1.2))
			top.set_title(title + (f'\n{sub}' if sub else '\n'), fontsize=9)
			crop = img[by:by + CH, bx:bx + CW]
			bot.imshow(np.kron(crop, np.ones((ZOOM, ZOOM, 1), dtype=np.uint8)))
			for a in (top, bot):
				a.set_xticks([]); a.set_yticks([])
		axes[2 * k, 0].set_ylabel(f'Image {name[:-4]}', fontsize=10)
		axes[2 * k + 1, 0].set_ylabel(f'{ZOOM}x zoom', fontsize=10)
	plt.tight_layout()
	os.makedirs(config.out_dir, exist_ok=True)
	for ext, kw in (('png', {'dpi': 150}), ('pdf', {})):
		plt.savefig(os.path.join(config.out_dir, f'snr_comparison.{ext}'), bbox_inches='tight', **kw)
	print('images:', [os.path.basename(p) for p in chosen])


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--lol_dir', type=str, default='data/LOL/eval15')
	parser.add_argument('--images', nargs='*')
	parser.add_argument('--n', type=int, default=3)
	parser.add_argument('--out_dir', type=str, default='figures')
	main(parser.parse_args())
