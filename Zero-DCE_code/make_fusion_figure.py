"""Makes the denoising figures for LOL and UIEB.

LOL: input, original, original + SNR denoising, SNR loss + SNR denoising, original +
denoising everywhere, and the ground truth. The zoom shows where SNR denoising removes
the most noise.
UIEB: the same, with the reference image in place of the ground truth. The zoom shows
the most detailed area, where any blurring would be easiest to see.

    python make_fusion_figure.py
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

import model
from eval_ablation import POST
from eval_snr_variants import abs_noise, get_device
from eval_uieb import load_img, to_t
from snr import luminance, sobel_magnitude
from snr_fusion import fuse
from validate_snr import load

CKPT = {'orig': 'snapshots_seed42/Epoch99.pth', 'snr_tv': 'snapshots_ablation/snr_tv_s42/Epoch99.pth'}
CW, CH = 120, 80


def u8(t):
	return (t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def best_window(score):
	win = F.avg_pool2d(torch.from_numpy(score)[None, None].float(), (CH, CW), stride=8)[0, 0].numpy()
	iy, ix = np.unravel_index(win.argmax(), win.shape)
	return ix * 8, iy * 8


def draw(rows, path, zoom):
	ncol = len(rows[0][1])
	fig, axes = plt.subplots(2 * len(rows), ncol, figsize=(2.8 * ncol, 4.0 * len(rows)))
	for k, (label, panels, (bx, by)) in enumerate(rows):
		for c, (title, img) in enumerate(panels):
			top, bot = axes[2 * k, c], axes[2 * k + 1, c]
			top.imshow(img)
			top.add_patch(plt.Rectangle((bx, by), CW, CH, fill=False, ec='red', lw=1.2))
			top.set_title(title, fontsize=8.5)
			bot.imshow(np.kron(img[by:by + CH, bx:bx + CW], np.ones((zoom, zoom, 1), dtype=np.uint8)))
			for a in (top, bot):
				a.set_xticks([]); a.set_yticks([])
		axes[2 * k, 0].set_ylabel(label, fontsize=9)
		axes[2 * k + 1, 0].set_ylabel(f'{zoom}x zoom', fontsize=9)
	plt.tight_layout()
	for ext, kw in (('png', {'dpi': 150}), ('pdf', {})):
		plt.savefig(f'{path}.{ext}', bbox_inches='tight', **kw)
	plt.close(fig)


def main(config):
	device = get_device()
	nets = {}
	for k, p in CKPT.items():
		n = model.enhance_net_nopool().to(device).eval()
		n.load_state_dict(torch.load(p, map_location=device))
		nets[k] = n

	def enhance(k, x):
		with torch.no_grad():
			return nets[k](x.to(device))[1].clamp(0, 1).cpu()

	# LOL
	rows = []
	for name in config.lol_images:
		p = os.path.join(config.lol_dir, 'low', name)
		x = load(p)
		yo, ys = enhance('orig', x), enhance('snr_tv', x)
		yo_pp = fuse(yo, x, **POST['abs4'])
		ys_pp = fuse(ys, x, **POST['abs4'])
		yo_u = fuse(yo, x, **POST['uniform'])
		box = best_window(abs_noise(yo) - abs_noise(yo_pp))
		panels = [('Low-light input', u8(x)), ('Original Zero-DCE', u8(yo)), ('Original + SNR denoising', u8(yo_pp)),
		          ('SNR loss + SNR denoising', u8(ys_pp)), ('Original + uniform denoising', u8(yo_u)),
		          ('Ground truth', u8(load(p.replace('/low/', '/high/'))))]
		rows.append((f'LOL {name[:-4]}', panels, box))
	draw(rows, os.path.join(config.out_dir, 'fusion_lol'), 4)

	# UIEB
	rows = []
	for name in config.uieb_images:
		xa = load_img(os.path.join(config.uieb_dir, 'raw-890', name), 640)
		x = to_t(xa)
		yo = enhance('orig', x)
		box = best_window(sobel_magnitude(luminance(yo))[0, 0].numpy())
		panels = [('Underwater input', xa), ('Original Zero-DCE', u8(yo)),
		          ('Original + SNR denoising', u8(fuse(yo, x, **POST['abs4']))),
		          ('SNR loss + SNR denoising', u8(fuse(enhance('snr_tv', x), x, **POST['abs4']))),
		          ('Original + uniform denoising', u8(fuse(yo, x, **POST['uniform']))),
		          ('Reference', load_img(os.path.join(config.uieb_dir, 'reference-890', name), 640))]
		rows.append((f'UIEB {name.split(".")[0]}', panels, box))
	draw(rows, os.path.join(config.out_dir, 'fusion_uieb'), 3)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--lol_dir', type=str, default='data/LOL/eval15')
	parser.add_argument('--lol_images', nargs='*', default=['665.png', '23.png'])
	parser.add_argument('--uieb_dir', type=str, default='data/UIEB')
	parser.add_argument('--uieb_images', nargs='*', default=['920_img_.png', '680_img_.png'])
	parser.add_argument('--out_dir', type=str, default='figures')
	main(parser.parse_args())
