"""Compares the tuning runs with the original model at the same brightness.

The SNR losses make images darker, and darker images always look less noisy. To make
the comparison fair, we also trained the original Zero-DCE with lower exposure targets
(the models named base_* and ctrl_*) and compare each SNR model with the original at
the same brightness. A negative d_noise and a positive d_ssim or d_psnr mean the SNR
model is better.

    python tune_report.py results/tuning/variants.json
"""
import json
import sys

import numpy as np


def main(path):
	rows = json.load(open(path))['results']
	ctrl = sorted([r for r in rows if r['model'].startswith(('base_', 'ctrl_'))], key=lambda r: r['bright_all'])
	xs = np.array([r['bright_all'] for r in ctrl])

	def at(key, b):
		return float(np.interp(b, xs, [r[key] for r in ctrl]))

	print('Control curve (original Zero-DCE, different exposure targets):')
	for r in ctrl:
		print(f"  {r['model']:12s} bright {r['bright_all']:6.1f}  noise_noisy {r['noise_noisy']:6.2f}  "
		      f"SSIM {r['ssim']:.3f}  PSNR {r['psnr']:.2f}")
	print('\nSNR-guided variants vs control at the same overall brightness:')
	print(f"  {'model':12s} {'bright':>6s} {'noise':>6s} {'ctrl':>6s} {'d_noise':>8s} {'d_ssim':>7s} {'d_psnr':>7s}")
	out = []
	for r in rows:
		if r['model'].startswith(('base_', 'ctrl_')):
			continue
		b = r['bright_all']
		cn = at('noise_noisy', b)
		d = {'model': r['model'], 'bright': b, 'noise_noisy': r['noise_noisy'], 'ctrl_noise': cn,
		     'd_noise_pct': 100 * (r['noise_noisy'] / cn - 1), 'd_ssim': r['ssim'] - at('ssim', b),
		     'd_psnr': r['psnr'] - at('psnr', b), 'extrapolated': bool(b < xs.min() or b > xs.max())}
		out.append(d)
		print(f"  {d['model']:12s} {b:6.1f} {d['noise_noisy']:6.2f} {cn:6.2f} {d['d_noise_pct']:+7.1f}% "
		      f"{d['d_ssim']:+7.3f} {d['d_psnr']:+7.2f}{'  extrap' if d['extrapolated'] else ''}")
	json.dump(out, open(path.replace('variants.json', 'matched_brightness.json'), 'w'), indent=2)


if __name__ == '__main__':
	main(sys.argv[1] if len(sys.argv) > 1 else 'results/tuning/variants.json')
