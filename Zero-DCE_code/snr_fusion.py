"""Denoising after enhancement, guided by the SNR map. A smoothed copy of the enhanced
image is mixed in wherever the input was noisy (W = 1 - SNR):

    out = y + min(1, strength * W) * (denoise(y) - y)

denoise() smooths the brightness, then the colour using the smoothed brightness as a guide,
so colours don't bleed across edges. absolute=True puts the SNR map on a fixed scale so
clean images are left alone; uniform=True smooths everywhere, as a comparison.
"""
import torch

from snr import guided_filter, luminance, snr_map


def denoise(y, r_y=2, eps_y=4e-3, r_c=6, eps_c=1e-4):
	Y = luminance(y)
	C = y - Y
	Yd = guided_filter(Y, Y, r_y, eps_y) if eps_y > 0 else Y
	if r_c > 0:
		C = torch.cat([guided_filter(C[:, i:i + 1], Yd, r_c, eps_c) for i in range(3)], 1)
	return (Yd + C).clamp(0, 1)


def noise_weight(x, absolute=False):
	return 1 - snr_map(x, 'guided', 'log_abs' if absolute else 'log', noise_k=5, noise_floor=1 / 255)


def fuse(y, x, strength=1.0, uniform=False, absolute=False, **kw):
	"""y is the enhanced image and x is the low-light input, both (B, 3, H, W) in [0, 1]."""
	W = torch.ones_like(y[:, :1]) if uniform else noise_weight(x, absolute)
	a = (strength * W).clamp(0, 1)
	return (y + a * (denoise(y, **kw) - y)).clamp(0, 1)
