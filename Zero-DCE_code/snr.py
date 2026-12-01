"""SNR maps for low-light images: smooth the brightness, treat what the smoothing removed
as noise, and divide the smoothed value by the noise.

Noise estimators: 'snraware' (5x5 mean filter, as in SNR-Aware), 'guided' (guided filter,
which keeps edges out of the noise; the one we use) and 'edgeaware' (SNR-Aware, with the
noise at edges filled in from nearby flat pixels). Scaling to [0, 1]: 'max', 'p99' and 'log'
scale each image on its own; 'log_abs' uses one fixed scale, so a clean image stays near 1.

Inputs are batches of RGB images in [0, 1] with shape (B, 3, H, W).
"""
import torch
import torch.nn.functional as F

EPS = 1e-4


def luminance(x):
	return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def box_filter(x, k):
	"""Mean filter over a k x k window, padded at the borders the same way as cv2.blur."""
	p = k // 2
	return F.avg_pool2d(F.pad(x, (p, k - 1 - p, p, k - 1 - p), mode='reflect'), k, stride=1)


def guided_filter(p, I, r, eps):
	"""Guided filter (He et al., 2013). I is the guide image and p is the image being filtered."""
	k = 2 * r + 1
	mean_I, mean_p = box_filter(I, k), box_filter(p, k)
	cov_Ip = box_filter(I * p, k) - mean_I * mean_p
	var_I = box_filter(I * I, k) - mean_I * mean_I
	a = cov_Ip / (var_I + eps)
	b = mean_p - a * mean_I
	return box_filter(a, k) * I + box_filter(b, k)


def sobel_magnitude(x):
	kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
	ky = kx.transpose(2, 3)
	xp = F.pad(x, (1, 1, 1, 1), mode='reflect')
	return torch.sqrt(F.conv2d(xp, kx) ** 2 + F.conv2d(xp, ky) ** 2 + 1e-12)


def estimate_noise(x, method='snraware', k=5, guided_r=2, guided_eps=1e-3, edge_quantile=0.9, fill_k=9):
	"""Returns the smoothed brightness and the noise at each pixel, both (B, 1, H, W)."""
	g = luminance(x)
	if method == 'snraware':
		den = box_filter(g, k)
		noise = (g - den).abs()
	elif method == 'guided':
		den = guided_filter(g, g, guided_r, guided_eps)
		noise = (g - den).abs()
	elif method == 'edgeaware':
		den = box_filter(g, k)
		noise = (g - den).abs()
		# the strongest 10% of gradients in each image count as edges
		grad = sobel_magnitude(den)
		thr = torch.quantile(grad.flatten(1), edge_quantile, dim=1).view(-1, 1, 1, 1)
		flat = (1.0 - (grad / (thr + 1e-12)).clamp(0, 1))  # 1 is flat, 0 is an edge
		# at edges, use the average noise of the flat pixels nearby
		local = box_filter(noise * flat, fill_k) / (box_filter(flat, fill_k) + 1e-6)
		noise = flat * noise + (1.0 - flat) * local
	else:
		raise ValueError(method)
	return den, noise


def snr_map(x, method='snraware', norm='max', noise_k=1, noise_floor=EPS, abs_scale=3.0, **kwargs):
	"""Returns an SNR map in [0, 1] with shape (B, 1, H, W). 1 means clean, 0 means mostly noise.

	noise_floor is added to the noise before dividing. SNR-Aware uses 1e-4. We use 1/255,
	because very dark parts of JPEG images can be completely flat and would otherwise look clean.
	abs_scale is only used with norm='log_abs'. 3.0 is a typical value for the cleanest
	pixels of a LOL low-light image.
	"""
	den, noise = estimate_noise(x, method, **kwargs)
	if noise_k > 1:
		noise = box_filter(noise, noise_k)
	snr = den / (noise + noise_floor)
	if norm in ('log', 'log_abs'):
		snr = torch.log1p(snr)
	if norm == 'log_abs':
		return (snr / abs_scale).clamp(0, 1)
	flat = snr.flatten(1)
	if norm == 'max':
		scale = flat.max(dim=1)[0]
	elif norm in ('p99', 'log'):
		scale = torch.quantile(flat, 0.99, dim=1)
	else:
		raise ValueError(norm)
	return (snr / (scale.view(-1, 1, 1, 1) + EPS)).clamp(0, 1)
