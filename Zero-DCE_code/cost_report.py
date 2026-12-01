"""Parameters, FLOPs and runtime of Zero-DCE, Zero-DCE++ and the SNR-guided denoising step.

FLOPs are reported as multiply-adds (GMACs), the unit the papers call FLOPs. PyTorch's
FlopCounterMode counts convolutions and matrix products but not element-wise work, so only
the runtime of the (mostly element-wise) denoising step is reported. Runtime is the mean of
50 runs after 10 warm-up runs, on the GPU (MPS) and CPU, at 600x400 (LOL) and 1200x900 (papers).

    python cost_report.py --out results/zero_dce_pp/cost.json
"""
import argparse
import json
import os
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

import model
import model_pp
from eval_snr_variants import get_device
from eval_zerodce_pp import PP_SCALE, enhance
from eval_ablation import POST
from snr_fusion import fuse

SIZES = {'600x400': (400, 600), '1200x900': (900, 1200)}


def sync(device):
	if device.type == 'mps':
		torch.mps.synchronize()
	elif device.type == 'cuda':
		torch.cuda.synchronize()


def runtime(fn, x, device, warmup=10, runs=50):
	with torch.no_grad():
		for _ in range(warmup):
			fn(x)
		sync(device)
		start = time.perf_counter()
		for _ in range(runs):
			fn(x)
		sync(device)
	return (time.perf_counter() - start) / runs


def gmacs(fn, x):
	"""Multiply-adds in billions. FlopCounterMode counts 2 FLOPs per multiply-add; the papers'
	"FLOPs" (84.99 G for Zero-DCE at 1200x900) are multiply-adds, so we halve the count."""
	counter = FlopCounterMode(display=False)
	with torch.no_grad(), counter:
		fn(x)
	return counter.get_total_flops() / 2e9


def main(config):
	nets = {'zero_dce': ('dce', model.enhance_net_nopool()), 'zero_dce_pp': ('pp', model_pp.enhance_net_nopool(PP_SCALE))}
	devices = [get_device(), torch.device('cpu')] if get_device().type != 'cpu' else [torch.device('cpu')]
	report = {}
	for name, (kind, net) in nets.items():
		net.eval()
		report[name] = {'params': sum(p.numel() for p in net.parameters())}
		for size, (h, w) in SIZES.items():
			x = torch.rand(1, 3, h, w)
			report[name][f'gmacs_{size}'] = gmacs(lambda t: enhance(net, kind, t), x)
	report['snr_denoising'] = {'params': 0}

	for device in devices:
		for size, (h, w) in SIZES.items():
			x = torch.rand(1, 3, h, w, device=device)
			for name, (kind, net) in nets.items():
				net.to(device)
				t = runtime(lambda t: enhance(net, kind, t), x, device)
				report[name][f'ms_{device.type}_{size}'] = t * 1000
			# The denoising step runs on the enhanced image and the input; it includes the SNR map.
			t = runtime(lambda t: fuse(t, t, **POST['abs4']), x, device)
			report['snr_denoising'][f'ms_{device.type}_{size}'] = t * 1000
			print(f'{device.type} {size} done', flush=True)

	for name, row in report.items():
		print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))
	os.makedirs(os.path.dirname(config.out), exist_ok=True)
	with open(config.out, 'w') as f:
		json.dump({'devices': [d.type for d in devices], 'torch': torch.__version__, 'results': report}, f, indent=2)


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--out', type=str, default='results/zero_dce_pp/cost.json')
	main(parser.parse_args())
