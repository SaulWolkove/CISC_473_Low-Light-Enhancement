#!/bin/bash
# Recreates all the main results and figures from the saved models (no training).
# PYTHON=.venv/bin/python bash reproduce.sh chooses which Python to use.
# The saved results/ and figures/ aren't overwritten, so the two can be compared.
set -euo pipefail
cd "$(dirname "$0")/Zero-DCE_code"
PY=${PYTHON:-python}
if [[ "$PY" == */* && "$PY" != /* ]]; then PY="../$PY"; fi  # a relative PYTHON path starts from the repo folder
R=results_reproduced
F=figures_reproduced
mkdir -p "$R" "$F"

echo "== 1/7 SNR-map validation (485 LOL training pairs)"
$PY validate_snr.py --out_dir "$R/snr_validation"

echo "== 2/7 Released Zero-DCE model, PSNR/SSIM on LOL test"
$PY evaluate_lol.py --weights snapshots/Epoch99.pth --out_dir "$R/authors_pretrained"

echo "== 3/7 LOL: loss ablation + brightness-matched all-three + SNR-guided denoising (3 seeds)"
$PY -W ignore eval_ablation.py --out_dir "$R/ablation_full" \
	--variant 'snr_all_bm=snapshots_ablation/snr_all_bm_s{seed}/Epoch99.pth' \
	--variant 'orig_pp=snapshots_ablation/orig_s{seed}/Epoch99.pth@abs4' \
	--variant 'snr_tv_pp=snapshots_ablation/snr_tv_s{seed}/Epoch99.pth@abs4' \
	--variant 'orig_uniform=snapshots_ablation/orig_s{seed}/Epoch99.pth@uniform' \
	--variant 'released=snapshots/Epoch99.pth'

echo "== 4/7 UIEB transfer test (950 images, 3 seeds, with and without denoising)"
$PY -W ignore eval_uieb.py --out_dir "$R/uieb"

echo "== 5/7 Zero-DCE++ baseline on LOL (released + 3 seeds), and params/FLOPs/runtime"
$PY -W ignore eval_zerodce_pp.py --out_dir "$R/zero_dce_pp"
$PY -W ignore cost_report.py --out "$R/zero_dce_pp/cost.json"

echo "== 6/7 Figures"
$PY -W ignore make_snr_figure.py --out_dir "$F"
$PY -W ignore make_snr_comparison.py --out_dir "$F"
$PY -W ignore make_uieb_figure.py --out_dir "$F"
$PY -W ignore make_fusion_figure.py --out_dir "$F"

echo "== 7/7 Done. Results in Zero-DCE_code/$R, figures in Zero-DCE_code/$F"
