#!/bin/bash
# Trains the models for the loss ablation: 100 epochs each, with seeds 42, 123 and 7.
# Models: the original Zero-DCE, the control (E = 0.65 with no SNR), each SNR loss on its
# own, and all three together. They're saved in snapshots_ablation/.
cd "$(dirname "$0")"
PY=../.venv/bin/python
EPOCHS=100
mkdir -p logs/ablation snapshots_ablation

RUNS=(
	"orig_s7:7:"
	"snr_tv_s42:42:--snr_tv 10 --exp_level 0.65"
	"snr_tv_s123:123:--snr_tv 10 --exp_level 0.65"
	"snr_tv_s7:7:--snr_tv 10 --exp_level 0.65"
	"orig_E0.65_s42:42:--exp_level 0.65"
	"orig_E0.65_s123:123:--exp_level 0.65"
	"orig_E0.65_s7:7:--exp_level 0.65"
	"snr_exp_s42:42:--snr_exp 0.1 --exp_level 0.65"
	"snr_exp_s123:123:--snr_exp 0.1 --exp_level 0.65"
	"snr_exp_s7:7:--snr_exp 0.1 --exp_level 0.65"
	"snr_mag_s42:42:--snr_mag 2 --exp_level 0.65"
	"snr_mag_s123:123:--snr_mag 2 --exp_level 0.65"
	"snr_mag_s7:7:--snr_mag 2 --exp_level 0.65"
	"snr_all_s42:42:--snr_tv 10 --snr_exp 0.1 --snr_mag 2 --exp_level 0.65"
	"snr_all_s123:123:--snr_tv 10 --snr_exp 0.1 --snr_mag 2 --exp_level 0.65"
	"snr_all_s7:7:--snr_tv 10 --snr_exp 0.1 --snr_mag 2 --exp_level 0.65"
)

i=0
for run in "${RUNS[@]}"; do
	i=$((i + 1))
	name=${run%%:*}
	rest=${run#*:}
	seed=${rest%%:*}
	args=${rest#*:}
	if [ -f "snapshots_ablation/$name/Epoch99.pth" ]; then
		echo "$(date '+%a %H:%M') [$i/${#RUNS[@]}] $name already done, skipping"
		continue
	fi
	echo "$(date '+%a %H:%M') [$i/${#RUNS[@]}] $name started (seed $seed $args)"
	$PY -u lowlight_train.py --seed "$seed" --num_epochs $EPOCHS --snapshots_folder "snapshots_ablation/$name/" $args \
		> "logs/ablation/$name.log" 2>&1
	if [ -f "snapshots_ablation/$name/Epoch99.pth" ]; then
		echo "$(date '+%a %H:%M') [$i/${#RUNS[@]}] $name finished"
	else
		echo "$(date '+%a %H:%M') [$i/${#RUNS[@]}] $name FAILED (see logs/ablation/$name.log)"
	fi
done
echo "$(date '+%a %H:%M') ALL DONE"
