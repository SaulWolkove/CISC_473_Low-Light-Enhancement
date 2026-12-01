#!/bin/bash
# Short tuning runs for the SNR losses (10 epochs): each loss at a few strengths,
# plus the original trained with lower exposure targets to compare against.
# Saved in snapshots_tuning/. Check them with eval_snr_variants.py and tune_report.py.
cd "$(dirname "$0")"
PY=../.venv/bin/python
EPOCHS=10
mkdir -p logs/tuning snapshots_tuning

RUNS=(
	"base_E0.6:"
	"ctrl_E0.5:--exp_level 0.5"
	"ctrl_E0.4:--exp_level 0.4"
	"ctrl_E0.3:--exp_level 0.3"
	"tv_1:--snr_tv 1"
	"tv_3:--snr_tv 3"
	"tv_10:--snr_tv 10"
	"exp_0.05:--snr_exp 0.05"
	"exp_0.1:--snr_exp 0.1"
	"exp_0.2:--snr_exp 0.2"
	"mag_2:--snr_mag 2"
	"mag_5:--snr_mag 5"
	"mag_15:--snr_mag 15"
)

i=0
for run in "${RUNS[@]}"; do
	i=$((i + 1))
	name=${run%%:*}
	args=${run#*:}
	if [ -f "snapshots_tuning/$name/Epoch$((EPOCHS - 1)).pth" ]; then
		echo "$(date '+%H:%M') [$i/${#RUNS[@]}] $name already done, skipping"
		continue
	fi
	echo "$(date '+%H:%M') [$i/${#RUNS[@]}] $name started ($args)"
	$PY -u lowlight_train.py --seed 42 --num_epochs $EPOCHS --snapshots_folder "snapshots_tuning/$name/" $args \
		> "logs/tuning/$name.log" 2>&1
	if [ -f "snapshots_tuning/$name/Epoch$((EPOCHS - 1)).pth" ]; then
		echo "$(date '+%H:%M') [$i/${#RUNS[@]}] $name finished"
	else
		echo "$(date '+%H:%M') [$i/${#RUNS[@]}] $name FAILED (see logs/tuning/$name.log)"
	fi
done
echo "$(date '+%H:%M') ALL DONE"
