#!/bin/bash
# More tuning runs (10 epochs): SNR losses together, and higher exposure targets
# to make up for the SNR losses darkening the image. Saved in snapshots_tuning/.
cd "$(dirname "$0")"
PY=../.venv/bin/python
EPOCHS=10
mkdir -p logs/tuning snapshots_tuning

RUNS=(
	"ctrl_E0.65:--exp_level 0.65"
	"ctrl_E0.7:--exp_level 0.7"
	"comb_tv3_mag2_E0.6:--snr_tv 3 --snr_mag 2"
	"comb_tv3_mag2_E0.65:--snr_tv 3 --snr_mag 2 --exp_level 0.65"
	"comb_tv3_mag2_E0.7:--snr_tv 3 --snr_mag 2 --exp_level 0.7"
	"tv3_E0.65:--snr_tv 3 --exp_level 0.65"
	"tv10_E0.65:--snr_tv 10 --exp_level 0.65"
	"tv10_E0.7:--snr_tv 10 --exp_level 0.7"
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
