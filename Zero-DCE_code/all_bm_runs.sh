#!/bin/bash
# Trains all three SNR losses together with a higher exposure target, so the images come
# out as bright as the original's (the SNR losses make them darker).
#   1. Short runs (10 epochs) with E = 0.72, 0.76 and 0.80.
#   2. Measure their brightness, along with the SNR smoothness model from combo_runs.sh.
#   3. Pick the E that matches its brightness (saved in results/tuning_all_bm/chosen_E.txt).
#   4. Train with that E for 100 epochs, with seeds 42, 123 and 7.
#   5. Evaluate everything into results/ablation_all_bm/.
cd "$(dirname "$0")"
PY=../.venv/bin/python
TERMS="--snr_tv 10 --snr_exp 0.1 --snr_mag 2"
mkdir -p logs/tuning logs/ablation snapshots_tuning snapshots_ablation results/tuning_all_bm

stamp() { date '+%a %H:%M'; }

train() {  # name seed epochs folder logdir args...
	local name=$1 seed=$2 epochs=$3 folder=$4 logdir=$5
	shift 5
	if [ -f "$folder/$name/Epoch$((epochs - 1)).pth" ]; then
		echo "$(stamp) $name already done, skipping"
		return
	fi
	echo "$(stamp) $name started (seed $seed, $epochs epochs, $*)"
	$PY -u lowlight_train.py --seed "$seed" --num_epochs "$epochs" --snapshots_folder "$folder/$name/" "$@" \
		> "$logdir/$name.log" 2>&1
	if [ -f "$folder/$name/Epoch$((epochs - 1)).pth" ]; then
		echo "$(stamp) $name finished"
	else
		echo "$(stamp) $name FAILED (see $logdir/$name.log)"
		exit 1
	fi
}

# 1. tuning
for E in 0.72 0.76 0.80; do
	train "all_E$E" 42 10 snapshots_tuning logs/tuning $TERMS --exp_level $E
done

# 2-3. evaluate and pick E
if [ ! -f results/tuning_all_bm/chosen_E.txt ]; then
	echo "$(stamp) evaluating tuning runs"
	$PY -u eval_snr_variants.py --stride 5 --out_dir results/tuning_all_bm \
		--ckpt ref_tv10_E0.65=snapshots_tuning/tv10_E0.65/Epoch9.pth \
		--ckpt all_E0.72=snapshots_tuning/all_E0.72/Epoch9.pth \
		--ckpt all_E0.76=snapshots_tuning/all_E0.76/Epoch9.pth \
		--ckpt all_E0.80=snapshots_tuning/all_E0.80/Epoch9.pth || exit 1
	$PY - <<'EOF' || exit 1
import json
import numpy as np
rows = {r['model']: r['bright_all'] for r in json.load(open('results/tuning_all_bm/variants.json'))['results']}
target = rows['ref_tv10_E0.65']
Es = np.array([0.72, 0.76, 0.80])
bs = np.array([rows[f'all_E{e:.2f}'] for e in Es])
slope, icpt = np.polyfit(Es, bs, 1)  # brightness goes up roughly in a straight line with E
E = float(np.clip(round((target - icpt) / slope, 2), 0.66, 0.90))
for e, b in zip(Es, bs):
	print(f'  E = {e:.2f}: brightness {b:.1f}')
print(f'  target (tv10_E0.65) {target:.1f} -> chosen E = {E:.2f}')
open('results/tuning_all_bm/chosen_E.txt', 'w').write(f'{E:.2f}\n')
EOF
fi
E=$(cat results/tuning_all_bm/chosen_E.txt)
echo "$(stamp) chosen E = $E"

# 4. full runs
for seed in 42 123 7; do
	train "snr_all_bm_s$seed" $seed 100 snapshots_ablation logs/ablation $TERMS --exp_level $E
done

# 5. full evaluation
echo "$(stamp) final evaluation"
$PY -u eval_ablation.py --out_dir results/ablation_all_bm \
	--variant 'snr_all_bm=snapshots_ablation/snr_all_bm_s{seed}/Epoch99.pth' || exit 1
echo "$(stamp) ALL DONE"
