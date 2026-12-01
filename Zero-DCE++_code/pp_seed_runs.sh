#!/bin/bash
# Trains Zero-DCE++ with seeds 42, 123 and 7, using the authors' settings (100 epochs, 512x512
# images, batch size 8). It uses the SICE training images in Zero-DCE_code/data/train_data/ and
# saves the models in Zero-DCE_code/snapshots_pp/, where eval_zerodce_pp.py looks for them.
cd "$(dirname "$0")"
PY=../.venv/bin/python
for seed in 42 123 7; do
	dir=../Zero-DCE_code/snapshots_pp/seed$seed
	if [ -f "$dir/Epoch99.pth" ]; then
		echo "$(date '+%a %H:%M') seed $seed already done, skipping"
		continue
	fi
	echo "$(date '+%a %H:%M') seed $seed started"
	$PY -u lowlight_train.py --seed $seed --lowlight_images_path ../Zero-DCE_code/data/train_data/ \
		--snapshots_folder "$dir/" > "train_pp_seed$seed.log" 2>&1
	if [ -f "$dir/Epoch99.pth" ]; then
		echo "$(date '+%a %H:%M') seed $seed finished"
	else
		echo "$(date '+%a %H:%M') seed $seed FAILED (see train_pp_seed$seed.log)"
		exit 1
	fi
done
echo "$(date '+%a %H:%M') ALL DONE"
