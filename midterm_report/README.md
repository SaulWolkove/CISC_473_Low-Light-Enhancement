# Midterm report: reproduction of Zero-DCE on LOL

This folder holds the files behind the CISC 867 midterm report (*P02 Zero-Reference Low-Light Image
Enhancement*): Table 2, Figure 1 and the "matching the paper" experiment. The code they use
(`evaluate_lol.py`, `lowlight_train.py`, `Myloss.py`, ...) is in `../Zero-DCE_code/`, together with
two of the three reproduction models (`snapshots_seed42/`, `snapshots_seed123/`), which the final
project reuses.

## Results (LOL-v1 test set, 15 images, epoch 99)

| Model | PSNR (dB) | SSIM |
|---|---|---|
| Published baseline (Guo et al., 2020; SICE Part 2 test set) | 16.57 | 0.59 |
| Authors' released model (`../Zero-DCE_code/snapshots/Epoch99.pth`), evaluated by us on LOL | 14.86 | 0.562 |
| **Our reproduction** (mean ± std over 3 runs) | **16.99 ± 0.19** | **0.559 ± 0.005** |

Individual runs: 16.86 / 0.562 (unseeded), 16.89 / 0.561 (seed 42), 17.21 / 0.554 (seed 123).
All results use the epoch-99 checkpoint (training runs for 200 epochs, numbered 0–199) to match the
authors' released model, `Epoch99.pth`.

The midterm used runs "unseeded, 42, 123"; the final project's ablation uses seeds 42, 123 and 7, so
its 3-seed numbers for the original Zero-DCE differ slightly (16.68 ± 0.66 / 0.560 ± 0.006).

## Contents

| Path | What it is |
|---|---|
| `make_figure1.py` | Creates Figure 1 of the midterm report |
| `figures/fig1_reproduction.{pdf,png}` | Figure 1 |
| `results/run1_unseeded_e99/`, `results/seed42_e99/`, `results/seed123_e99/` | PSNR/SSIM per image (`per_image.csv`) and means (`summary.json`) of the three reproduction runs; `seed42_e99/` also has the enhanced test images used in Figure 1 |
| `results/paper_seed42_e99/` | The "matching the paper" run |
| `snapshots_run1_unseeded/Epoch99.pth` | The unseeded reproduction model (seeds 42 and 123 are in `../Zero-DCE_code/`) |
| `snapshots_paper_seed42/Epoch99.pth` | The "matching the paper" model |
| `logs/` | Training logs of the four midterm runs |

The `weights` paths inside the `summary.json` files are the paths at the time of the midterm
(e.g. `snapshots_run1_unseeded/Epoch99.pth`, relative to `Zero-DCE_code/`).

## Reproducing the midterm results

Setup and data are as in the main [README](../README.md) (only LOL `eval15` is needed for
evaluation; SICE `train_data` for retraining). Run all commands from `Zero-DCE_code/`.

Evaluate the models (no training needed):

```bash
python evaluate_lol.py --weights snapshots/Epoch99.pth                          --out_dir ../midterm_report/results/authors_pretrained
python evaluate_lol.py --weights ../midterm_report/snapshots_run1_unseeded/Epoch99.pth --out_dir ../midterm_report/results/run1_unseeded_e99
python evaluate_lol.py --weights snapshots_seed42/Epoch99.pth                   --out_dir ../midterm_report/results/seed42_e99
python evaluate_lol.py --weights snapshots_seed123/Epoch99.pth                  --out_dir ../midterm_report/results/seed123_e99
```

Recreate Figure 1 (after evaluating the seed-42 model):

```bash
python ../midterm_report/make_figure1.py
```

Retrain (about 3¼ hours per 200-epoch run on an M2 Pro; MPS is not fully deterministic, so retrained
numbers can differ slightly):

```bash
python lowlight_train.py --snapshots_folder ../midterm_report/snapshots_run1_unseeded/
python lowlight_train.py --seed 42  --snapshots_folder snapshots_seed42/
python lowlight_train.py --seed 123 --snapshots_folder snapshots_seed123/
```

## "Matching the paper" experiment

Training (seed 42) with the paper's loss equations and weights (1, 1, 0.5, 20), plain Adam and zero
bias initialisation made the results worse: 12.02 dB PSNR and 0.430 SSIM at epoch 99, with much
brighter and noisier outputs than the released code (`results/paper_seed42_e99/`).

```bash
python lowlight_train.py --seed 42 --paper_losses --paper_optim --zero_bias --snapshots_folder ../midterm_report/snapshots_paper_seed42/
```

## Changes to the original Zero-DCE files made for the midterm

- `lowlight_train.py`, `Myloss.py`: `.cuda()` replaced by automatic device selection (CUDA, else
  Apple MPS, else CPU).
- `dataloader.py`: `Image.ANTIALIAS` replaced by `Image.LANCZOS` (same filter; the old name was removed
  in Pillow 10).
- `lowlight_train.py`: optional `--seed`, `--paper_losses`, `--paper_optim`, `--zero_bias`. Without
  them, training behaves exactly like the original code.
- `Myloss.py`: loss classes following the paper's equations (`L_spa_paper`, `L_exp_paper`,
  `L_color_paper`, `L_TV_paper`); the original classes are unchanged.
