# SNR-Guided Zero-DCE (CISC 867 final project)

Our course project, built on the original [Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE) code by
Guo et al. (CVPR 2020). We add a signal-to-noise ratio (SNR) map to Zero-DCE, in its training losses
and as a denoising step after enhancement. The files for our midterm report are in
[`midterm_report/`](midterm_report/README.md), and the authors' original README is at the
[bottom of this page](#original-zero-dce-readme).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The datasets aren't included. Download them into `Zero-DCE_code/data/`:

| Dataset | Where to get it | Where to put it |
|---|---|---|
| SICE part 1 (training) | the Zero-DCE authors' [Google Drive link](https://drive.google.com/file/d/1GAB3uGsmAyLgtDBDONbil08vVu5wJcG3/view?usp=sharing) | `data/train_data/` |
| LOL v1 (testing) | [LOL project page](https://daooshee.github.io/BMVC2018website/) | `data/LOL/eval15/` and `data/LOL/our485/`, each with `low/` and `high/` folders |
| UIEB (underwater test) | [UIEB project page](https://li-chongyi.github.io/proj_benchmark.html) (academic use only; the archive passwords are on that page) | `data/UIEB/raw-890/`, `data/UIEB/reference-890/`, `data/UIEB/challenging-60/` |

## Reproducing the results

The trained models are included (the `Epoch99.pth` files in the `Zero-DCE_code/snapshots*/` folders). This one
command recreates all results and figures from them, without training (including the Zero-DCE++
baseline and the params/FLOPs/runtime comparison):

```bash
bash reproduce.sh
```

The output goes to `Zero-DCE_code/results_reproduced/` and `Zero-DCE_code/figures_reproduced/`. It
takes about 1.5 hours on an M2 Pro.

## Training from scratch

Run these from `Zero-DCE_code/`. All runs use fixed seeds (42, 123 and 7) and skip runs that already
finished. A 100-epoch run takes about 1 hour 45 minutes on an M2 Pro.

| Step | Command |
|---|---|
| Tune the SNR losses | `bash tune_runs.sh`, then `bash combo_runs.sh` |
| Loss ablation | `bash ablation_runs.sh` |
| All three SNR losses at matched brightness | `bash all_bm_runs.sh` |
| Tune the SNR-guided denoising (no training) | `python tune_fusion.py --grid 3` |

The original Zero-DCE with seeds 42 and 123 isn't retrained; it comes from our midterm reproduction
(`snapshots_seed42/` and `snapshots_seed123/`).

## Zero-DCE++ baseline

We compare with [Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension) (Li et al., TPAMI 2021).
The released model and our three retrained models (seeds 42, 123 and 7, epoch 99) are in
`Zero-DCE_code/snapshots_pp/`. `eval_zerodce_pp.py` scores them on LOL with the same metrics as our
models (`model_pp.py` is the authors' Zero-DCE++ `model.py`, unchanged), and `cost_report.py` measures
parameters, FLOPs and runtime.

`Zero-DCE++_code/` holds the authors' Zero-DCE++ code, used for training. Our only changes are
automatic device selection (CUDA, else Apple MPS, else CPU) in place of `.cuda()`, `Image.LANCZOS` in
place of `Image.ANTIALIAS` (removed in Pillow 10), and a `--seed` option. To retrain the three models
(about 5 hours each on an M2 Pro), delete their folders in `Zero-DCE_code/snapshots_pp/` and run
`bash Zero-DCE++_code/pp_seed_runs.sh`.

## Original Zero-DCE README

You can find more details here: https://li-chongyi.github.io/Proj_Zero-DCE.html. Have fun!

**The implementation of Zero-DCE is for non-commercial use only.**

We also provide a MindSpore version of our code: https://pan.baidu.com/s/1uyLBEBdbb1X4QVe2waog_g (passwords: of5l).

# Pytorch 
Pytorch implementation of Zero-DCE

## Requirements
1. Python 3.7 
2. Pytorch 1.0.0
3. opencv
4. torchvision 0.2.1
5. cuda 10.0

Zero-DCE does not need special configurations. Just basic environment. 

Or you can create a conda environment to run our code like this:
conda create --name zerodce_env opencv pytorch==1.0.0 torchvision==0.2.1 cuda100 python=3.7 -c pytorch

### Folder structure
Download the Zero-DCE_code first.
The following shows the basic folder structure.
```

├── data
│   ├── test_data # testing data. You can make a new folder for your testing data, like LIME, MEF, and NPE.
│   │   ├── LIME 
│   │   └── MEF
│   │   └── NPE
│   └── train_data 
├── lowlight_test.py # testing code
├── lowlight_train.py # training code
├── model.py # Zero-DEC network
├── dataloader.py
├── snapshots
│   ├── Epoch99.pth #  A pre-trained snapshot (Epoch99.pth)
```
### Test: 

cd Zero-DCE_code
```
python lowlight_test.py 
```
The script will process the images in the sub-folders of "test_data" folder and make a new folder "result" in the "data". You can find the enhanced images in the "result" folder.

### Train: 
1) cd Zero-DCE_code

2) download the training data <a href="https://drive.google.com/file/d/1GAB3uGsmAyLgtDBDONbil08vVu5wJcG3/view?usp=sharing">google drive</a> or <a href="https://pan.baidu.com/s/11-u_FZkJ8OgbqcG6763XyA">baidu cloud [password: 1234]</a>

3) unzip and put the  downloaded "train_data" folder to "data" folder
```
python lowlight_train.py 
```
##  License
The code is made available for academic research purpose only. Under Attribution-NonCommercial 4.0 International License.


## Bibtex

```
@inproceedings{Zero-DCE,
 author = {Guo, Chunle Guo and Li, Chongyi and Guo, Jichang and Loy, Chen Change and Hou, Junhui and Kwong, Sam and Cong, Runmin},
 title = {Zero-reference deep curve estimation for low-light image enhancement},
 booktitle = {Proceedings of the IEEE conference on computer vision and pattern recognition (CVPR)},
 pages    = {1780-1789},
 month = {June},
 year = {2020}
}
```

(Full paper: http://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf)

## Contact
If you have any questions, please contact Chongyi Li at lichongyi25@gmail.com or Chunle Guo at guochunle@tju.edu.cn.
