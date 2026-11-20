# EGE-UNet
This is the official code repository for "EGE-UNet: an Efficient Group Enhanced UNet for skin lesion segmentation", which is accpeted by *26th International Conference on Medical Image Computing and Computer Assisted Intervention (MICCAI2023)* as a regular paper!

**0. Setup the environment**

Requirements: Python 3.11+ (tested with 3.13) and an NVIDIA GPU with CUDA (training and evaluation move the model to CUDA).

```
# create and activate a virtual environment (from the repository root)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install the libraries
pip install --upgrade pip
pip install -r requirements.txt

# check that PyTorch sees the GPU (should print True)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If it prints `False`, or your driver needs another CUDA build, install `torch==2.13.0` and `torchvision==0.28.0` first with the command from [pytorch.org](https://pytorch.org/get-started/locally/) (choose your CUDA version), then run `pip install -r requirements.txt` again. Run `deactivate` to leave the environment.

**1. Prepare the dataset.**

- The ISIC17 and ISIC18 datasets, divided into a 7:3 ratio, can be found here {[Baidu](https://pan.baidu.com/s/1Y0YupaH21yDN5uldl7IcZA?pwd=dybm) or [GoogleDrive](https://drive.google.com/file/d/1XM10fmAXndVLtXWOt5G0puYSQyI2veWy/view?usp=sharing)}. 

- After downloading the datasets, you are supposed to put them into './data/isic17/' and './data/isic18/', and the file format reference is as follows. (take the ISIC17 dataset as an example.)

- './data/isic17/'
  - train
    - images
      - .png
    - masks
      - .png
  - val
    - images
      - .png
    - masks
      - .png

**2. Train the EGE-UNet.**
```
cd EGE-UNet
```
Original EGE-UNet (baseline):
```
python train.py --model baseline --dataset isic18 --work-dir results/baseline
```
STAR with threshold-hinge rank loss (selected model):
```
python train.py --dataset isic18 --model star \
  --rank-loss --rank-loss-weight 0.05 --rank-loss-k 30 --rank-loss-margin 0.3 \
  --rank-foreground-threshold-weight 0.025 --rank-background-threshold-weight 0.025 \
  --work-dir results/star
```
Ablation runs (plain U-Net ladder and STAR with one detail removed) are in
`scripts/run_ablation_tables.sh`; the presets are listed in `python train.py --help`.

Use a new `--work-dir` for each run; if it already contains `checkpoints/latest.pth`, training resumes from it.

**3. Obtain the outputs.**
- After training, you could obtain the outputs in the `--work-dir` you passed (logs, checkpoints, output masks, `test_per_image_metrics.csv`).
