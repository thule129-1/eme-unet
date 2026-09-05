# Hướng dẫn Soft-Decoupled LB-UNet

Tài liệu này hướng dẫn chuẩn bị soft region/boundary labels và huấn luyện
`SoftDecoupleLBUNet` được cài đặt trong `models/lbunet.py`.

## 1. Chuẩn bị môi trường

Kích hoạt virtual environment và bảo đảm SciPy đã được cài đặt:

```bash
source .venv/bin/activate
python -m pip install scipy
```

Các dependency còn lại giống EGE-UNet: PyTorch, torchvision, timm, einops,
tensorboardX, scikit-learn, matplotlib, Pillow và tqdm.

## 2. Chuẩn bị dataset

Ảnh và mask được ghép theo phần tên trước extension. Loader hỗ trợ cả hai kiểu
`123.jpg` ↔ `123.png` và naming convention chính thức của ISIC:
`ISIC_0000000.jpg` ↔ `ISIC_0000000_segmentation.png`. Mask đầu vào cần là mask
nhị phân, thông thường background bằng `0` và lesion bằng `255`.

Cấu trúc trước khi tạo soft labels:

```text
data/isic2017/
├── train/
│   ├── images/
│   └── masks/
└── val/
    ├── images/
    └── masks/
```

Repo cũng hỗ trợ cấu trúc tương tự cho `data/isic2018/`.

## 3. Tạo soft labels

Với ISIC 2017, chạy tại root của repo:

```bash
python scripts/generate_soft_labels.py \
  --data-path ./data/isic2017 \
  --splits train val
```

Với ISIC 2018:

```bash
python scripts/generate_soft_labels.py \
  --data-path ./data/isic2018 \
  --splits train val
```

Script thực hiện các bước sau cho từng mask:

1. Nhị phân hóa mask với threshold mặc định `0.5`.
2. Tính Euclidean distance từ mỗi foreground pixel tới background gần nhất.
3. Chuẩn hóa distance map về `[0, 1]` theo giá trị lớn nhất của từng ảnh.
4. Tạo `soft_region = mask * normalized_distance`.
5. Tạo `soft_boundary = mask - soft_region`.

Do đó `soft_region + soft_boundary` xấp xỉ mask gốc. Hai label được lưu dưới
dạng PNG 16-bit để hạn chế sai số lượng tử hóa.

Sau khi chạy, cấu trúc dataset sẽ là:

```text
data/isic2017/
├── train/
│   ├── images/
│   ├── masks/
│   ├── soft_regions/
│   └── soft_boundaries/
└── val/
    ├── images/
    ├── masks/
    ├── soft_regions/
    └── soft_boundaries/
```

Các file đã tồn tại sẽ được bỏ qua. Dùng `--overwrite` khi mask nguồn đã thay
đổi hoặc cần tạo lại toàn bộ labels:

```bash
python scripts/generate_soft_labels.py \
  --data-path ./data/isic2017 \
  --splits train val \
  --overwrite
```

Có thể thay threshold nhị phân hóa nếu mask nguồn không theo chuẩn thông
thường:

```bash
python scripts/generate_soft_labels.py \
  --data-path ./data/isic2017 \
  --splits train val \
  --threshold 0.5
```

Không resize hoặc augment riêng các thư mục soft label. Dataset loader sẽ áp
dụng cùng một phép flip, rotation và resize lên mask, region và boundary trong
lúc training để giữ chúng thẳng hàng.

## 4. Cấu hình model

Mở `configs/config_setting.py` và kiểm tra:

```python
network = 'soft_decouple_lbunet'
datasets = 'isic17'  # đổi thành 'isic18' nếu cần
```

Khi `network` là `soft_decouple_lbunet`, `use_soft_labels` tự động được bật.
Model dùng các feedback weights theo thứ tự decoder sâu nhất đến nông nhất:

```python
'region_feedback_weights': [0.1, 0.2, 0.3, 0.4, 0.5]
'boundary_feedback_weights': [0.025, 0.05, 0.1, 0.2, 0.3]
```

Mỗi decoder stage trả về ba prediction maps:

```text
(predicted soft region, predicted soft boundary, predicted segmentation)
```

Predicted segmentation được tạo bằng cách concat hai probability maps đầu
tiên, sau đó đi qua convolution `1x1` và sigmoid. Final segmentation head của
LB-UNet vẫn là output chính dùng để tính metric và inference.

## 5. Loss

Loss tại mỗi decoder stage là:

```text
BCE(region, soft_region)
+ BCE(boundary, soft_boundary)
+ BCE(stage_segmentation, mask)
+ Dice(stage_segmentation, mask)
```

Năm stage dùng weights `[0.1, 0.2, 0.3, 0.4, 0.5]` từ sâu đến nông. Final
segmentation sử dụng `BCE + Dice` với weight `1`.

Region và boundary không dùng Dice vì target của chúng là soft label, không
phải binary mask.

## 6. Kiểm tra trước khi train

Chạy test suite:

```bash
python -m pytest -q
```

Kết quả mong đợi là toàn bộ test pass. Dataset loader cũng sẽ dừng với thông
báo cụ thể nếu thiếu `soft_regions`, `soft_boundaries`, hoặc tên file không
khớp với mask.

Có thể kiểm tra một forward pass trên GPU:

```bash
python - <<'PY'
import torch
from models.lbunet import SoftDecoupleLBUNet

model = SoftDecoupleLBUNet().cuda().eval()
with torch.no_grad():
    stages, output = model(torch.randn(1, 3, 256, 256, device='cuda'))

print('number of stages:', len(stages))
print('maps per stage:', len(stages[0]))
print('final output:', output.shape)
PY
```

Output mong đợi:

```text
number of stages: 5
maps per stage: 3
final output: torch.Size([1, 1, 256, 256])
```

## 7. Training

Sau khi tạo đủ soft labels và chọn đúng dataset trong config:

```bash
python -u train.py
```

`-u` giúp log được ghi ngay lập tức, phù hợp khi chạy trong `tmux` hoặc trên
máy chủ từ xa.

Mỗi run tạo một thư mục timestamp mới dưới:

```text
results/soft_decouple_lbunet_<dataset>_<timestamp>/
├── checkpoints/
│   ├── latest.pth
│   └── best-epoch...pth
├── log/
├── outputs/
└── summary/
```

Validation/test metrics và ảnh output chỉ sử dụng final segmentation. Loss
validation vẫn bao gồm final loss và loss của cả năm decoder stages.

Checkpoint EGE-UNet hoặc LB-UNet gốc không thể load trực tiếp vào model mới do
prediction heads và state-dict keys đã thay đổi.

## 8. Chạy lại EGE-UNet baseline

Để quay lại baseline, đổi config thành:

```python
network = 'egeunet'
```

Khi đó dataset chỉ trả image và binary mask; các thư mục soft labels không được
sử dụng.

## 9. Lỗi thường gặp

### Thiếu soft labels

```text
Soft labels are required for split ...
```

Chạy lại script ở mục 3 với đúng `data_path` và đủ `train val`.

### Tên file không khớp

```text
Image/mask filenames do not match by stem
```

Bảo đảm image, mask, soft region và soft boundary thuộc cùng một sample. Hậu tố
`_segmentation` của mask/soft labels được loader tự động loại bỏ khi ghép tên.

### Chọn sai dataset

Nếu config chọn `isic17` nhưng labels được tạo trong `data/isic2018`, training
sẽ không tìm thấy dữ liệu. Giá trị `datasets` và đối số `--data-path` phải trỏ
tới cùng một dataset.
