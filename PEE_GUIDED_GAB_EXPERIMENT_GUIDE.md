# Hướng dẫn chạy PEE-guided GAB

Tài liệu này dành cho các thí nghiệm PEE-guided supervised edge attention và
hard boundary focal loss trên EGE-UNet.

Phần encoder, decoder, GHPA, segmentation head và deep supervision gốc được
giữ nguyên. Các tuỳ chọn mới nằm trong `configs/config_setting.py`.

## 1. Chuẩn bị môi trường

Từ thư mục gốc repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Cài PyTorch phù hợp với CUDA trên máy. Ví dụ với CUDA 12.8:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Cài các dependency còn lại:

```bash
python -m pip install timm einops tensorboardX numpy scipy scikit-learn tqdm matplotlib pillow
```

Kiểm tra GPU trước khi train:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

`train.py` hiện dùng `.cuda()`, vì vậy cần một bản PyTorch nhận được NVIDIA GPU.

## 2. Chuẩn bị dataset

Với cấu hình mặc định `datasets = 'isic17'`, dữ liệu cần có cấu trúc:

```text
data/isic2017/
├── train/
│   ├── images/
│   └── masks/
└── val/
    ├── images/
    └── masks/
```

Với ISIC 2018, đổi `datasets = 'isic18'` và đặt dữ liệu tại:

```text
data/isic2018/
├── train/
│   ├── images/
│   └── masks/
└── val/
    ├── images/
    └── masks/
```

Boundary ground truth không cần lưu thành file riêng. Trong lúc tính loss, code
tự binarize segmentation mask và tạo boundary band bằng:

```text
B = Dilate3x3(G) - Erode3x3(G)
```

## 3. Các tham số mới

Hai block cần chỉnh trong `configs/config_setting.py` là:

```python
model_config = {
    # Các tham số EGE-UNet gốc giữ nguyên.
    'pee_guided_attention': False,
    'pee_edge_channels': None,
}

edge_loss = {
    'supervise_edge_attention': False,
    'use_boundary_focal': False,
    'lambda_att': 0.1,
    'lambda_edge': 0.1,
    'gamma': 2.0,
    'boundary_kernel_size': 3,
    'attention_stages': (1, 2, 3, 4, 5),
}
```

Ý nghĩa:

- `pee_guided_attention`: bật PEE và residual boost `L * (1 + A_edge)` trong
  toàn bộ GAB.
- `pee_edge_channels=None`: PEE fuse về cùng số channel với low-level feature.
  Có thể đặt một số nhỏ hơn, ví dụ `8`, để giảm FLOPs.
- `supervise_edge_attention`: thêm BCE giữa `A_edge` và boundary ground truth.
- `use_boundary_focal`: thêm hard boundary focal loss trên output segmentation.
- `attention_stages`: chọn các GAB nhận auxiliary attention supervision. GAB1
  có resolution cao nhất, GAB5 sâu nhất.

Không thay đổi các tham số dataset, augmentation, optimizer, scheduler, batch
size, epoch và seed giữa các run trong cùng một bảng ablation.

## 4. Cấu hình bốn ablation

### Baseline — EGE-UNet gốc

```python
'pee_guided_attention': False,

'supervise_edge_attention': False,
'use_boundary_focal': False,
```

Baseline không tạo module PEE và dùng đúng `GT_BceDiceLoss` gốc.

### Exp A — PEE attention, không auxiliary loss

```python
'pee_guided_attention': True,

'supervise_edge_attention': False,
'use_boundary_focal': False,
```

PEE attention vẫn được học gián tiếp từ segmentation loss thông qua GAB.

### Exp B — PEE attention và attention supervision

```python
'pee_guided_attention': True,

'supervise_edge_attention': True,
'use_boundary_focal': False,
```

Loss sử dụng:

```text
L_total = L_seg + 0.1 * L_att
```

### Exp C — Mô hình đầy đủ

```python
'pee_guided_attention': True,

'supervise_edge_attention': True,
'use_boundary_focal': True,
```

Loss sử dụng:

```text
L_total = L_seg + 0.1 * L_att + 0.1 * L_edge
```

Trong đó `L_seg` vẫn là BCE + Dice cùng deep-supervision weights của EGE-UNet
gốc. `L_edge` chỉ lấy các pixel thuộc boundary band và dùng focal exponent
`gamma=2`.

Nếu chỉ muốn supervise các stage resolution cao, có thể thử:

```python
'attention_stages': (1, 2, 3),
```

Giữ giá trị này giống nhau giữa các run được đưa vào cùng một phép so sánh.

## 5. Kiểm tra trước khi train

Kiểm tra syntax:

```bash
python -m py_compile models/egeunet.py utils.py engine.py train.py configs/config_setting.py
```

Smoke test forward và loss trên CPU:

```bash
python - <<'PY'
import torch

from models.egeunet import EGEUNet
from utils import PEEGuidedEdgeLoss

model = EGEUNet(pee_guided_attention=True)
image = torch.randn(1, 3, 256, 256)
target = (torch.rand(1, 1, 256, 256) > 0.5).float()

deep_outputs, output, attentions = model(
    image,
    return_edge_attentions=True,
)
criterion = PEEGuidedEdgeLoss(
    lambda_att=0.1,
    lambda_edge=0.1,
    gamma=2.0,
    supervise_edge_attention=True,
    use_boundary_focal=True,
)
loss = criterion(deep_outputs, output, target, attentions)
loss.backward()

print('output:', output.shape)
print('attention:', {name: value.shape for name, value in attentions.items()})
print('loss:', loss.item())
print('components:', {name: value.item() for name, value in criterion.last_components.items()})
PY
```

Kỳ vọng:

- `output` có shape `[1, 1, 256, 256]`.
- Mỗi attention map có một channel.
- Có năm map từ `gab1` đến `gab5`.
- Forward và backward hoàn tất, loss hữu hạn.

## 6. Chạy training

Sau khi chọn một cấu hình ablation:

```bash
python train.py
```

Mỗi lần chạy tạo một thư mục mới dạng:

```text
results/egeunet_isic17_<timestamp>/
├── checkpoints/
├── log/
├── outputs/
└── summary/
```

Theo dõi loss bằng TensorBoard:

```bash
tensorboard --logdir results
```

Ngoài `loss` tổng, Exp B/C ghi các scalar:

```text
loss/seg
loss/att
loss/boundary_focal
loss/total
```

Không dùng checkpoint của một ablation để resume cho ablation khác. Khi bật
PEE, state dict có thêm các tham số PEE nên không tương thích strict với
checkpoint baseline.

## 7. Inference và đánh giá

Không cần boundary ground truth khi inference. Gọi model như EGE-UNet gốc:

```python
deep_outputs, probability = model(image)
```

PEE và edge attention vẫn chạy bên trong GAB, nhưng model không trả auxiliary
attention maps trừ khi truyền `return_edge_attentions=True`.

Hàm test trong `engine.py` chỉ báo cáo segmentation loss gốc và không tính
`L_att` hoặc hard boundary focal loss. Output cuối vẫn là probability map sau
sigmoid.

## 8. Quy trình ablation đề xuất

Với mỗi dataset và seed:

1. Chạy Baseline.
2. Chạy Exp A với cùng toàn bộ training settings.
3. Chạy Exp B.
4. Chạy Exp C.
5. Ghi checkpoint tốt nhất cùng mIoU, Dice/DSC, sensitivity và specificity.

Để giảm ảnh hưởng ngẫu nhiên, nên chạy tối thiểu ba seed, ví dụ `42`, `2024`
và `3407`, rồi báo cáo mean ± standard deviation cho từng ablation.
