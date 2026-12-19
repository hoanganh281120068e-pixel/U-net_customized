"""
model_hooks.py: NƠI CÁC THÀNH VIÊN GẮN CODE MODEL VÀO (giao diện app_tk.py chỉ gọi các hàm ở đây).

Mỗi hàm nhận ảnh PIL RGB và trả về (mask, thoi_gian):
  - mask: mảng bool (cao x rộng) cùng kích thước ảnh gốc, True = con vật; hoặc None nếu chưa chạy được
  - thoi_gian: dict ms gồm "Tiền xử lý", "Mô hình", "Hậu xử lý", "Tổng" (và tùy chọn "Ghi chú")
Muốn đổi cách chạy model thì sửa đúng hàm của mình, giữ nguyên chữ ký hàm.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # để import được src.model của TV3
BASELINE_PATH = ROOT / "models" / "unet_baseline.pth"            # TV2
OPT_PATH = ROOT / "models" / "best_mobilenetv3_unet_224.pt"      # TV3 (D224)
SAM_PATH = ROOT / "models" / "sam_vit_b_01ec64.pth"              # TV4
SAM_TYPE = "vit_b"
THRESHOLD = 0.5
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CACHE = {}  # model chỉ nạp một lần


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ------------------------------------------------------------------ TV2: U-Net chuẩn
class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class BaselineUNet(nn.Module):
    def __init__(self, in_c=3, out_c=1, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.e1, self.e2 = DoubleConv(in_c, base), DoubleConv(base, base * 2)
        self.e3, self.e4 = DoubleConv(base * 2, base * 4), DoubleConv(base * 4, base * 8)
        self.bot = DoubleConv(base * 8, base * 16)
        self.up4, self.d4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2), DoubleConv(base * 16, base * 8)
        self.up3, self.d3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2), DoubleConv(base * 8, base * 4)
        self.up2, self.d2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2), DoubleConv(base * 4, base * 2)
        self.up1, self.d1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2), DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_c, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        x = self.up4(self.bot(self.pool(x4)))
        x = self.d4(torch.cat([x4, x], 1))
        x = self.d3(torch.cat([x3, self.up3(x)], 1))
        x = self.d2(torch.cat([x2, self.up2(x)], 1))
        x = self.d1(torch.cat([x1, self.up1(x)], 1))
        return self.out(x)



def _unet_infer(model, size, anh):
    """Chạy một mạng U-Net (ngõ ra 1 kênh logits) và đo thời gian từng bước."""
    t0 = time.perf_counter()
    x = TF.to_tensor(TF.resize(anh, [size, size], interpolation=InterpolationMode.BILINEAR))
    x = TF.normalize(x, MEAN, STD).unsqueeze(0).to(DEVICE)
    _sync(); t1 = time.perf_counter()
    with torch.inference_mode():
        prob = torch.sigmoid(model(x))[0, 0]
    _sync(); t2 = time.perf_counter()
    mask = (prob >= THRESHOLD).cpu().numpy().astype(np.uint8) * 255
    mask = np.array(Image.fromarray(mask).resize(anh.size, Image.Resampling.NEAREST)) > 0
    t3 = time.perf_counter()
    return mask, {"Tiền xử lý": (t1 - t0) * 1000, "Mô hình": (t2 - t1) * 1000,
                  "Hậu xử lý": (t3 - t2) * 1000, "Tổng": (t3 - t0) * 1000}


def _warmup(model, size):
    with torch.inference_mode():
        model(torch.zeros(1, 3, size, size, device=DEVICE))
    return model


def chay_unet_chuan(anh):
    if "unet_chuan" not in _CACHE:
        m = BaselineUNet(base=32)
        m.load_state_dict(torch.load(BASELINE_PATH, map_location="cpu"))
        _CACHE["unet_chuan"] = _warmup(m.to(DEVICE).eval(), 128)
    return _unet_infer(_CACHE["unet_chuan"], 128, anh)


# ------------------------------------------------------------------ TV3: U-Net tối ưu (MobileNetV3-U-Net D224)
def chay_unet_toi_uu(anh):
    if "unet_opt" not in _CACHE:
        from src.model import MobileNetV3UNet  # code của TV3
        ckpt = torch.load(OPT_PATH, map_location="cpu", weights_only=False)
        m = MobileNetV3UNet(in_channels=3, out_channels=1, pretrained=False)
        m.load_state_dict(ckpt["model_state"])
        size = ckpt.get("image_size", 224)
        _CACHE["unet_opt"] = (_warmup(m.to(DEVICE).eval(), size), size)
    model, size = _CACHE["unet_opt"]
    return _unet_infer(model, size, anh)


# ------------------------------------------------------------------ TV4: SAM (segment_anything, ViT-B)
def chay_sam(anh, diem=None, box=None):
    """diem: (x, y) theo pixel ảnh gốc; box: (x1, y1, x2, y2). Ưu tiên box nếu có cả hai."""
    if diem is None and box is None:
        return None, None
    if "sam" not in _CACHE:
        from segment_anything import SamPredictor, sam_model_registry  # pip install segment-anything
        sam = sam_model_registry[SAM_TYPE](checkpoint=str(SAM_PATH)).to(DEVICE).eval()
        p = SamPredictor(sam)
        with torch.no_grad():  # chạy thử để lần đo đầu không bị chậm
            p.set_image(np.zeros((256, 256, 3), dtype=np.uint8))
            p.predict(box=np.array([10, 10, 200, 200]), multimask_output=False)
        _CACHE["sam"] = p
    p = _CACHE["sam"]
    t0 = time.perf_counter()
    arr = np.array(anh)
    _sync(); t1 = time.perf_counter()
    with torch.no_grad():
        p.set_image(arr)  # image encoder (phần nặng nhất)
        _sync(); t2 = time.perf_counter()
        if box is not None:
            m, _, _ = p.predict(box=np.array(box), multimask_output=False)
        else:
            m, _, _ = p.predict(point_coords=np.array([diem]), point_labels=np.array([1]),
                                multimask_output=False)
    _sync(); t3 = time.perf_counter()
    return m[0], {"Tiền xử lý": (t1 - t0) * 1000, "Mô hình": (t3 - t1) * 1000, "Hậu xử lý": 0.0,
                  "Tổng": (t3 - t0) * 1000,
                  "Ghi chú": f"encoder {(t2 - t1) * 1000:.0f} ms + decoder {(t3 - t2) * 1000:.0f} ms"}


# Danh sách model hiển thị trên giao diện: tên -> (hàm chạy, có dùng gợi ý điểm/hộp không)
MODELS = {
    "U-Net chuẩn": (chay_unet_chuan, False),
    "U-Net tối ưu (D224)": (chay_unet_toi_uu, False),
    "SAM": (chay_sam, True),
}
