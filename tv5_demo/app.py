"""
Demo so sánh phân đoạn ảnh: Ảnh gốc | Ground Truth | U-Net chuẩn | U-Net tối ưu | SAM
Chạy:  streamlit run app.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from streamlit_image_coordinates import streamlit_image_coordinates

# ====================== CẤU HÌNH ======================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"  # thư mục của TV1: images/, annotations/trimaps/, splits/
BASELINE_PATH = ROOT / "models" / "unet_baseline.pth"  # TV2
OPT_PATH = ROOT / "models" / "best_mobilenetv3_unet_224.pt"  # TV3 (D224)
SAM_PATH = ROOT / "models" / "sam_vit_b_01ec64.pth"  # TV4: sửa tên file nếu khác
SAM_TYPE = "vit_b"  # TV4: vit_b / vit_l / vit_h, phải khớp với checkpoint
THRESHOLD = 0.5
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, str(ROOT))  # để import được src.model của TV3


# ================= U-Net chuẩn của TV2 (giữ đúng tên lớp để nạp .pth) =================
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


# ====================== NẠP MODEL ======================
@st.cache_resource
def nap_baseline():
    model = BaselineUNet(base=32)
    ckpt = torch.load(BASELINE_PATH, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    return khoi_dong(model), 128


@st.cache_resource
def nap_toi_uu():
    from src.model import MobileNetV3UNet  # code của TV3

    ckpt = torch.load(OPT_PATH, map_location="cpu", weights_only=False)
    model = MobileNetV3UNet(in_channels=3, out_channels=1, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return khoi_dong(model), ckpt.get("image_size", 224)


def khoi_dong(model):
    model = model.to(DEVICE).eval()
    with torch.inference_mode():  # chạy thử 1 lần để lần đo thời gian đầu không bị chậm
        model(torch.zeros(1, 3, 128, 128, device=DEVICE))
    return model


# ====================== DỰ ĐOÁN & CHỈ SỐ ======================
def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def ms(a, b):
    return (b - a) * 1000


def du_doan(model, size, anh):
    """U-Net: trả về (mask bool cùng cỡ ảnh gốc, dict thời gian ms)."""
    t0 = time.perf_counter()
    x = TF.to_tensor(TF.resize(anh, [size, size], interpolation=InterpolationMode.BILINEAR))
    x = TF.normalize(x, MEAN, STD).unsqueeze(0).to(DEVICE)
    sync(); t1 = time.perf_counter()
    with torch.inference_mode():
        prob = torch.sigmoid(model(x))[0, 0]
    sync(); t2 = time.perf_counter()
    mask = (prob >= THRESHOLD).cpu().numpy().astype(np.uint8) * 255
    mask = np.array(Image.fromarray(mask).resize(anh.size, Image.Resampling.NEAREST)) > 0
    t3 = time.perf_counter()
    return mask, {"Tiền xử lý": ms(t0, t1), "Mô hình": ms(t1, t2), "Hậu xử lý": ms(t2, t3), "Tổng": ms(t0, t3), "Ghi chú": ""}


@st.cache_resource
def nap_sam():
    from segment_anything import SamPredictor, sam_model_registry  # pip install segment-anything

    sam = sam_model_registry[SAM_TYPE](checkpoint=str(SAM_PATH)).to(DEVICE).eval()
    predictor = SamPredictor(sam)
    with torch.no_grad():  # chạy thử 1 lần để lần đo đầu không bị chậm
        predictor.set_image(np.zeros((256, 256, 3), dtype=np.uint8))
        predictor.predict(box=np.array([10, 10, 200, 200]), multimask_output=False)
    return predictor


def lay_box_tu_gt(gt):
    """Box bao quanh vùng Ground Truth (giống cách TV4 tạo prompt khi benchmark)."""
    ys, xs = np.where(gt)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()]) if len(xs) else None


def chay_sam(anh, diem=None, box=None):
    """
    SAM (bản segment_anything của TV4). Ưu tiên box nếu có, không thì dùng 1 điểm bấm.
    Trả về (mask bool cùng cỡ ảnh gốc, dict thời gian ms), hoặc (None, None) nếu chưa có gợi ý.
    """
    if not SAM_PATH.exists() or (diem is None and box is None):
        return None, None
    predictor = nap_sam()
    t0 = time.perf_counter()
    arr = np.array(anh)
    sync(); t1 = time.perf_counter()
    with torch.no_grad():
        predictor.set_image(arr)  # image encoder (phần nặng nhất)
        sync(); t2 = time.perf_counter()
        if box is not None:
            m, _, _ = predictor.predict(box=box, multimask_output=False)
        else:
            m, _, _ = predictor.predict(
                point_coords=np.array([diem]), point_labels=np.array([1]), multimask_output=False
            )
    sync(); t3 = time.perf_counter()
    return m[0], {
        "Tiền xử lý": ms(t0, t1), "Mô hình": ms(t1, t3), "Hậu xử lý": 0.0, "Tổng": ms(t0, t3),
        "Ghi chú": f"encoder {ms(t1, t2):.0f} ms + decoder {ms(t2, t3):.0f} ms",
    }


def chi_so(pred, gt):
    inter = (pred & gt).sum()
    iou = (inter + 1e-6) / ((pred | gt).sum() + 1e-6)
    dice = (2 * inter + 1e-6) / (pred.sum() + gt.sum() + 1e-6)
    return iou, dice


# ====================== HIỂN THỊ ======================
def ve_mask(mask, anh, phu):
    if not phu:
        return Image.fromarray(mask.astype(np.uint8) * 255)
    arr = np.array(anh).copy()
    arr[mask] = (0.5 * arr[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    return Image.fromarray(arr)


def cot(tieu_de, kq, anh, phu, gt=None):
    st.markdown(f"**{tieu_de}**")
    mask, t = kq if kq else (None, None)
    if mask is None:
        st.info("Chưa có kết quả: hãy bấm điểm lên ảnh ở Bước 1 (hoặc chọn prompt Box), và kiểm tra file SAM trong models/")
        return
    st.image(ve_mask(mask, anh, phu), use_container_width=True)
    dong = f"Mô hình {t['Mô hình']:.1f} ms | Tổng {t['Tổng']:.1f} ms"
    if gt is not None:
        iou, dice = chi_so(mask, gt)
        dong = f"IoU {iou:.3f} | Dice {dice:.3f} | " + dong
    st.caption(dong)


# ====================== GIAO DIỆN ======================
st.set_page_config(page_title="So sánh U-Net và SAM", layout="wide")
st.title("So sánh phân đoạn ảnh: U-Net và SAM (Oxford-IIIT Pet)")

TEN_MODEL = ["U-Net chuẩn", "U-Net tối ưu (D224)", "SAM"]
with st.sidebar:
    st.header("Tùy chọn")
    data_dir = Path(st.text_input("Thư mục dữ liệu (TV1)", str(DATA_DIR)))
    nguon = st.radio("Nguồn ảnh", ["Ảnh trong tập test", "Tải ảnh lên"])
    che_do = st.radio("Chế độ", ["So sánh tất cả", "Chạy một model"])
    model_chon = st.selectbox("Model", TEN_MODEL) if che_do == "Chạy một model" else ""
    kieu_sam = st.radio(
        "Prompt cho SAM",
        ["Điểm bấm (tương tác)", "Box từ Ground Truth (như benchmark của TV4)"],
    )
    phu = st.checkbox("Phủ mask lên ảnh gốc", value=False)
    st.caption(f"Thiết bị: {DEVICE}")


def can(ten):  # model này có cần chạy trong chế độ hiện tại không
    return che_do == "So sánh tất cả" or model_chon == ten


for duong_dan in (BASELINE_PATH, OPT_PATH):
    if not duong_dan.exists():
        st.error(f"Không tìm thấy file model: {duong_dan}")
        st.stop()

gt = None
if nguon == "Ảnh trong tập test":
    ds_test = (data_dir / "splits" / "test.txt")
    if not ds_test.exists():
        st.error(f"Không tìm thấy {ds_test}. Hãy kiểm tra thư mục dữ liệu ở thanh bên.")
        st.stop()
    ten_all = ds_test.read_text(encoding="utf-8").split()
    loai = st.sidebar.selectbox("Lọc theo loài", ["Tất cả", "Mèo", "Chó"])
    if loai == "Mèo":  # trong Oxford Pet, tên giống mèo viết hoa chữ đầu
        ten_all = [t for t in ten_all if t[0].isupper()]
    elif loai == "Chó":
        ten_all = [t for t in ten_all if t[0].islower()]
    ten = st.sidebar.selectbox("Chọn ảnh", sorted(ten_all))
    anh = Image.open(data_dir / "images" / f"{ten}.jpg").convert("RGB")
    trimap = np.array(Image.open(data_dir / "annotations" / "trimaps" / f"{ten}.png"))
    gt = trimap == 1  # 1 = con vật; 2, 3 = nền/viền (giống cách tính của TV2)
else:
    file = st.sidebar.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
    if file is None:
        st.info("Hãy tải một ảnh lên ở thanh bên.")
        st.stop()
    anh = Image.open(file).convert("RGB")

# Bước 1: bấm điểm gợi ý cho SAM (chỉ khi có dùng SAM)
diem = None
if can("SAM"):
    st.markdown("**Bước 1.** Bấm vào con vật để đặt điểm gợi ý cho SAM (U-Net tự chạy, không cần điểm).")
    rong_hien = 360
    anh_nho = anh.resize((rong_hien, int(anh.height * rong_hien / anh.width)))
    bam = streamlit_image_coordinates(anh_nho, key=f"click_{nguon}_{anh.size}")
    if bam:
        diem = (int(bam["x"] * anh.width / bam["width"]), int(bam["y"] * anh.height / bam["height"]))
        st.caption(f"Điểm đã chọn: {diem}")

# Bước 2: chạy các model cần thiết
st.markdown("**Bước 2.** Kết quả" + (" so sánh" if che_do == "So sánh tất cả" else f": {model_chon}"))
kq = {}
if can("U-Net chuẩn"):
    m, size = nap_baseline()
    kq["U-Net chuẩn"] = du_doan(m, size, anh)
if can("U-Net tối ưu (D224)"):
    m, size = nap_toi_uu()
    kq["U-Net tối ưu (D224)"] = du_doan(m, size, anh)
if can("SAM"):
    box = lay_box_tu_gt(gt) if (gt is not None and kieu_sam.startswith("Box")) else None
    kq["SAM"] = chay_sam(anh, diem, box)

if che_do == "So sánh tất cả":
    c = st.columns(5)
    with c[0]:
        st.markdown("**Ảnh gốc**")
        st.image(anh, use_container_width=True)
    with c[1]:
        st.markdown("**Ground Truth**")
        if gt is None:
            st.info("Ảnh tải lên không có nhãn")
        else:
            st.image(ve_mask(gt, anh, phu), use_container_width=True)
    for k, ten_cot in zip((2, 3, 4), TEN_MODEL):
        with c[k]:
            cot(ten_cot, kq.get(ten_cot), anh, phu, gt)
else:  # chạy một model: ảnh vào, (nhãn thật), ảnh ra
    c = st.columns(3 if gt is not None else 2)
    with c[0]:
        st.markdown("**Ảnh đầu vào**")
        st.image(anh, use_container_width=True)
    if gt is not None:
        with c[1]:
            st.markdown("**Ground Truth**")
            st.image(ve_mask(gt, anh, phu), use_container_width=True)
    with c[-1]:
        cot(f"Kết quả: {model_chon}", kq.get(model_chon), anh, phu, gt)

# Thời gian xử lý chi tiết
hang = [
    {"Model": ten_m, **{k: (f"{v:.1f}" if isinstance(v, float) else v) for k, v in r[1].items()}}
    for ten_m, r in kq.items() if r and r[1]
]
if hang:
    st.markdown("**Thời gian xử lý (ms)**")
    st.table(hang)
    st.caption(
        "Tiền xử lý = đọc/đổi cỡ/chuẩn hóa ảnh; Mô hình = suy luận (SAM gồm cả image encoder); "
        "Hậu xử lý = ngưỡng và đưa mask về cỡ ảnh gốc. Đo trên cùng một máy, các model đã được chạy thử trước."
    )
