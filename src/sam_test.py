import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_pipeline as dp
from segment_anything import sam_model_registry, SamPredictor

MODES = ["box", "point"]


def lay_prompt(mask):
    fg = mask == 1
    if not fg.any():
        return None, None
    ys, xs = np.where(fg)
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
    y, x = np.unravel_index(distance_transform_edt(fg).argmax(), fg.shape)
    return box, np.array([[x, y]])


def du_doan(predictor, anh, box, diem):
    predictor.set_image(anh)
    m_box, _, _ = predictor.predict(box=box, multimask_output=False)
    m_diem, _, _ = predictor.predict(
        point_coords=diem, point_labels=np.array([1]), multimask_output=False)
    return {"box": m_box[0], "point": m_diem[0]}


def iou_dice(pred, mask, eps=1e-6):
    hop_le = mask != 255
    p = pred & hop_le
    t = (mask == 1) & hop_le
    inter = (p & t).sum()
    tong_p, tong_t = p.sum(), t.sum()
    iou = (inter + eps) / (tong_p + tong_t - inter + eps)
    dice = (2 * inter + eps) / (tong_p + tong_t + eps)
    return float(iou), float(dice)


def do_toc_do(predictor, anh, box, device, so_lan=20):
    for _ in range(3):
        predictor.set_image(anh)
        predictor.predict(box=box, multimask_output=False)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(so_lan):
        predictor.set_image(anh)
        predictor.predict(box=box, multimask_output=False)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / so_lan * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model_type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ngau_nhien", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()

    device = args.device
    out = Path(args.out_dir)
    print("May dang dung:", device)

    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint).to(device)
    sam.eval()
    predictor = SamPredictor(sam)
    so_tham_so = sum(p.numel() for p in sam.parameters()) / 1e6
    print(f"SAM {args.model_type}: {so_tham_so:.2f} trieu tham so")

    ds_test = sorted(dp.CAC_TAP["test"])
    if args.ngau_nhien:
        rng = np.random.RandomState(args.seed)
        chon = rng.choice(len(ds_test), size=min(args.ngau_nhien, len(ds_test)), replace=False)
        ds_test = [ds_test[i] for i in sorted(chon)]
    elif args.limit:
        ds_test = ds_test[:args.limit]
    print("So anh test:", len(ds_test))

    iou_ds = {m: [] for m in MODES}
    dice_ds = {m: [] for m in MODES}
    mau_hinh = []
    bo_qua = 0
    anh_toc_do, box_toc_do = None, None

    t0 = time.time()
    for i, ten in enumerate(ds_test):
        anh, mask = dp.nap_mau(ten, tap="test", nhanh="sam")
        box, diem = lay_prompt(mask)
        if box is None:
            bo_qua += 1
            continue
        if anh_toc_do is None:
            anh_toc_do, box_toc_do = anh, box

        with torch.no_grad():
            kq = du_doan(predictor, anh, box, diem)
        for m in MODES:
            iou, dice = iou_dice(kq[m], mask)
            iou_ds[m].append(iou)
            dice_ds[m].append(dice)
        if len(mau_hinh) < 4:
            mau_hinh.append((anh, mask, kq))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(ds_test)} anh | IoU box {np.mean(iou_ds['box']):.4f}"
                  f" | IoU point {np.mean(iou_ds['point']):.4f}")
    thoi_gian = (time.time() - t0) / 60

    with torch.no_grad():
        ms_moi_anh = do_toc_do(predictor, anh_toc_do, box_toc_do, device)

    ket_qua = [
        ("Thiet bi", device),
        ("Mo hinh", f"SAM {args.model_type} (khong train, zero-shot)"),
        ("So anh test", len(iou_ds["box"])),
        ("Anh bo qua (khong co vat the)", bo_qua),
        ("Kich thuoc anh", "goc (khong resize)"),
        ("Pixel vien (255)", "bo qua khi tinh metric"),
        ("So tham so (trieu)", f"{so_tham_so:.2f}"),
        ("Thoi gian chay test (phut)", f"{thoi_gian:.2f}"),
        ("Test IoU (prompt box)", f"{np.mean(iou_ds['box']):.4f}"),
        ("Test Dice (prompt box)", f"{np.mean(dice_ds['box']):.4f}"),
        ("Test IoU (prompt 1 diem)", f"{np.mean(iou_ds['point']):.4f}"),
        ("Test Dice (prompt 1 diem)", f"{np.mean(dice_ds['point']):.4f}"),
        ("Toc do du doan (ms/anh, gom encoder)", f"{ms_moi_anh:.2f}"),
    ]
    print("\n===== BANG SO LIEU SAM =====")
    with open(out / "ket_qua_sam.txt", "w", encoding="utf-8") as f:
        for ten, gia_tri in ket_qua:
            dong = f"{ten}: {gia_tri}"
            print(dong)
            f.write(dong + "\n")
    print("Da luu ket_qua_sam.txt")

    fig, axes = plt.subplots(len(mau_hinh), 4, figsize=(12, 3 * len(mau_hinh)), squeeze=False)
    for i, (anh, mask, kq) in enumerate(mau_hinh):
        cac = [(anh, "Anh goc", None),
               ((mask == 1).astype(float), "Ground Truth", "gray"),
               (kq["box"].astype(float), "SAM (box)", "gray"),
               (kq["point"].astype(float), "SAM (1 diem)", "gray")]
        for j, (img, tieu_de, cmap) in enumerate(cac):
            axes[i, j].imshow(img, cmap=cmap)
            axes[i, j].set_title(tieu_de)
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(out / "du_doan_sam.png", dpi=150)
    plt.close()
    print("Da luu du_doan_sam.png")


if __name__ == "__main__":
    main()
