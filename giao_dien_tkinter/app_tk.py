"""
Giao diện Tkinter cơ bản: chọn ảnh, chọn model, chạy, xem kết quả và bảng thời gian.
Chạy:  python app_tk.py     (cần thư mục models/ và src/ cạnh file này, xem model_hooks.py)
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

import model_hooks as mh

KHUNG = 360  # cạnh tối đa của khung hiển thị ảnh (px)
TAT_CA = "Tất cả (so sánh)"


def chi_so(pred, gt):
    inter = (pred & gt).sum()
    iou = (inter + 1e-6) / ((pred | gt).sum() + 1e-6)
    dice = (2 * inter + 1e-6) / (pred.sum() + gt.sum() + 1e-6)
    return iou, dice


def ve_mask(mask, anh, phu):
    if not phu:
        return Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")
    arr = np.array(anh).copy()
    arr[mask] = (0.5 * arr[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    return Image.fromarray(arr)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("So sánh phân đoạn ảnh: U-Net và SAM")
        self.anh = self.gt = self.diem = self.box = None
        self.scale = 1.0
        self.keep = []  # giữ tham chiếu ảnh để Tkinter không xóa

        top = ttk.Frame(self, padding=6); top.pack(fill="x")
        ttk.Button(top, text="Chọn ảnh...", command=self.chon_anh).pack(side="left")
        ttk.Button(top, text="Chọn nhãn thật (tùy chọn)...", command=self.chon_gt).pack(side="left", padx=4)
        ttk.Label(top, text="Model:").pack(side="left", padx=(12, 2))
        self.cb = ttk.Combobox(top, values=list(mh.MODELS) + [TAT_CA], state="readonly", width=20)
        self.cb.set(TAT_CA); self.cb.pack(side="left")
        self.phu = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Phủ mask lên ảnh", variable=self.phu).pack(side="left", padx=8)
        ttk.Button(top, text="Chạy", command=self.chay).pack(side="left")
        self.tt = ttk.Label(top, text=f"Thiết bị: {mh.DEVICE}"); self.tt.pack(side="right")

        mid = ttk.Frame(self, padding=6); mid.pack()
        left = ttk.LabelFrame(mid, text="Ảnh vào (SAM: bấm = điểm, kéo = hộp bao)", padding=4)
        left.grid(row=0, column=0, sticky="n")
        self.cv = tk.Canvas(left, width=KHUNG, height=KHUNG, bg="#dddddd", cursor="crosshair")
        self.cv.pack()
        self.cv.bind("<ButtonPress-1>", self.bam); self.cv.bind("<B1-Motion>", self.keo)
        self.cv.bind("<ButtonRelease-1>", self.nha)
        self.slots = []
        for k in range(3):  # tối đa 3 kết quả (một model hoặc cả ba)
            f = ttk.LabelFrame(mid, text="Kết quả", padding=4); f.grid(row=0, column=k + 1, sticky="n", padx=4)
            im = ttk.Label(f); im.pack()
            info = ttk.Label(f, text="", wraplength=KHUNG); info.pack()
            self.slots.append((f, im, info))

        cols = ("Model", "Tiền xử lý", "Mô hình", "Hậu xử lý", "Tổng", "Ghi chú")
        self.tv = ttk.Treeview(self, columns=cols, show="headings", height=4)
        for c in cols:
            self.tv.heading(c, text=c + ("" if c in ("Model", "Ghi chú") else " (ms)"))
            self.tv.column(c, width=170 if c in ("Model", "Ghi chú") else 110, anchor="center")
        self.tv.pack(fill="x", padx=6, pady=6)

    # ---- nạp ảnh / nhãn
    def chon_anh(self):
        p = filedialog.askopenfilename(filetypes=[("Ảnh", "*.jpg *.jpeg *.png")])
        if not p:
            return
        self.anh = Image.open(p).convert("RGB"); self.diem = self.box = None
        self.scale = max(self.anh.width, self.anh.height) / KHUNG
        w, h = int(self.anh.width / self.scale), int(self.anh.height / self.scale)
        self.tk_anh = ImageTk.PhotoImage(self.anh.resize((w, h)))
        self.cv.delete("all"); self.cv.create_image(0, 0, anchor="nw", image=self.tk_anh)

    def chon_gt(self):
        p = filedialog.askopenfilename(filetypes=[("Mask", "*.png")])
        if p:
            a = np.array(Image.open(p))
            self.gt = (a == 1) if a.max() <= 3 else (a > 127)  # trimap (1 = con vật) hoặc mask nhị phân

    # ---- gợi ý cho SAM trên canvas
    def bam(self, e):
        self.x0, self.y0 = e.x, e.y

    def keo(self, e):
        self.cv.delete("tam"); self.cv.create_rectangle(self.x0, self.y0, e.x, e.y, outline="red", tags="tam")

    def nha(self, e):
        if self.anh is None:
            return
        self.cv.delete("tam")
        if abs(e.x - self.x0) < 5 and abs(e.y - self.y0) < 5:  # bấm = điểm
            self.diem, self.box = (int(e.x * self.scale), int(e.y * self.scale)), None
            self.cv.create_oval(e.x - 4, e.y - 4, e.x + 4, e.y + 4, fill="red", tags="tam")
        else:  # kéo = hộp bao
            xs, ys = sorted([self.x0, e.x]), sorted([self.y0, e.y])
            self.box = tuple(int(v * self.scale) for v in (xs[0], ys[0], xs[1], ys[1])); self.diem = None
            self.cv.create_rectangle(xs[0], ys[0], xs[1], ys[1], outline="red", width=2, tags="tam")

    # ---- chạy model
    def chay(self):
        if self.anh is None:
            messagebox.showwarning("Thiếu ảnh", "Hãy chọn ảnh trước."); return
        ten = self.cb.get()
        ds = list(mh.MODELS) if ten == TAT_CA else [ten]
        self.tt.config(text="Đang chạy (lần đầu nạp model sẽ lâu)..."); self.update_idletasks()
        self.tv.delete(*self.tv.get_children()); self.keep.clear()
        for k, (f, im, info) in enumerate(self.slots):
            f.config(text="Kết quả"); im.config(image=""); info.config(text="")
        for k, t in enumerate(ds):
            f, im, info = self.slots[k]; f.config(text=t)
            fn, dung_goi_y = mh.MODELS[t]
            try:
                mask, tm = fn(self.anh, self.diem, self.box) if dung_goi_y else fn(self.anh)
            except Exception as ex:  # thiếu file model, thiếu thư viện...
                info.config(text=f"Lỗi: {ex}"); continue
            if mask is None:
                info.config(text="Hãy bấm điểm hoặc kéo hộp bao lên ảnh vào."); continue
            ra = ve_mask(mask, self.anh, self.phu.get())
            ra.thumbnail((KHUNG, KHUNG)); pic = ImageTk.PhotoImage(ra); self.keep.append(pic)
            im.config(image=pic)
            dong = ""
            if self.gt is not None and self.gt.shape == mask.shape:
                iou, dice = chi_so(mask, self.gt); dong = f"IoU {iou:.3f} | Dice {dice:.3f}"
            info.config(text=dong)
            self.tv.insert("", "end", values=(t, *(f"{tm[c]:.1f}" for c in ("Tiền xử lý", "Mô hình", "Hậu xử lý", "Tổng")),
                                              tm.get("Ghi chú", "")))
        self.tt.config(text=f"Thiết bị: {mh.DEVICE}")


if __name__ == "__main__":
    App().mainloop()
