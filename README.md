# U-Net Image Segmentation — Oxford-IIIT Pet

Dự án xây dựng và đánh giá các mô hình **U-Net cho bài toán phân đoạn ảnh nhị phân (binary image segmentation)** trên bộ dữ liệu Oxford-IIIT Pet. Mục tiêu là phân đoạn vùng thú cưng trong ảnh, đồng thời khảo sát sự đánh đổi giữa độ chính xác và tốc độ suy luận.

> **Trạng thái thực nghiệm:** Custom U-Net C là ứng viên ưu tiên tốc độ; MobileNetV3-U-Net D224 là ứng viên ưu tiên độ chính xác theo kết quả validation hiện có. Hai mô hình chưa được đánh giá trên cùng một tập test trong bảng tổng hợp, vì vậy không xem đây là phép so sánh trực tiếp về chất lượng tổng quát hóa.

## 1. Mục tiêu

- Xây dựng U-Net tùy chỉnh làm mô hình phân đoạn nền tảng.
- Khảo sát ảnh hưởng của kích thước ảnh đầu vào và data augmentation.
- Thử nghiệm MobileNetV3-Small pretrained làm encoder cho U-Net.
- So sánh chất lượng phân đoạn bằng Dice, IoU và Pixel Accuracy.
- Đo model-only inference latency trên GPU.
- Khảo sát threshold tuning và fine-tuning từ checkpoint tốt nhất.

Mục tiêu định hướng ban đầu là tiến gần Dice 0.95 và latency 1 ms/ảnh. Đây là mục tiêu thử nghiệm, không phải kết quả đã đạt được.

## 2. Dữ liệu

Dự án sử dụng **Oxford-IIIT Pet** thông qua `torchvision.datasets.OxfordIIITPet` với `target_types="segmentation"`.

Mask gốc là trimap có ba nhãn. Trong pipeline hiện tại, mask được chuyển thành nhị phân như sau:

- Nhãn `1`: foreground (thú cưng).
- Nhãn `2` và `3`: được gộp thành background.

Tập `trainval` được chia ngẫu nhiên thành train/validation theo tỷ lệ xấp xỉ 90/10 với seed cố định. Tập test chính thức được truy cập riêng.

### Tiền xử lý và augmentation

- Ảnh được chuyển sang RGB và resize về kích thước cấu hình.
- Ảnh dùng bilinear interpolation; mask dùng nearest-neighbor interpolation.
- MobileNetV3-U-Net dùng ImageNet normalization với mean `(0.485, 0.456, 0.406)` và std `(0.229, 0.224, 0.225)`.
- Augmentation hiện có: horizontal flip, rotation trong khoảng ±10°, brightness, contrast và saturation jitter.
- Các phép biến đổi hình học được áp dụng đồng bộ lên ảnh và mask; biến đổi màu chỉ áp dụng lên ảnh.

## 3. Kiến trúc mô hình

### Custom U-Net

U-Net encoder-decoder với các khối `DoubleConv` (Conv2D, BatchNorm, ReLU), MaxPool ở encoder, ConvTranspose2D ở decoder và skip connection giữa các tầng tương ứng. Số kênh cơ sở được điều chỉnh theo từng thí nghiệm.

### MobileNetV3-U-Net

MobileNetV3-Small pretrained trên ImageNet được sử dụng làm encoder. Decoder dạng U-Net kết hợp skip connection, các khối upsampling và separable convolution. Mô hình trả về logits một kênh; sigmoid và threshold được áp dụng ở bước tính metric/inference.

## 4. Hàm loss và metric

Hàm loss sử dụng kết hợp Binary Cross Entropy và Soft Dice Loss:

`Loss = 0.5 × BCEWithLogitsLoss + 0.5 × DiceLoss`

Các metric chính:

- **Dice:** đo mức độ trùng khớp giữa mask dự đoán và mask thực tế.
- **IoU:** tỷ lệ diện tích giao trên diện tích hợp.
- **Pixel Accuracy:** tỷ lệ pixel dự đoán đúng; chỉ số bổ sung do có thể bị ảnh hưởng bởi mất cân bằng foreground/background.

Dice và IoU được tính theo từng ảnh rồi lấy trung bình trên tập đánh giá. Threshold mặc định là `0.5`.

## 5. Kết quả thực nghiệm

### 5.1. Custom U-Net — kết quả trên test set

| Experiment | Input | Base channels | Test Dice | Test IoU | Pixel Accuracy | Median (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 160×160 | 16 | 0.8889 | 0.8125 | 0.9416 | 4.590 | 5.074 |
| A | 224×224 | 16 | 0.8913 | 0.8161 | 0.9431 | 5.049 | 7.356 |
| B | 128×128 | 8 | 0.8678 | 0.7820 | 0.9322 | 3.962 | 4.163 |
| C | 160×160 | 16 | **0.8969** | **0.8244** | **0.9462** | **4.436** | **4.607** |

Experiment C sử dụng horizontal flip, rotation và color augmentation. Trong các cấu hình Custom U-Net đã ghi nhận, C có Test Dice cao nhất và latency thấp hơn Baseline.

### 5.2. MobileNetV3-U-Net — kết quả trên validation set

| Experiment | Input | Best Validation Dice | Validation IoU | Median (ms) | P95 (ms) | Best threshold |
|---|---:|---:|---:|---:|---:|---:|
| D160 | 160×160 | 0.9142 | 0.8478 | 12.981 | 14.315 | 0.450* |
| D192 | 192×192 | 0.9196 | 0.8568 | 13.441 | 17.105 | 0.500 |
| D224 | 224×224 | **0.9241** | **0.8642** | 12.996 | 13.693 | 0.500 |

`*` D160 có Dice làm tròn 0.9142 ở cả một số threshold quanh 0.425–0.500; mức chênh lệch không đáng kể. Threshold 0.5 được giữ làm mặc định.

D224 là cấu hình MobileNetV3-U-Net có validation Dice cao nhất trong các thí nghiệm đã thực hiện. Fine-tuning D224 với learning rate thấp hơn không tạo ra cải thiện đáng kể nên D224 gốc được giữ làm checkpoint tốt nhất.

### Lưu ý khi đọc kết quả

- Bảng Custom U-Net báo cáo **test metrics**; bảng MobileNetV3-U-Net báo cáo **validation metrics**. Không so sánh trực tiếp hai nhóm Dice như thể chúng được đo trên cùng một tập.
- Tập test đã được sử dụng trong một số thử nghiệm Custom U-Net trong quá trình phát triển. Vì vậy, các kết quả test ở đây không còn là đánh giá hoàn toàn độc lập sau lựa chọn mô hình.
- Latency là **model-only latency**, không bao gồm đọc file ảnh, tiền xử lý CPU, post-processing hoặc hiển thị/lưu mask.
- Kết quả benchmark được đo trên NVIDIA RTX 4060 Laptop GPU, batch size 1, 50 warm-up iterations, 300 measured iterations, CUDA AMP FP16 và `channels_last`. Latency có thể thay đổi theo tải GPU, driver, phiên bản thư viện và điều kiện máy.

## 6. Kết luận thực nghiệm

- **Ứng viên ưu tiên tốc độ:** Custom U-Net C — Test Dice 0.8969, median latency 4.436 ms.
- **Ứng viên ưu tiên độ chính xác:** MobileNetV3-U-Net D224 — Validation Dice 0.9241, median latency 12.996 ms.
- Threshold search không cải thiện Dice đáng kể so với threshold 0.5.
- Fine-tuning D224 không cải thiện đáng kể kết quả; checkpoint D224 gốc được giữ lại.
- Mục tiêu Dice 0.95 và latency 1 ms/ảnh chưa đạt được trong các thí nghiệm hiện tại.

Hai mô hình trên được chọn theo định hướng sử dụng khác nhau. Cần đánh giá cả hai trên cùng một tập test chưa dùng để lựa chọn mô hình trước khi đưa ra kết luận cuối cùng về chênh lệch độ chính xác.

## 7. Cấu trúc dự án

```text
unet_oxford_pet/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── engine.py
│   ├── losses.py
│   ├── metrics.py
│   └── model.py
├── checkpoints/             # model weights; không commit mặc định
├── data/                    # dataset; không commit
├── runs/                    # logs/artifacts; không commit
├── train.py
├── evaluate.py
├── benchmark.py
├── threshold_search.py
├── finetune.py
├── requirements.txt         # nếu có
├── .gitignore
└── README.md
```

Tên hoặc vị trí một số script có thể khác tùy phiên bản làm việc trong repository.

## 8. Cài đặt và chạy

### Yêu cầu

- Python 3.
- PyTorch và Torchvision tương thích với môi trường CPU/CUDA.
- NumPy, Pillow và tqdm.
- GPU NVIDIA hỗ trợ CUDA được khuyến nghị để tái hiện benchmark đã báo cáo.

### Tạo môi trường

Ví dụ với Conda trên Windows PowerShell:

```powershell
conda create -n ai-env python=3.11 -y
conda activate ai-env
```

Cài PyTorch/Torchvision theo hướng dẫn phù hợp với phiên bản CUDA của máy. Sau đó cài các thư viện còn lại:

```powershell
python -m pip install numpy pillow tqdm
```

Nếu repository có `requirements.txt`, có thể cài các dependency được khai báo bằng:

```powershell
python -m pip install -r requirements.txt
```

### Huấn luyện MobileNetV3-U-Net

Điều chỉnh các thông số trong `src/config.py`, đặc biệt là `IMAGE_SIZE` và `EXPERIMENT_NAME`, trước mỗi thí nghiệm. Script `train.py` hiện tại khởi tạo `MobileNetV3UNet` và lưu checkpoint tốt nhất theo tên experiment.

```powershell
python train.py
```

Dataset sẽ được tải tự động bởi torchvision nếu chưa có trong thư mục dữ liệu cấu hình.

### Tìm threshold trên validation

```powershell
python threshold_search.py --checkpoint checkpoints/best_mobilenetv3_unet_224.pt
```

Threshold search chỉ sử dụng validation set. Không sử dụng test set để chọn threshold.

### Benchmark model-only latency

```powershell
python benchmark.py --checkpoint checkpoints/best_mobilenetv3_unet_224.pt --runs 300 --warmup 50
```

### Fine-tuning từ D224

```powershell
python finetune.py
```

Script mặc định nạp checkpoint D224 và lưu kết quả sang checkpoint riêng, không ghi đè checkpoint gốc.

### Đánh giá trên test set

```powershell
python evaluate.py --checkpoint checkpoints/best_mobilenetv3_unet_224.pt
```

Lưu ý: chỉ chạy lệnh này cho đánh giá cuối cùng sau khi đã cố định cấu hình và threshold. Kiểm tra `--help` nếu các tham số CLI trong phiên bản repository của bạn đã thay đổi.

## 9. Quản lý dữ liệu và checkpoint khi đưa lên GitHub

Không nên commit thư mục dataset (`data/`), log sinh ra (`runs/`) hoặc toàn bộ checkpoint thử nghiệm (`checkpoints/`) vào Git repository.

Mặc định, các thư mục này nên được thêm vào `.gitignore`. Nếu cần chia sẻ checkpoint cuối cùng, có thể phát hành như GitHub Release hoặc dùng Git LFS khi phù hợp. README và mã nguồn vẫn cần ghi rõ cấu hình để người khác có thể tái hiện thí nghiệm.

## 10. Hạn chế và hướng phát triển

- Chưa đạt mục tiêu Validation Dice 0.95.
- Chưa có phép so sánh cuối cùng giữa Custom U-Net C và MobileNetV3-U-Net D224 trên cùng một test set độc lập.
- Nên benchmark nhiều phiên độc lập để đánh giá độ ổn định của median và P95 latency.
- Nên đo end-to-end latency trên ảnh thực tế.
- Có thể phân tích lỗi vùng biên, đối tượng nhỏ và nền phức tạp trước khi thử các loss hoặc kiến trúc mới.

---

## Thông tin dự án

**Task:** Binary image segmentation  
**Dataset:** Oxford-IIIT Pet  
**Models:** Custom U-Net, MobileNetV3-Small U-Net  
**Primary metrics:** Dice, IoU, Pixel Accuracy, model-only latency
