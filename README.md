# Test SAM

Trong phần này em dùng SAM (Segment Anything Model của Meta, bản ViT-B) để phân đoạn ảnh trên đúng tập test của nhóm, rồi so kết quả với U-Net. Em không train lại SAM mà dùng luôn bản có sẵn, nên việc cần làm chỉ là cho nó dự đoán và tính IoU, Dice theo cùng cách tính bên U-Net để hai bên so sánh được với nhau.

Trong thư mục này có ba file. `sam_test.py` là code chạy test, `ket_qua_sam.txt` là bảng số liệu (cùng khuôn với `ket_qua_baseline.txt` của U-Net), còn `du_doan_sam.png` là hình minh họa gồm ảnh gốc, mask đáp án và kết quả của SAM.

## Cách chạy

Đặt `sam_test.py` cùng chỗ với `data_pipeline.py` (thư mục có `images`, `annotations`, `splits`), cài thư viện rồi chạy:

    pip install torch torchvision matplotlib scipy numpy pillow segment-anything
    python sam_test.py --checkpoint sam_vit_b_01ec64.pth

File `sam_vit_b_01ec64.pth` (khoảng 375 MB) em không đưa lên repo vì quá nặng, mọi người tải ở đây rồi để cạnh `sam_test.py`:
https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

Muốn chạy thử cho nhanh thì thêm `--limit 20` (20 ảnh đầu) hoặc `--ngau_nhien 400` (400 ảnh ngẫu nhiên). Trên GPU Colab em chạy hết tập test mất khoảng 29 phút, còn trên CPU mỗi ảnh mất khoảng 7 giây nên khá lâu.

## Cách đánh giá

SAM cần một gợi ý (prompt) để biết phải cắt vùng nào, nên em thử hai kiểu, cả hai đều lấy từ mask đáp án: một hộp bao quanh con vật, và một điểm nằm sâu bên trong con vật. IoU và Dice được tính trên từng ảnh rồi lấy trung bình, bỏ qua các pixel viền (giá trị 255) giống như bên U-Net.

Có 7 ảnh trong tập test mà mask không có pixel nào của con vật nên không tạo được gợi ý, em bỏ qua các ảnh này. Vì vậy SAM được tính trên 3662 ảnh, còn U-Net là 3669 ảnh.

## Kết quả

| | U-Net baseline | SAM (hộp) | SAM (1 điểm) |
|---|---|---|---|
| Test IoU | 0.8837 | 0.9013 | 0.6612 |
| Test Dice | 0.9289 | 0.9354 | 0.7318 |
| Số tham số (triệu) | 7.76 | 93.74 | 93.74 |
| Tốc độ (ms/ảnh) | 7.72 | 455.62 | 455.62 |

Khi có hộp thì SAM nhỉnh hơn U-Net một chút, nhưng nặng hơn khoảng 12 lần và chậm hơn khoảng 59 lần. Nếu chỉ cho một điểm thì SAM kém hơn U-Net khá nhiều. Qua ảnh minh họa, SAM vẽ viền gọn hơn U-Net nhưng ở vài ảnh có nền rối thì vẫn cắt thiếu phần đầu của con vật.

## Một vài lưu ý khi so sánh

Hộp và điểm được lấy từ mask đáp án, nghĩa là SAM đã biết trước con vật nằm ở đâu còn U-Net thì không, nên con số của SAM nghiêng về phía có lợi. SAM cũng được tính trên ảnh ở kích thước gốc, trong khi U-Net chạy ở 256x256. Tốc độ của SAM đo trên GPU của Colab, còn U-Net đo trên một GPU khác, vì thế tỉ lệ chậm hơn chỉ có ý nghĩa tương đối.
