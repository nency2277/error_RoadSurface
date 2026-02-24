# Error RoadSurface Detection - YOLOv11

Hệ thống **phát hiện và phân loại lỗi mặt đường** sử dụng deep learning. Sử dụng YOLO11 để detect  lỗi mặt đường trong ảnh giao thông.

## Mục đích dự án

- Tự động phát hiện các loại hỏng hóc trên bề mặt đường
- Giúp cơ quan quản lý giao thông xác định khu vực cần sửa chữa
- Tiết kiệm chi phí đánh giá tình trạng mặt đường
- Nâng cao an toàn giao thông

---



### Frameworks & Libraries
- **YOLOv11**
- **PyTorch** 
- **CUDA 12.1** 
- **OpenCV**
- **scikit-learn** 
- **NumPy**
- **Python:** 3.11.11

---

## 📊 Dataset

### Thông tin Dataset (dataset_2)
**Thư mục:** `dataset_2/` chứa ảnh giao thông để phát hiện lỗi mặt đường

```
dataset_2/
├── data.yaml           # YOLO configuration file
├── images/
│   ├── train/         # 465 ảnh huấn luyện
│   ├── val/           # 99 ảnh validation  
│   └── test/          # 101 ảnh test
└── labels/            # YOLO format annotations
    ├── train/
    ├── val/
    └── test/
```

**Thống kê Dataset:**
- **Tổng ảnh:** 665 ảnh (465 train + 99 val + 101 test)
- **Train set:** 465 ảnh (70%)
- **Validation set:** 99 ảnh (15%)
- **Test set:** 101 ảnh (15%)
- **Kích thước ảnh:** 640x640 pixels
- **Định dạng label:** YOLO txt format (bounding boxes)
- **Classes:** 1 (Pothole detection)

### Class Information

| Class | Mô tả |
|-------|-------|
| **Pothole** | Lỗ hổng trên mặt đường - hư hỏng sâu, mất bề mặt |

**data.yaml config:**
```yaml
path: dataset_2
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: pothole
```

**Labels format:** Mỗi ảnh có file `.txt` tương ứng với format YOLO:
```
<class_id> <x_center> <y_center> <width> <height>
```
(Tất cả giá trị normalize từ 0-1)


## ⚙️ Tùy chỉnh Training

### Thay đổi số epochs
```python
n_epoch = 50  # Thay từ 100 thành 50
train(device, n_epoch, batch_size)
```

### Thay đổi batch size
```python
batch_size = 32  # Tăng batch size (cần GPU memory đủ)
train(device, n_epoch, batch_size)
```

### Dùng Nano model thay vì Small
```python
model1 = YOLO("yolo11n.pt")  # Thay từ yolo11s.pt
```



### 2. Dataset not found
- Kiểm tra `dataset_2/` tồn tại
- Kiểm tra `dataset_2/data.yaml` có chỉ đúng path

### 3. Model not found
```bash
# Tải lại weights
python -c "from ultralytics import YOLO; YOLO('yolo11s.pt')"
```

---


