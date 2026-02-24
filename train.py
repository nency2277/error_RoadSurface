import ultralytics
ultralytics.checks()
from ultralytics import YOLO
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import torch
from sklearn.metrics import precision_score, recall_score

# Định nghĩa đường dẫn tới file settings.json
settings_file_path = r'C:\Users\ADMIN\AppData\Roaming\Ultralytics\settings.json'

# Định nghĩa đường dẫn mới cho dataset
new_dataset_dir = r'D:\NCKH\Error_RoadSurface\codes\error_RoadSurface'

# Kiểm tra nếu file settings.json tồn tại
if os.path.exists(settings_file_path):
    # Mở và đọc file settings.json
    with open(settings_file_path, 'r') as file:
        settings = json.load(file)

    # Cập nhật giá trị của 'dataset_dir'
    settings['datasets_dir'] = new_dataset_dir

    # Ghi lại thay đổi vào file settings.json
    with open(settings_file_path, 'w') as file:
        json.dump(settings, file, indent=4)

def train(device, n_epoch, batch_size):
    model1 = YOLO("yolo11s.pt")
    model1.train(data="dataset_2/data.yaml",
        epochs=n_epoch,
        device=device,
        batch=batch_size,
        workers=0,
        lr0=0.001,        # Learning rate ban đầu giảm để cải thiện độ ổn định
        # lrf=0.01,          # Giảm tốc độ học cuối để tinh chỉnh tốt hơn
        imgsz=640,        # Tăng kích thước ảnh để cải thiện độ chính xác
        # weight_decay=0.0005,  # Trọng số phạt để tránh overfitting
        # momentum=0.937,       # Momentum để ổn định việc cập nhật
        project="my_pr",  # Thư mục chính để lưu trữ kết quả
        name="road_2_", # Tên thư mục con cho thí nghiệm cụ thể này
    )
def test_with_preloaded_data(models, data_path, device):
    print("Testing models with preloaded data...")

    for i, model in enumerate(models):
        print(f"\nEvaluating Model {i + 1}/{len(models)} in {device}...")

        results = model.val(
            data=data_path,  # Use preloaded dataset
            split="test",
            imgsz=640,
            device=device,  # Change to 'cuda:0' if GPU is available
            project="my_pr",
        )

        preprocess = results.speed['preprocess']
        inference = results.speed['inference']
        postprocess = results.speed['postprocess']
        total_time = sum([preprocess, inference, postprocess])
        # Print the test results
        print(f"Preprocess: {preprocess}, Inference: {inference}, Postprocess: {postprocess}, Total: {total_time}")
        # print(f"Average inference time per image: {inference_time:.2f} ms")
if __name__ == "__main__":
    # Load YOLOv11 models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"
    n_epoch = 100
    batch_size = 16
    data_path = "dataset_2/data.yaml"
    models = [
        YOLO("my_pr/road_2_2/weights/best.pt")
    ]

    # train(device, n_epoch, batch_size)

    test_with_preloaded_data(models, data_path, device)