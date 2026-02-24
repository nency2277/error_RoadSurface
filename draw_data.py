import numpy as np
import matplotlib.pyplot as plt
import glob
from collections import Counter
import yaml

def analytics(result):
    # Lấy danh sách các lớp từ result
    classes = list(result["train"]["classes"].keys())  # Giả sử tất cả các lớp giống nhau trong các dataset

    # Khởi tạo danh sách giá trị cho train, val, test
    train_values = []
    val_values = []
    test_values = []

    # Lấy dữ liệu từ result
    for class_name in classes:
        train_values.append(result["train"]["classes"].get(class_name, 0))
        val_values.append(result["valid"]["classes"].get(class_name, 0))
        test_values.append(result["test"]["classes"].get(class_name, 0))

    # Thiết lập vị trí cho các cột
    x = np.arange(len(classes))  # Vị trí trên trục x
    width = 0.32  # Độ rộng của mỗi cột

    # Vẽ biểu đồ
    fig, ax = plt.subplots(figsize=(10, 6))
    bars_train = ax.bar(x - width, train_values, width, label='Train', color='b')
    bars_val = ax.bar(x, val_values, width, label='Val', color='g')
    bars_test = ax.bar(x + width, test_values, width, label='Test', color='r')

    # Gán tên trục x và y
    ax.set_xlabel('Các loại lỗi mặt đường')
    ax.set_ylabel('Số lượng đối tượng')
    ax.set_title('Training, Validation, and Test số lượng đối tượng mỗi lớp')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)  # Đặt tên cho các lớp trên trục x
    ax.legend()
    # Ghi số lượng lên trên các cột
    for bars in [bars_train, bars_val, bars_test]:
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, yval + 2,  # Vị trí text
                    int(yval),  # Số lượng
                    ha='center', va='bottom', fontsize=10)  # Căn giữa và đặt vị trí

    # Hiển thị biểu đồ
    plt.show()

def data(data_path):
    result = {}

    # Đọc file YAML để lấy danh sách class
    with open(f"{data_path}/data.yaml", "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    class_names = data.get("names", [])  # Lấy danh sách tên class

    # Các thư mục con cần kiểm tra
    data_paths = ["test", "train", "valid"]

    for data_set in data_paths:
        dataset_info = {"total_images": 0, "classes": {}}

        # Lấy danh sách các file ảnh trong thư mục
        files = glob.glob(f"{data_path}/{data_set}/labels/*.txt")
        dataset_info["total_images"] = len(files)  # Tổng số ảnh

        # Tạo một counter để đếm số lượng đối tượng cho mỗi lớp
        counter = Counter()
        for file in files:
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    class_index = int(line.split()[0])  # Lấy số đầu tiên và chuyển sang int
                    class_name = class_names[class_index] if class_index < len(
                        class_names) else f"Unknown ({class_index})"
                    counter.update([class_name])  # Cập nhật theo tên class

        # Lưu số lượng đối tượng cho mỗi lớp
        for class_name, count in counter.items():
            dataset_info["classes"][class_name] = count

        result[data_set] = dataset_info  # Lưu thông tin cho mỗi dataset

    return result


if __name__ == '__main__':
    data_path = "dataset_2"
    result = data(data_path)
    print(result)
    analytics(result)
