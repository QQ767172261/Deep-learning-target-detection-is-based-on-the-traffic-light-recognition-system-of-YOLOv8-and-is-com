构建基于YOLOv8的交通信号灯识别系统，并结合PyQt5和OpenCV进行图形界面开发
@[toc]

yolov8＋pyqt5＋opencv
基于改进yolov8的交通信号灯识别

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f827d05993a04ae7b6fce400bcbfc4e1.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e33c88ba5fe0414e8abff73475e9d752.png)
基于YOLOv8的交通信号灯识别系统，并结合PyQt5和OpenCV进行图形界面开发，可以按照以下步骤进行：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/95efc971232f46f8b3b16d1cbe623d5d.png)


### 1. 环境准备
确保安装了以下库：
- `yolov8` (或 `ultralytics`)
- `PyQt5`
- `opencv-python`

```bash
pip install ultralytics opencv-python PyQt5
```

### 2. YOLOv8 模型训练
首先，你需要训练一个YOLOv8模型来识别交通信号灯。假设你已经有了训练好的模型。

### 3. PyQt5 GUI 开发
接下来，使用PyQt5开发一个简单的GUI应用，用于加载图片并显示识别结果。

#### 3.1 创建主窗口
创建一个主窗口类，包含按钮和标签等组件。

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QWidget, QFileDialog
import cv2
from ultralytics import YOLO

class TrafficLightRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("交通信号灯识别")
        self.setGeometry(100, 100, 800, 600)

        self.initUI()

    def initUI(self):
        # 创建布局
        layout = QVBoxLayout()

        # 创建标签用于显示图像
        self.image_label = QLabel()
        layout.addWidget(self.image_label)

        # 创建按钮
        load_button = QPushButton("上传图片", self)
        load_button.clicked.connect(self.load_image)
        layout.addWidget(load_button)

        # 创建按钮
        detect_button = QPushButton("识别信号灯", self)
        detect_button.clicked.connect(self.detect_traffic_light)
        layout.addWidget(detect_button)

        # 创建中央部件
        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    def load_image(self):
        # 打开文件对话框选择图片
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg)")
        if file_path:
            self.image_path = file_path
            self.update_image()

    def update_image(self):
        # 加载图片并显示在标签上
        img = cv2.imread(self.image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pixmap)

    def detect_traffic_light(self):
        # 使用YOLOv8模型进行检测
        model = YOLO('path/to/your/model.pt')
        results = model(self.image_path)

        # 获取检测结果
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            # 绘制边界框
            img = cv2.imread(self.image_path)
            for box, conf, cls in zip(boxes, confidences, classes):
                x1, y1, x2, y2 = map(int, box)
                label = f"Traffic Light: {conf:.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # 更新图像显示
            self.update_image()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TrafficLightRecognitionApp()
    window.show()
    sys.exit(app.exec_())
```

### 4. 运行应用
运行上述代码，你会看到一个带有“上传图片”和“识别信号灯”按钮的窗口。点击“上传图片”按钮选择一张图片，然后点击“识别信号灯”按钮，程序会使用YOLOv8模型识别交通信号灯并在图像上绘制边界框。

### 5. 注意事项
- 确保YOLOv8模型路径正确。
- 根据需要调整模型参数和检测阈值。
- 可以进一步优化GUI界面和检测逻辑。

构建一个基于YOLOv8的交通信号灯识别系统，并使用PyQt5和OpenCV进行图形界面开发。

]使用YOLOv8进行交通信号灯识别的训练，我们需要完成以下几个步骤：准备数据集、配置模型参数、训练模型以及评估模型性能。以下是详细的流程和代码示例。

### 1. 数据集准备

首先，确保你有一个标注好的交通信号灯数据集。数据集应该包含图片及其对应的标签文件（例如，YOLO格式的`.txt`文件）。每个标签文件应包含对象的类别ID和边界框坐标（中心点x, 中心点y, 宽度, 高度），所有值均归一化到0-1之间。

假设你的数据集目录结构如下：

```
traffic_light_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
data_traffic_light.yaml
```

`data_traffic_light.yaml` 文件内容示例：

```yaml
train: ./traffic_light_dataset/images/train/
val: ./traffic_light_dataset/images/val/
test: ./traffic_light_dataset/images/test/

nc: 3  # 类别数量（例如：红灯、绿灯、黄灯）
names: ['red', 'green', 'yellow']
```

### 2. 模型配置与训练

接下来是基于YOLOv8模型进行训练的代码示例。我们将使用 `ultralytics` 库来加载和训练YOLOv8模型。

#### 安装依赖库

确保安装了必要的库：

```bash
pip install ultralytics opencv-python-headless tensorboard
```

#### 训练模型

创建一个Python脚本来开始训练过程：

```python
from ultralytics import YOLO
import yaml

def main_train():
    # 加载YOLOv8模型
    model = YOLO('yolov8n.yaml')  # 或者直接加载预训练权重，如 'yolov8n.pt'
    
    with open('./data_traffic_light.yaml', 'r') as file:
        data_yaml = yaml.safe_load(file)

    results = model.train(
        data=data_yaml,
        epochs=100,  # 根据需要调整
        imgsz=640,
        batch=16,
        project='./runs/detect',
        name='traffic_light_detection',
        optimizer='SGD',
        device='0',  # 使用GPU编号
        save=True,
        cache=True,
    )

if __name__ == '__main__':
    main_train()
```

### 3. 模型评估

训练完成后，可以使用验证集或测试集评估模型性能：

```python
from ultralytics import YOLO

model = YOLO('./runs/detect/traffic_light_detection/weights/best.pt')
metrics = model.val(data='./data_traffic_light.yaml')
print(metrics.box.map)  # 输出mAP值等指标
```

### 4. 推理与结果可视化

编写推理脚本对新图像进行预测，并可视化结果：

```python
import cv2
from PIL import Image
from ultralytics import YOLO

model = YOLO('./runs/detect/traffic_light_detection/weights/best.pt')

def detect_objects(image_path):
    results = model.predict(source=image_path)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.numpy()
        for box in boxes:
            r = box.xyxy
            x1, y1, x2, y2 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            label = result.names[int(box.cls)]
            confidence = box.conf
            if confidence > 0.5:  # 设置置信度阈值
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绘制矩形框
                cv2.putText(img, f'{label} {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return img

# 示例调用
result_image = detect_objects('your_test_image.jpg')  # 确保测试图像路径正确
Image.fromarray(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)).show()  # 使用PIL显示图像
```


