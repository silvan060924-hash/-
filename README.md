# 基于 YOLO 的智能车辆检测与自动计数系统

> 计算机视觉课程设计
> 姓名：祝平安　学号：2429030038
> GitHub：<https://github.com/silvan060924-hash/->

一个可以直接在本机运行的车辆检测与计数小系统：上传一张图片或一段交通视频，系统会识别
**汽车、公交车、卡车、摩托车** 四类车辆，绘制检测框，对视频中的车辆分配跟踪 ID，并通过一条
可调位置的计数线完成**去重计数**。界面基于 Streamlit，模型使用 Ultralytics YOLOv8n 的免费
COCO 预训练权重，不需要自己训练，也不调用任何付费 API。

## 功能

- 图片上传：识别四类车辆，显示类别、检测框和置信度，统计各类数量。
- 视频上传：逐帧检测并跟踪车辆，显示 `car #12` 等 Track ID。
- 自动计数：车辆中心越过黄色计数线时加一，同一 Track ID 只计算一次。
- 分类统计：界面始终显示汽车、公交车、卡车、摩托车四类数量。
- 结果保存：标注图片、结果视频、JSON 统计、CSV 越线事件自动保存到 `outputs/`。
- 视频预览：结果转码为浏览器可直接播放的 H.264 MP4。
- 参数可调：置信度、NMS IoU、计数线方向和位置。

## 运行截图

![首页](screenshots/01_home.png)

![图片检测](screenshots/02_image_detection.png)

![视频跟踪计数](screenshots/03_video_counting.png)

![使用说明](screenshots/04_help.png)

项目演示视频：[demo/demo.mp4](demo/demo.mp4)

完整实验报告：[report/实验报告.pdf](report/实验报告.pdf)（同时提供 `实验报告.docx`）

## 快速开始

### 1. 环境要求

- Python **3.10**（本项目在 Python 3.10.10 下测试）
- Windows 10/11、Linux 或 macOS 均可运行
- 可选：NVIDIA 显卡 + CUDA 版 PyTorch。本项目测试机为 RTX 4060 Laptop，没有 GPU 也能用 CPU 运行

### 2. 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Linux / macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

如果电脑有 NVIDIA 显卡，建议先安装 CUDA 版 PyTorch，再安装其余依赖（本项目使用的是
PyTorch 2.5.1 + CUDA 12.4）：

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

CPU 用户直接执行 `pip install -r requirements.txt` 即可，Ultralytics 会自动安装 CPU 版 PyTorch。

### 4. 启动系统

```bash
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。如果浏览器没有自动打开，把终端里显示的地址手动
复制到浏览器即可。第一次启动需要加载 YOLO 模型，约几秒钟。

### 5. 运行测试

```bash
pytest tests -v
```

本机测试结果为 **13 passed**（11 个核心单元测试 + 2 个真实模型集成测试）。

## 使用说明

### 图片检测

1. 打开“图片检测”标签页，上传 JPG/PNG 图片。
2. 点击“开始图片检测”。
3. 查看右侧标注图和下方四类车辆数量，下载标注图片或 JSON。
4. 第一次体验建议上传 `assets/sample_city.jpg`，这张图四类车辆齐全。

### 视频跟踪计数

1. 打开“视频跟踪计数”标签页，上传一段固定机位的短视频（建议 5–30 秒）。
2. 选择计数线方向和位置。默认是**水平线、78% 高度**。
3. 点击“开始视频检测与计数”，等待进度条完成。
4. 在结果区播放标注视频，查看四类越线数量，并下载视频、JSON 或 CSV 事件记录。
5. 第一次体验建议上传 `assets/sample_traffic.mp4`。

计数线使用注意：

- 车辆主要**上下**运动（由远及近驶出画面）：选择水平线；越野、过路口场景可以把线放在车辆消失的位置附近。
- 车辆主要**左右**横穿：选择垂直线。
- 修改计数线后，需要重新点击“开始视频检测与计数”，旧的计数结果不会自动重算。

## 项目结构

```text
vehicle_detection_counter/
├─ app.py                     # Streamlit 界面、交互、结果保存
├─ core.py                    # YOLO 推理、IoU 跟踪、越线计数、绘制
├─ requirements.txt
├─ README.md
├─ .streamlit/config.toml     # 页面主题与 300MB 上传上限
├─ models/
│  └─ yolov8n.pt              # YOLOv8n COCO 预训练权重
├─ assets/                    # 示例图片、示例视频和素材许可说明
├─ tests/
│  ├─ test_core.py            # 跟踪、计数与视频流程单元测试
│  └─ test_integration.py     # 真实 YOLO 模型 + 示例素材集成测试
├─ screenshots/               # 项目运行截图
├─ demo/demo.mp4              # 项目演示视频
├─ report/                    # 实验报告（docx / pdf）与插图
├─ results/                   # 测试输出、参数实验记录
└─ outputs/                   # 运行时结果（自动生成）
```

## 核心实现

### 1. 车辆检测（Ultralytics YOLO）

`core.VehicleDetector` 加载 `models/yolov8n.pt`，调用 `model.predict` 时通过 `classes=[2, 5, 7, 3]`
只保留 COCO 数据集中的 car、bus、truck、motorcycle 四类。默认输入尺寸为 640，置信度阈值 0.25，
NMS IoU 阈值 0.45，可通过侧边栏调整。有 CUDA 时自动使用 GPU，否则自动回退 CPU。

### 2. 轻量跟踪（自行实现的 IoU 匹配）

`core.SimpleTracker` 为每条轨迹维护：

- `track_id`、`class_id`、`box`、`confidence`
- `hits`（连续命中次数）、`missed`（连续漏检次数）
- 上一帧所处计数线侧别、`counted` 标记

相邻两帧中，同一类别且 IoU 超过 0.30 的轨迹与检测框按 IoU 从高到低贪心匹配；匹配成功就沿用
原 `track_id`。未匹配的轨迹连续丢失超过 20 帧后删除，未匹配的检测框则创建新轨迹。选择这个
简单实现是因为示例视频帧率高、机位固定，相邻帧的框重叠明显；它比引入完整卡尔曼滤波或多目标
跟踪库更适合作为课程二次开发内容，代码也更容易讲清楚。

### 3. 越线计数（带滞回，避免重复）

`core.LineCounter` 以车辆检测框中心点作为轨迹位置：

- 水平线按 `center_y` 位于线的上方/下方判断，垂直线按 `center_x` 位于线的左侧/右侧判断；
- 距离计数线 6 像素以内视为滞回带，保持上一帧侧别，避免车辆停在线上时抖动误计数；
- 轨迹至少要连续命中 2 帧才参与计数，减少单帧误检；
- 只有侧别从 `+1` 明确变为 `-1`（或相反）时才加一，随后把 `track.counted` 设为 `True`；
  因此同一个 Track ID 不会重复累加；
- 每次计数都会记录 `track_id / 类别 / 帧号 / 时间戳`，供 CSV 导出。

### 4. 可视化与保存

- 图片标注：类别 + 置信度 + 彩色检测框 + 左上角分类计数面板；
- 视频标注：类别 + Track ID + 检测框 + 计数线 + 实时计数面板；
- 图片结果自动保存为 JPG，视频结果使用 `imageio-ffmpeg` 转成 H.264 MP4；
- 所有结果在 `outputs/` 下带时间戳保存，界面提供直接下载。

## 测试与结果

测试环境：

| 项目 | 版本 / 配置 |
| --- | --- |
| 操作系统 | Windows 11 |
| Python | 3.10.10 |
| PyTorch | 2.5.1+cu124 |
| Ultralytics | 8.4.253 |
| OpenCV | 5.1.0 |
| Streamlit | 1.65.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU 8GB |

示例图片 `assets/sample_city.jpg`，置信度 0.25：

| 类别 | 汽车 | 公交车 | 卡车 | 摩托车 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 数量 | 3 | 1 | 1 | 1 | 6 |

示例视频 `assets/sample_traffic.mp4`（1280×720、24fps、288 帧、水平计数线 78%），置信度 0.25：

| 类别 | 汽车 | 公交车 | 卡车 | 摩托车 | 越线合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 数量 | 20 | 0 | 1 | 2 | 23 |

该视频中公交车位于右侧道路上、未越过这条计数线，所以结果为 0；这不表示没有检测到公交车。
视频推理在 RTX 4060 上约 9 秒。

更详细的测试记录、参数敏感性和失败案例分析见 [report/实验报告.pdf](report/实验报告.pdf)。

## 已知限制

- 使用的是通用 COCO 预训练模型，没有针对交通监控数据重新训练；夜间、遮挡、远处小目标和
  极低分辨率场景可能漏检或混淆类别。
- IoU 跟踪假设固定机位、车辆连续可见；车辆高速交汇或长时间遮挡时可能发生 ID 切换。
- 越线计数只根据车辆中心点是否跨过几何直线判断，不会识别真实车道、行驶方向或车速。
- 结果视频不保留原视频音轨。
- 本项目仅用于课程学习和演示，不作为交通管理或安全决策依据。

## 素材与开源项目

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（AGPL-3.0）
- [Ultralytics 文档](https://docs.ultralytics.com/)
- 示例图片、视频来自 Pexels License，具体作者和链接见 [assets/README.md](assets/README.md)

YOLOv8n 权重和 Ultralytics 代码遵循 AGPL-3.0 许可；本项目仅用于课程学习与演示。
