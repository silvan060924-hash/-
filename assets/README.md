# 演示素材来源与许可

本项目仅用于课程学习与演示。以下素材来自 Pexels，遵循
[Pexels License](https://www.pexels.com/license/)（可免费使用，署名非强制；
本项目仍在此注明来源）。

| 文件 | 说明 | 作者 / 来源 |
| --- | --- | --- |
| `sample_city.jpg` | 由 `street_kolkata.jpg` 顶部裁切为 1600×700 的横向示例，包含汽车、公交车、卡车、摩托车 | Trishik Bose，[Pexels 原图](https://www.pexels.com/photo/bustling-urban-street-with-vehicles-in-kolkata-34185593/) |
| `street_kolkata.jpg` | 原始街道照片（1600×2085） | 同上 |
| `city_cars.jpg` | 城市道路车辆照片，作为备用示例 | Lübna Abdullah，[Pexels 原图](https://www.pexels.com/photo/cars-on-city-roads-13346545/) |
| `sample_traffic.mp4` | 从原视频截取 12 秒并裁切、缩放为 1280×720 / 24fps 的演示片段 | Dominiquemel16 Ramos，[Pexels 原视频](https://www.pexels.com/video/heavy-traffic-on-a-highway-in-a-city-12607644/) |

`models/yolov8n.pt` 为 Ultralytics YOLOv8n 的 COCO 预训练权重，来自
[Ultralytics](https://github.com/ultralytics/ultralytics)，遵循 AGPL-3.0 许可。
本项目没有重新训练模型，只在其上做车辆类别过滤、轻量跟踪、越线计数和界面开发。
