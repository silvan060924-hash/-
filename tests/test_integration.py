"""使用真实 YOLOv8n 模型和项目素材的集成测试。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2

from core import VehicleDetector, process_image, process_video, total_count

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _detector() -> VehicleDetector:
    return VehicleDetector()


def test_real_model_detects_four_vehicle_types_on_sample_image() -> None:
    image = cv2.imread(str(ROOT / "assets" / "sample_city.jpg"))
    assert image is not None, "缺少演示图片 assets/sample_city.jpg"
    result = process_image(image, _detector(), conf=0.25)
    assert result.detections, "真实模型没有检出任何车辆"
    for name in ("car", "bus", "truck", "motorcycle"):
        assert result.counts[name] >= 1, f"示例图片未检出类别 {name}"
    assert total_count(result.counts) >= 4


def test_real_model_tracks_and_counts_sample_video(tmp_path) -> None:
    input_video = ROOT / "assets" / "sample_traffic.mp4"
    output_video = tmp_path / "sample_traffic_counted.mp4"
    result = process_video(
        input_video,
        output_video,
        _detector(),
        conf=0.25,
        iou=0.45,
        line_orientation="horizontal",
        line_position=0.78,
        max_width=640,
    )
    assert result.frames_processed == 288
    assert total_count(result.counts) >= 5, "示例视频的越线计数异常偏低"
    assert result.unique_tracks > 0
    assert len(result.events) == total_count(result.counts)
    assert output_video.exists() and output_video.stat().st_size > 0
    cap = cv2.VideoCapture(str(output_video))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == result.frames_processed
    cap.release()
