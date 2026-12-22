"""核心检测/跟踪/计数模块的自动化测试（不依赖 GPU 和真实模型）。"""

from __future__ import annotations

import cv2
import numpy as np

from core import (
    Detection,
    LineCounter,
    SimpleTracker,
    box_iou,
    decode_image_bytes,
    detections_to_counts,
    process_image,
    process_video,
)


def _car_detection(center_y: int, class_id: int = 2, height: int = 40) -> Detection:
    return Detection(
        box=(20, center_y - height // 2, 80, center_y + height // 2),
        confidence=0.9,
        class_id=class_id,
    )


def test_box_iou_basic() -> None:
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-6


def test_tracker_keeps_id_across_frames_and_short_gap() -> None:
    tracker = SimpleTracker(max_missed=3)
    first = tracker.update([_car_detection(50)])
    first_id = first[0].track_id

    second = tracker.update([_car_detection(54)])
    assert second[0].track_id == first_id
    assert second[0].hits == 2

    tracker.update([])  # 短暂漏检一帧
    back = tracker.update([_car_detection(62)])
    assert back[0].track_id == first_id
    assert back[0].missed == 0


def test_tracker_creates_new_id_after_long_gap() -> None:
    tracker = SimpleTracker(max_missed=1)
    first_id = tracker.update([_car_detection(50)])[0].track_id
    tracker.update([])
    tracker.update([])  # 连续丢失超过 max_missed，轨迹被删除
    second_id = tracker.update([_car_detection(50)])[0].track_id
    assert second_id != first_id


def test_tracker_does_not_match_different_classes() -> None:
    tracker = SimpleTracker()
    car_id = tracker.update([_car_detection(50, class_id=2)])[0].track_id
    tracks = tracker.update([_car_detection(50, class_id=7)])
    bus_or_truck = [t for t in tracks if t.class_id == 7][0]
    assert bus_or_truck.track_id != car_id


def test_line_counter_counts_once_with_hysteresis() -> None:
    tracker = SimpleTracker(iou_threshold=0.2, max_missed=50)
    counter = LineCounter("horizontal", position=0.5, margin=2, min_hits=2)
    centers = [30, 38, 46, 54, 62, 70, 78]
    new_event_count = 0
    for frame_index, center_y in enumerate(centers):
        tracks = tracker.update([_car_detection(center_y)])
        events = counter.update(tracks, (100, 200), frame_index=frame_index, timestamp_s=frame_index / 25)
        new_event_count += len(events)

    assert counter.counts == {"car": 1, "bus": 0, "truck": 0, "motorcycle": 0}
    assert new_event_count == 1
    assert counter.events[0]["track_id"] == 1
    assert counter.events[0]["frame_index"] == 3


def test_line_counter_ignores_jitter_inside_margin() -> None:
    tracker = SimpleTracker(iou_threshold=0.2, max_missed=50)
    counter = LineCounter("horizontal", position=0.5, margin=3, min_hits=1)
    for center_y in [48, 49, 50, 51, 52, 49, 48]:
        tracks = tracker.update([_car_detection(center_y)])
        counter.update(tracks, (100, 200))
    assert sum(counter.counts.values()) == 0


def test_vertical_line_counts_bus_once() -> None:
    tracker = SimpleTracker(iou_threshold=0.2, max_missed=50)
    counter = LineCounter("vertical", position=0.5, margin=2, min_hits=2)
    for center_x in [30, 50, 70, 90, 110, 130]:
        det = Detection(box=(center_x - 15, 20, center_x + 15, 60), confidence=0.88, class_id=5)
        tracks = tracker.update([det])
        counter.update(tracks, (100, 200))
    assert counter.counts == {"car": 0, "bus": 1, "truck": 0, "motorcycle": 0}


def test_detection_counts_only_vehicle_classes() -> None:
    detections = [
        Detection((0, 0, 10, 10), 0.9, 2),
        Detection((0, 0, 10, 10), 0.8, 0),   # person
        Detection((0, 0, 10, 10), 0.7, 3),   # motorcycle
        Detection((0, 0, 10, 10), 0.6, 5),
    ]
    assert detections_to_counts(detections) == {
        "car": 1,
        "bus": 1,
        "truck": 0,
        "motorcycle": 1,
    }


class _FixedDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections

    def detect(self, image_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> list[Detection]:
        return self.detections


def test_process_image_draws_and_counts() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    detector = _FixedDetector(
        [
            Detection((30, 40, 120, 130), 0.91, 2),
            Detection((140, 60, 280, 180), 0.84, 7),
        ]
    )
    result = process_image(image, detector)
    assert result.counts["car"] == 1
    assert result.counts["truck"] == 1
    assert result.annotated.shape == image.shape
    assert result.annotated.sum() > 0
    assert result.detections[0].confidence == 0.91


def test_decode_invalid_image_raises() -> None:
    try:
        decode_image_bytes(b"not an image")
    except ValueError:
        pass
    else:
        raise AssertionError("应抛出 ValueError")


class _MovingCarDetector:
    """每调用一次，让一个汽车框向下移动，用于端到端测试视频计数。"""

    def __init__(self) -> None:
        self.call_count = 0

    def detect(self, image_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> list[Detection]:
        center_y = 20 + self.call_count * 8
        self.call_count += 1
        return [
            Detection(
                box=(50, center_y - 12, 110, center_y + 12),
                confidence=0.95,
                class_id=2,
            )
        ]


def test_process_video_end_to_end(tmp_path) -> None:
    input_video = tmp_path / "moving_car.mp4"
    output_video = tmp_path / "result.mp4"
    writer = cv2.VideoWriter(
        str(input_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    assert writer.isOpened()
    for _ in range(11):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    result = process_video(
        input_video,
        output_video,
        _MovingCarDetector(),
        line_orientation="horizontal",
        line_position=0.5,
        max_width=160,
    )
    assert result.frames_processed == 11
    assert result.counts["car"] == 1
    assert sum(result.counts.values()) == 1
    assert len(result.events) == 1
    assert output_video.exists() and output_video.stat().st_size > 0
    cap = cv2.VideoCapture(str(output_video))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 11
    cap.release()
