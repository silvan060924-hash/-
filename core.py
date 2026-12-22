"""车辆检测、轻量跟踪与越线计数核心模块。

本模块只做四件事：
1. 用 Ultralytics YOLO 预训练模型检测汽车、公交车、卡车和摩托车；
2. 用自行编写的 IoU 匹配器做轻量跟踪，为每辆车分配唯一 ID；
3. 用带滞回的计数线判断车辆是否越过，并保证同一 ID 只计一次；
4. 把检测框、类别、ID 与分类计数画到图片或视频上。

作者：祝平安（学号 2429030038）
课程：计算机视觉课程设计
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# COCO 数据集中与车辆相关的类别编号：car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASS_IDS: tuple[int, ...] = (2, 5, 7, 3)
VEHICLE_EN_TO_ID = {"car": 2, "bus": 5, "truck": 7, "motorcycle": 3}
VEHICLE_ID_TO_EN = {v: k for k, v in VEHICLE_EN_TO_ID.items()}
VEHICLE_ID_TO_ZH = {2: "汽车", 5: "公交车", 7: "卡车", 3: "摩托车"}
# 与界面卡片、表格保持一致的显示顺序
DISPLAY_CLASS_NAMES: tuple[str, ...] = ("car", "bus", "truck", "motorcycle")

# OpenCV 使用 BGR；每个类别一种固定颜色，方便在截图中区分
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    2: (0, 165, 255),   # 汽车：橙色
    5: (0, 180, 0),     # 公交车：绿色
    7: (255, 140, 0),   # 卡车：蓝色
    3: (200, 0, 255),   # 摩托车：紫色
}


@dataclass
class Detection:
    """单帧内的一个车辆检测框。box 采用 (x1, y1, x2, y2) 像素坐标。"""

    box: tuple[int, int, int, int]
    confidence: float
    class_id: int

    @property
    def label(self) -> str:
        return VEHICLE_ID_TO_EN.get(self.class_id, str(self.class_id))


@dataclass
class Track:
    """一条车辆轨迹的状态。counted 用于保证同一目标只计一次。"""

    track_id: int
    box: tuple[int, int, int, int]
    class_id: int
    confidence: float
    hits: int = 1
    missed: int = 0
    counted: bool = False
    last_side: int = 0

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def label(self) -> str:
        return VEHICLE_ID_TO_EN.get(self.class_id, str(self.class_id))


def empty_counts() -> dict[str, int]:
    """返回包含四个车辆类别的零计数，顺序固定。"""
    return {name: 0 for name in DISPLAY_CLASS_NAMES}


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """计算两个 xyxy 检测框的交并比（IoU）。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class SimpleTracker:
    """基于 IoU 的轻量级多目标跟踪器（类别内贪心匹配）。

    我们不需要完整的卡尔曼滤波或 ReID：课程视频帧率较高，同一辆车在相邻
    帧中的检测框通常有较大重叠。因此用“同类别的上一帧框与当前检测框做
    IoU 贪心匹配”就能稳定延续目标 ID，能体现跟踪与去重计数的完整思路。
    """

    def __init__(self, iou_threshold: float = 0.30, max_missed: int = 20) -> None:
        if not 0.0 < iou_threshold < 1.0:
            raise ValueError("iou_threshold 必须在 (0, 1) 之间")
        if max_missed < 0:
            raise ValueError("max_missed 不能为负数")
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.tracks: list[Track] = []
        self._next_id = 1

    @property
    def tracks_created(self) -> int:
        return self._next_id - 1

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1

    def update(self, detections: Iterable[Detection]) -> list[Track]:
        """用当前帧检测结果更新轨迹，返回当前仍有效的轨迹列表。"""
        detections = list(detections)
        pairs: list[tuple[float, int, int]] = []
        for track_idx, track in enumerate(self.tracks):
            for det_idx, det in enumerate(detections):
                if track.class_id != det.class_id:
                    continue
                score = box_iou(track.box, det.box)
                if score >= self.iou_threshold:
                    pairs.append((score, track_idx, det_idx))

        # IoU 从高到低贪心匹配；一个轨迹 / 检测框在一帧内最多匹配一次
        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, track_idx, det_idx in pairs:
            if track_idx in matched_tracks or det_idx in matched_dets:
                continue
            track = self.tracks[track_idx]
            det = detections[det_idx]
            track.box = det.box
            track.confidence = det.confidence
            track.hits += 1
            track.missed = 0
            matched_tracks.add(track_idx)
            matched_dets.add(det_idx)

        # 未匹配轨迹：短暂保留，连续丢失超过 max_missed 帧后删除
        for track_idx, track in enumerate(self.tracks):
            if track_idx not in matched_tracks:
                track.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        # 未匹配检测：视为新进入画面的车辆
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue
            self.tracks.append(
                Track(
                    track_id=self._next_id,
                    box=det.box,
                    class_id=det.class_id,
                    confidence=det.confidence,
                )
            )
            self._next_id += 1

        return self.tracks


class LineCounter:
    """越线计数器：支持水平/垂直计数线，带滞回和单轨迹只计一次。"""

    def __init__(
        self,
        orientation: str = "horizontal",
        position: float = 0.78,
        margin: int = 6,
        min_hits: int = 2,
    ) -> None:
        if orientation not in {"horizontal", "vertical"}:
            raise ValueError("orientation 只能是 horizontal 或 vertical")
        if not 0.0 < position < 1.0:
            raise ValueError("position 必须在 (0, 1) 之间")
        if margin < 0 or min_hits < 1:
            raise ValueError("margin 不能为负，min_hits 至少为 1")
        self.orientation = orientation
        self.position = float(position)
        self.margin = int(margin)
        self.min_hits = int(min_hits)
        self.counts: dict[str, int] = empty_counts()
        self.events: list[dict] = []

    def line_coordinates(self, frame_shape: Sequence[int]) -> tuple[tuple[int, int], tuple[int, int]]:
        """按画幅比例返回计数线起止点，便于绘制到画面。"""
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if self.orientation == "horizontal":
            y = int(round(self.position * (height - 1)))
            return (0, y), (width - 1, y)
        x = int(round(self.position * (width - 1)))
        return (x, 0), (x, height - 1)

    def _side_of(self, center: tuple[int, int], frame_shape: Sequence[int]) -> int:
        """返回目标位于计数线的哪一侧；处于滞回带时返回 0，避免边界抖动。"""
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if self.orientation == "horizontal":
            line_coord = self.position * (height - 1)
            delta = center[1] - line_coord
        else:
            line_coord = self.position * (width - 1)
            delta = center[0] - line_coord
        if abs(delta) <= self.margin:
            return 0
        return 1 if delta > 0 else -1

    def update(
        self,
        tracks: Iterable[Track],
        frame_shape: Sequence[int],
        frame_index: int = 0,
        timestamp_s: float = 0.0,
    ) -> list[dict]:
        """用当前帧轨迹更新计数，返回本帧新产生的计数事件。"""
        new_events: list[dict] = []
        for track in tracks:
            # 至少连续出现 min_hits 帧才参与计数，减少单帧误检造成的误计
            if track.hits < self.min_hits or track.counted:
                continue
            side = self._side_of(track.center, frame_shape)
            if side == 0:
                # 位于线的滞回带内：保持上一侧状态，不立即翻转
                continue
            if track.last_side == 0:
                track.last_side = side
                continue
            if side != track.last_side:
                # 从线的一侧移动到另一侧，记一次；counted 防止同一轨迹反复计数
                track.counted = True
                name = VEHICLE_ID_TO_EN.get(track.class_id)
                if name is None:
                    continue
                self.counts[name] += 1
                event = {
                    "track_id": track.track_id,
                    "class_name": name,
                    "class_name_zh": VEHICLE_ID_TO_ZH[track.class_id],
                    "frame_index": int(frame_index),
                    "timestamp_s": round(float(timestamp_s), 3),
                }
                self.events.append(event)
                new_events.append(event)
            track.last_side = side
        return new_events


def detections_to_counts(detections: Iterable[Detection]) -> dict[str, int]:
    """统计单张图片中各类车辆数量。"""
    counts = empty_counts()
    for det in detections:
        name = VEHICLE_ID_TO_EN.get(det.class_id)
        if name is not None:
            counts[name] += 1
    return counts


def total_count(counts: dict[str, int]) -> int:
    return int(sum(int(v) for v in counts.values()))


class VehicleDetector:
    """Ultralytics YOLO 推理封装，只保留四类车辆结果。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        imgsz: int = 640,
        device: str | int | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = str(model_path or MODEL_PATH)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"未找到模型文件：{self.model_path}。"
                "请先运行 `python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\"` 下载，"
                "或把 yolov8n.pt 放到 models/ 目录。"
            )
        self.imgsz = int(imgsz)
        self.model = YOLO(self.model_path)
        self.device = self._resolve_device(device)

    @staticmethod
    def _resolve_device(device: str | int | None) -> str | int:
        if device is not None:
            return device
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def device_label(self) -> str:
        if self.device == "cpu":
            return "CPU"
        try:
            import torch

            if torch.cuda.is_available():
                return f"GPU · {torch.cuda.get_device_name(0)}"
        except Exception:
            pass
        return f"CUDA 设备 {self.device}"

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[Detection]:
        """对单帧 BGR 图片执行推理并返回车辆检测列表。"""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("输入图片为空")
        result = self.model.predict(
            source=image_bgr,
            conf=float(conf),
            iou=float(iou),
            imgsz=self.imgsz,
            classes=list(VEHICLE_CLASS_IDS),
            device=self.device,
            verbose=False,
        )[0]
        detections: list[Detection] = []
        boxes = result.boxes
        if boxes is None:
            return detections
        xyxy = boxes.xyxy.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        confidences = boxes.conf.detach().cpu().numpy()
        for coords, class_id, confidence in zip(xyxy, classes, confidences):
            detections.append(
                Detection(
                    box=(
                        int(round(float(coords[0]))),
                        int(round(float(coords[1]))),
                        int(round(float(coords[2]))),
                        int(round(float(coords[3]))),
                    ),
                    confidence=float(confidence),
                    class_id=int(class_id),
                )
            )
        return detections


@dataclass
class ImageResult:
    annotated: np.ndarray
    counts: dict[str, int]
    detections: list[Detection]
    elapsed_seconds: float


@dataclass
class VideoResult:
    output_path: str
    counts: dict[str, int]
    events: list[dict]
    frames_processed: int
    fps: float
    width: int
    height: int
    elapsed_seconds: float
    unique_tracks: int
    line_orientation: str
    line_position: float
    output_codec: str
    warning: str = ""


def process_image(
    image_bgr: np.ndarray,
    detector: VehicleDetector,
    conf: float = 0.25,
    iou: float = 0.45,
) -> ImageResult:
    """检测单张图片，并返回标注图、分类计数与原始检测。"""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("输入图片为空")
    start = time.perf_counter()
    detections = detector.detect(image_bgr, conf=conf, iou=iou)
    counts = detections_to_counts(detections)
    annotated = image_bgr.copy()
    for det in detections:
        label = f"{det.label} {det.confidence:.2f}"
        draw_detection(annotated, det, label)
    draw_counts_panel(annotated, counts, title="Detected vehicles")
    elapsed = time.perf_counter() - start
    return ImageResult(
        annotated=annotated,
        counts=counts,
        detections=detections,
        elapsed_seconds=elapsed,
    )


def _transcode_to_h264(source: str | Path, target: str | Path) -> bool:
    """用 imageio-ffmpeg 转为浏览器可播放的 H.264 MP4；失败时返回 False。"""
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(target),
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=900)
        return Path(target).exists() and Path(target).stat().st_size > 0
    except Exception:
        if Path(target).exists():
            try:
                Path(target).unlink()
            except OSError:
                pass
        return False


def _resize_for_processing(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame
    scale = max_width / width
    new_height = max(2, int(round(height * scale)))
    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)


def process_video(
    video_path: str | Path,
    output_path: str | Path,
    detector: VehicleDetector,
    conf: float = 0.25,
    iou: float = 0.45,
    line_orientation: str = "horizontal",
    line_position: float = 0.78,
    max_width: int = 1280,
    progress_callback: Callable[[float, str], None] | None = None,
) -> VideoResult:
    """逐帧检测、跟踪并计数，保存带标注 MP4。

    处理时的最大宽度默认为 1280 像素，以兼顾本机运行速度与画面清晰度。
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频文件：{video_path}")

    first_ok, first_frame = capture.read()
    if not first_ok or first_frame is None:
        capture.release()
        raise RuntimeError("视频中没有可读取的画面")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    fps = float(source_fps) if source_fps and source_fps > 0 else 24.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    first_frame = _resize_for_processing(first_frame, max_width)
    height, width = first_frame.shape[:2]

    raw_path = output_path.with_name(output_path.stem + "__raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("无法创建输出视频，请检查 OpenCV 的视频编码支持")

    tracker = SimpleTracker()
    counter = LineCounter(orientation=line_orientation, position=line_position)
    start = time.perf_counter()
    processed = 0
    all_events: list[dict] = []

    def report(fraction: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, float(fraction))), message)

    report(0.0, "正在读取视频...")
    frame = first_frame
    try:
        while True:
            detections = detector.detect(frame, conf=conf, iou=iou)
            tracks = tracker.update(detections)
            frame_time = processed / fps
            new_events = counter.update(
                tracks,
                frame.shape,
                frame_index=processed,
                timestamp_s=frame_time,
            )
            all_events.extend(new_events)

            annotated = frame.copy()
            draw_counting_line(annotated, counter)
            for track in tracks:
                # 丢失的轨迹只用于保持 ID；画面中仍只绘制当前帧真正检测到的框
                if track.missed > 0:
                    continue
                color = CLASS_COLORS.get(track.class_id, (255, 255, 255))
                # 视频里车辆很多，省略置信度可以显著减少标签遮挡
                label = f"{track.label} #{track.track_id}"
                draw_box(annotated, track.box, label, color, font_scale=0.46)
            draw_counts_panel(annotated, counter.counts, title="Crossed vehicles")
            writer.write(annotated)

            processed += 1
            if total_frames > 0:
                fraction = min(processed / total_frames, 1.0) * 0.95
                text = f"检测与跟踪中 {processed}/{total_frames} 帧"
            else:
                fraction = min(processed / 300, 0.95)
                text = f"检测与跟踪中，已处理 {processed} 帧"
            report(fraction, text)

            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frame = _resize_for_processing(frame, max_width)
    finally:
        writer.release()
        capture.release()

    if processed == 0:
        raise RuntimeError("视频处理失败，未得到任何帧")

    report(0.97, "正在编码 MP4...")
    if _transcode_to_h264(raw_path, output_path):
        output_codec = "H.264 / MP4"
        warning = ""
        try:
            raw_path.unlink()
        except OSError:
            pass
    else:
        shutil.copyfile(raw_path, output_path)
        output_codec = "MPEG-4 / MP4"
        warning = "未找到可用的 H.264 编码器，已输出兼容性较低的 mp4v 视频。"
        try:
            raw_path.unlink()
        except OSError:
            pass

    elapsed = time.perf_counter() - start
    report(1.0, "处理完成")
    return VideoResult(
        output_path=str(output_path),
        counts=dict(counter.counts),
        events=all_events,
        frames_processed=processed,
        fps=fps,
        width=width,
        height=height,
        elapsed_seconds=elapsed,
        unique_tracks=tracker.tracks_created,
        line_orientation=line_orientation,
        line_position=float(line_position),
        output_codec=output_codec,
        warning=warning,
    )


def _label_text_properties(text: str, scale: float) -> tuple[int, int, int]:
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
    )
    return text_width, text_height, baseline


def draw_box(
    image: np.ndarray,
    box: Sequence[float],
    label: str,
    color: tuple[int, int, int],
    thickness: int = 2,
    font_scale: float = 0.55,
) -> None:
    """在图片上绘制检测框和带底色标签。"""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    text_width, text_height, baseline = _label_text_properties(label, font_scale)
    label_y1 = y1 - text_height - baseline - 8
    if label_y1 < 0:
        label_y1 = min(height - text_height - baseline - 8, y2 + 2)
    label_y1 = max(0, label_y1)
    label_y2 = label_y1 + text_height + baseline + 8
    label_x2 = min(width - 1, x1 + text_width + 10)
    cv2.rectangle(image, (x1, label_y1), (label_x2, label_y2), color, -1)
    cv2.putText(
        image,
        label,
        (x1 + 5, label_y2 - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_detection(image: np.ndarray, detection: Detection, label: str) -> None:
    color = CLASS_COLORS.get(detection.class_id, (255, 255, 255))
    draw_box(image, detection.box, label, color)


def draw_counts_panel(
    image: np.ndarray,
    counts: dict[str, int],
    title: str = "Vehicle counts",
) -> None:
    """在画面左上角绘制半透明分类计数面板。"""
    height, width = image.shape[:2]
    panel_width = min(330, width - 24)
    panel_height = 94
    x, y = 12, 12
    if panel_width < 150 or height < 120:
        return

    overlay = image.copy()
    cv2.rectangle(
        overlay, (x, y), (x + panel_width, y + panel_height), (15, 23, 42), -1
    )
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
    cv2.rectangle(
        image, (x, y), (x + panel_width, y + panel_height), (71, 85, 105), 1, cv2.LINE_AA
    )

    cv2.putText(
        image,
        title,
        (x + 12, y + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.line(image, (x + 10, y + 36), (x + panel_width - 10, y + 36), (71, 85, 105), 1)
    car = counts.get("car", 0)
    bus = counts.get("bus", 0)
    truck = counts.get("truck", 0)
    motorcycle = counts.get("motorcycle", 0)
    line_one = f"car {car:<4}   bus {bus:<4}"
    line_two = f"truck {truck:<3}  motorcycle {motorcycle:<3}"
    cv2.putText(
        image,
        line_one,
        (x + 12, y + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        line_two,
        (x + 12, y + 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )


def draw_counting_line(image: np.ndarray, counter: LineCounter) -> None:
    """绘制计数线，并在两端加上醒目标记。"""
    start, end = counter.line_coordinates(image.shape)
    color = (0, 235, 255)
    cv2.line(image, start, end, color, 3, cv2.LINE_AA)
    for point in (start, end):
        cv2.circle(image, point, 7, color, -1, cv2.LINE_AA)

    label = "COUNTING LINE"
    font_scale = 0.52
    text_width, text_height, baseline = _label_text_properties(label, font_scale)
    if counter.orientation == "horizontal":
        x = 14
        y = max(20, start[1] - 12)
    else:
        x = max(8, start[0] + 12)
        y = 26
    x = min(x, image.shape[1] - text_width - 8)
    bg_y2 = y + 4
    bg_y1 = bg_y2 - text_height - baseline - 8
    cv2.rectangle(image, (x - 4, bg_y1), (x + text_width + 6, bg_y2), (15, 23, 42), -1)
    cv2.putText(
        image,
        label,
        (x, bg_y2 - baseline - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        1,
        cv2.LINE_AA,
    )


def decode_image_bytes(data: bytes) -> np.ndarray:
    """把上传的图片字节解码为 BGR 数组。"""
    if not data:
        raise ValueError("图片数据为空")
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图片，请更换为 JPG/PNG 格式的图片")
    return image
