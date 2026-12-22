"""基于 YOLO 的智能车辆检测与自动计数系统（Streamlit 界面）。

运行方式：在项目根目录执行 `streamlit run app.py`。
核心检测、跟踪、计数逻辑全部在 core.py 中，本文件只负责交互与结果保存。
"""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

from core import (
    DISPLAY_CLASS_NAMES,
    OUTPUT_DIR,
    VEHICLE_EN_TO_ID,
    VEHICLE_ID_TO_ZH,
    VehicleDetector,
    decode_image_bytes,
    process_image,
    process_video,
    total_count,
)

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="智能车辆检测与自动计数系统",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
  :root {
    --ink: #0f172a;
    --muted: #64748b;
    --line: #e2e8f0;
    --brand: #2563eb;
    --brand-dark: #1d4ed8;
  }
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3.5rem;
    max-width: 1280px;
  }
  [data-testid="stToolbar"], #MainMenu { visibility: hidden; }
  section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
  }
  .hero {
    position: relative;
    overflow: hidden;
    padding: 2.1rem 2.3rem 2rem;
    margin-bottom: 1.25rem;
    border-radius: 22px;
    border: 1px solid rgba(148, 163, 184, .18);
    background:
      radial-gradient(circle at 92% 12%, rgba(56, 189, 248, .42), transparent 32%),
      linear-gradient(135deg, #0b1220 0%, #142b5f 56%, #0e7490 100%);
    box-shadow: 0 18px 45px rgba(15, 23, 42, .16);
    color: #f8fafc;
  }
  .hero .eyebrow {
    color: #93c5fd;
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
  }
  .hero h1 {
    color: #ffffff;
    font-size: 2.15rem;
    line-height: 1.25;
    font-weight: 750;
    margin: .45rem 0 .55rem;
    letter-spacing: -.02em;
  }
  .hero p {
    max-width: 880px;
    margin: 0;
    color: #dbeafe;
    font-size: 1rem;
    line-height: 1.8;
  }
  .hero .chips {
    display: flex;
    flex-wrap: wrap;
    gap: .55rem;
    margin-top: 1.15rem;
  }
  .hero .chip {
    padding: .30rem .68rem;
    border-radius: 999px;
    border: 1px solid rgba(191, 219, 254, .25);
    background: rgba(255, 255, 255, .10);
    color: #e0f2fe;
    font-size: .78rem;
  }
  .hint {
    padding: 1.45rem 1.4rem;
    border: 1px dashed #cbd5e1;
    border-radius: 16px;
    background: #ffffff;
    color: #64748b;
    line-height: 1.8;
  }
  .hint strong { color: #0f172a; }
  [role="tablist"] {
    gap: .35rem;
    padding: .32rem;
    border-radius: 13px;
    background: #e9eef7;
    border: 1px solid #dbe4f0;
  }
  [data-testid="stTab"] {
    height: auto;
    min-height: 0;
    padding: .58rem 1.05rem;
    border-radius: 9px;
    color: #475569;
    font-weight: 600;
  }
  [data-testid="stTab"][aria-selected="true"] {
    background: #ffffff;
    color: var(--brand-dark);
    box-shadow: 0 2px 8px rgba(15, 23, 42, .08);
  }
  [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }
  div[data-testid="stFileUploader"] {
    background: #ffffff;
    border-radius: 15px;
    padding: .35rem .45rem;
  }
  div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 15px;
    padding: 14px 16px;
    box-shadow: 0 5px 16px rgba(15, 23, 42, .04);
  }
  div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 600; }
  div[data-testid="stMetricValue"] { color: #0f172a; font-weight: 750; }
  div[data-testid="stButton"] > button[kind="primary"] {
    border-radius: 10px;
    font-weight: 650;
  }
  .small-note {
    color: #64748b;
    font-size: .86rem;
    line-height: 1.65;
  }
  .saved-path {
    word-break: break-all;
    color: #475569;
    font-size: .82rem;
  }
  .footer {
    margin-top: 2.4rem;
    padding-top: 1.1rem;
    border-top: 1px solid #e2e8f0;
    color: #94a3b8;
    font-size: .8rem;
    line-height: 1.8;
  }
  .footer a { color: #64748b; }
  @media (max-width: 760px) {
    .hero { padding: 1.45rem 1.25rem; border-radius: 17px; }
    .hero h1 { font-size: 1.55rem; }
    .hero p { font-size: .92rem; }
  }
</style>
"""


@st.cache_resource(show_spinner=False)
def get_detector() -> VehicleDetector:
    """整个 Streamlit 会话只加载一次 YOLO 模型，避免重复占用显存。"""
    return VehicleDetector()


def make_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def signature(uploaded_file) -> str:
    """用文件名和大小识别当前上传文件；文件更换时清空旧结果。"""
    return f"{uploaded_file.name}:{uploaded_file.size}"


def relative_path(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def file_size_text(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, num_bytes // 1024)} KB"


def build_summary(result, source_name: str, conf: float, iou: float) -> dict:
    return {
        "task": "image",
        "source": source_name,
        "model": "yolov8n.pt (COCO pretrained)",
        "confidence_threshold": round(float(conf), 2),
        "iou_threshold": round(float(iou), 2),
        "counts": result.counts,
        "counts_zh": {
            VEHICLE_ID_TO_ZH[VEHICLE_EN_TO_ID[name]]: result.counts[name]
            for name in DISPLAY_CLASS_NAMES
        },
        "total": total_count(result.counts),
        "detections": [
            {
                "class": det.label,
                "class_zh": VEHICLE_ID_TO_ZH.get(det.class_id, det.label),
                "confidence": round(float(det.confidence), 3),
                "box_xyxy": [int(v) for v in det.box],
            }
            for det in result.detections
        ],
    }


def save_image_result(result, uploaded_name: str, conf: float, iou: float) -> dict:
    stamp = make_stamp()
    image_path = OUTPUT_DIR / f"image_{stamp}.jpg"
    json_path = OUTPUT_DIR / f"image_{stamp}_result.json"
    ok, encoded = cv2.imencode(".jpg", result.annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("标注图片编码失败")
    image_bytes = encoded.tobytes()
    image_path.write_bytes(image_bytes)

    summary = build_summary(result, uploaded_name, conf, iou)
    summary["output_image"] = image_path.name
    json_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
    json_path.write_bytes(json_bytes)

    return {
        "counts": result.counts,
        "detections": len(result.detections),
        "elapsed": float(result.elapsed_seconds),
        "image_bytes": image_bytes,
        "json_bytes": json_bytes,
        "image_path": str(image_path),
        "json_path": str(json_path),
        "file_stem": f"image_{stamp}",
    }


def save_video_result(result, uploaded_name: str, conf: float, iou: float) -> dict:
    stamp = Path(result.output_path).stem
    json_path = OUTPUT_DIR / f"{stamp}_result.json"
    csv_path = OUTPUT_DIR / f"{stamp}_events.csv"

    summary = {
        "task": "video",
        "source": uploaded_name,
        "model": "yolov8n.pt (COCO pretrained)",
        "confidence_threshold": round(float(conf), 2),
        "iou_threshold": round(float(iou), 2),
        "counts": result.counts,
        "counts_zh": {
            VEHICLE_ID_TO_ZH[VEHICLE_EN_TO_ID[name]]: result.counts[name]
            for name in DISPLAY_CLASS_NAMES
        },
        "total_crossed": total_count(result.counts),
        "unique_tracks": result.unique_tracks,
        "frames_processed": result.frames_processed,
        "fps": round(float(result.fps), 2),
        "processed_resolution": [result.width, result.height],
        "line_orientation": result.line_orientation,
        "line_position": round(float(result.line_position), 2),
        "output_video": Path(result.output_path).name,
        "output_codec": result.output_codec,
        "elapsed_seconds": round(float(result.elapsed_seconds), 2),
    }
    json_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
    json_path.write_bytes(json_bytes)

    csv_bytes = _events_to_csv(result.events)
    csv_path.write_bytes(csv_bytes)
    return {
        "counts": result.counts,
        "video_path": result.output_path,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "json_bytes": json_bytes,
        "csv_bytes": csv_bytes,
        "elapsed": float(result.elapsed_seconds),
        "frames": result.frames_processed,
        "fps": float(result.fps),
        "line_orientation": result.line_orientation,
        "line_position": float(result.line_position),
        "unique_tracks": result.unique_tracks,
        "warning": result.warning,
        "resolution": [result.width, result.height],
        "codec": result.output_codec,
    }


def _events_to_csv(events: list[dict]) -> bytes:
    import io

    buffer = io.StringIO(newline="")
    fieldnames = ["track_id", "class_name", "class_name_zh", "frame_index", "timestamp_s"]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for event in events:
        writer.writerow({key: event.get(key, "") for key in fieldnames})
    return buffer.getvalue().encode("utf-8-sig")


def render_count_metrics(counts: dict[str, int]) -> None:
    columns = st.columns(4)
    for column, name in zip(columns, DISPLAY_CLASS_NAMES):
        class_id = VEHICLE_EN_TO_ID[name]
        with column:
            st.metric(label=VEHICLE_ID_TO_ZH[class_id], value=int(counts.get(name, 0)))


def clear_stale_image_result(uploaded) -> None:
    current = signature(uploaded)
    if st.session_state.get("image_signature") != current:
        st.session_state["image_signature"] = current
        st.session_state.pop("image_result", None)


def clear_stale_video_result(uploaded) -> None:
    current = signature(uploaded)
    if st.session_state.get("video_signature") != current:
        st.session_state["video_signature"] = current
        st.session_state.pop("video_result", None)


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 侧边栏：模型与检测参数
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ 检测设置")
    st.caption("参数会立即用于下一次图片或视频检测。")
    conf_threshold = st.slider(
        "置信度阈值",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="越高越严格，误检更少；越低越宽松，可检出更多目标。",
    )
    iou_threshold = st.slider(
        "NMS IoU 阈值",
        min_value=0.20,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="非极大值抑制的 IoU 阈值，用于合并重叠检测框。",
    )
    st.divider()

try:
    with st.spinner("正在加载本地 YOLOv8n 模型..."):
        detector = get_detector()
    model_error = ""
except Exception as exc:  # 模型缺失或 CUDA 环境异常时给出明确提示
    detector = None
    model_error = f"{type(exc).__name__}: {exc}"

with st.sidebar:
    st.markdown("### 🧠 运行信息")
    if detector is not None:
        st.success(f"模型已就绪：{detector.device_label}")
    else:
        st.error("模型未就绪")
    st.markdown("**模型**：YOLOv8n · COCO 预训练")
    st.markdown("**检测类别**：汽车 / 公交车 / 卡车 / 摩托车")
    st.caption("全部在本机推理，不调用付费 API，也不上传到云端。")
    st.divider()
    st.markdown("### 📁 结果保存")
    st.caption("每次检测自动保存到项目的 `outputs/` 目录，界面提供下载按钮。")

# ---------------------------------------------------------------------------
# 页首
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Computer Vision Course Project · Ultralytics YOLOv8</div>
      <h1>基于 YOLO 的智能车辆检测与自动计数系统</h1>
      <p>上传图片或交通视频，自动识别汽车、公交车、卡车和摩托车；通过自研 IoU 轻量跟踪与
      带滞回的越线计数规则，为车辆分配 Track ID 并避免重复计数。</p>
      <div class="chips">
        <span class="chip">图片检测</span>
        <span class="chip">视频跟踪</span>
        <span class="chip">越线计数</span>
        <span class="chip">结果保存</span>
        <span class="chip">本地免费运行</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if detector is None:
    st.error(
        "YOLO 模型加载失败。请确认项目 `models/yolov8n.pt` 存在；首次使用也可在联网状态下"
        "执行 `python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\"` 下载权重。"
    )
    st.code(model_error, language="text")
    st.stop()

tab_image, tab_video, tab_help = st.tabs(["🖼️ 图片检测", "🎬 视频跟踪计数", "📖 使用说明"])

# ---------------------------------------------------------------------------
# 图片检测
# ---------------------------------------------------------------------------
with tab_image:
    st.markdown("### 上传图片，识别车辆类别")
    st.caption(
        "支持 JPG、JPEG、PNG 图片。上传后可检测汽车、公交车、卡车和摩托车，"
        "并查看标注框、类别、置信度与分类数量。"
    )
    image_upload = st.file_uploader(
        "选择一张道路图片",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
        label_visibility="collapsed",
    )

    if image_upload is None:
        st.markdown(
            """
            <div class="hint">
              <strong>从一张图片开始</strong><br>
              上传包含车辆的道路照片，点击“开始图片检测”。系统会在右侧显示标注结果，
              并自动保存标注图片和 JSON 计数结果。<br>
              建议先使用 <code>assets/sample_city.jpg</code>
              （汽车、公交车、卡车、摩托车齐全）体验。
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        clear_stale_image_result(image_upload)
        image_bytes = image_upload.getvalue()
        try:
            image_bgr = decode_image_bytes(image_bytes)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        st.caption(f"当前文件：{image_upload.name} · {file_size_text(image_upload.size)}")
        action_col, info_col = st.columns([1.05, 3.2], vertical_alignment="center")
        with action_col:
            run_image = st.button(
                "开始图片检测",
                key="run_image",
                type="primary",
                width="stretch",
            )
        with info_col:
            st.caption("检测框颜色：汽车橙色 · 公交车绿色 · 卡车蓝色 · 摩托车紫色")

        if run_image:
            try:
                with st.spinner("YOLO 正在分析图片..."):
                    image_result = process_image(
                        image_bgr,
                        detector,
                        conf=conf_threshold,
                        iou=iou_threshold,
                    )
                    saved_image = save_image_result(
                        image_result,
                        image_upload.name,
                        conf=conf_threshold,
                        iou=iou_threshold,
                    )
                st.session_state["image_result"] = saved_image
                st.toast("图片检测完成，结果已保存。")
            except Exception as exc:
                st.error(f"图片检测失败：{exc}")
                st.session_state.pop("image_result", None)

        image_result_data = st.session_state.get("image_result")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**原始图片**")
            st.image(image_bytes, width="stretch")
        with right:
            st.markdown("**检测结果**")
            if image_result_data is None:
                st.markdown(
                    '<div class="hint">点击“开始图片检测”后，标注图片会显示在这里。</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.image(image_result_data["image_bytes"], width="stretch")

        if image_result_data is not None:
            st.markdown("### 分类统计")
            render_count_metrics(image_result_data["counts"])
            total = total_count(image_result_data["counts"])
            st.caption(
                f"共检测到 {total} 辆车，其中包含 {image_result_data['detections']} 个车辆检测框；"
                f"推理耗时 {image_result_data['elapsed']:.2f} 秒。"
            )
            download_left, download_right = st.columns(2)
            with download_left:
                st.download_button(
                    "下载标注图片",
                    data=image_result_data["image_bytes"],
                    file_name=f"{image_result_data['file_stem']}.jpg",
                    mime="image/jpeg",
                    key="download_image",
                    width="stretch",
                )
            with download_right:
                st.download_button(
                    "下载计数结果（JSON）",
                    data=image_result_data["json_bytes"],
                    file_name=f"{image_result_data['file_stem']}_result.json",
                    mime="application/json",
                    key="download_image_json",
                    width="stretch",
                )
            st.caption(
                "已保存："
                f"`{relative_path(image_result_data['image_path'])}`、"
                f"`{relative_path(image_result_data['json_path'])}`"
            )

# ---------------------------------------------------------------------------
# 视频检测、跟踪与计数
# ---------------------------------------------------------------------------
with tab_video:
    st.markdown("### 上传视频，跟踪车辆并统计越线数量")
    st.caption(
        "逐帧检测并用自研 IoU 跟踪器分配唯一 Track ID；车辆越过计数线时按类别加一，"
        "同一 Track ID 只计一次。建议使用 5–30 秒的短视频。"
    )
    video_upload = st.file_uploader(
        "选择一段交通视频",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        key="video_uploader",
        label_visibility="collapsed",
    )

    if video_upload is None:
        st.markdown(
            """
            <div class="hint">
              <strong>从一段短视频开始</strong><br>
              上传固定机位的道路视频，选择计数线方向与位置后开始处理。默认水平计数线位于画面
              下方 78% 处，适合车辆由远及近驶出画面的场景；若车辆左右横穿画面，请改用垂直计数线。<br>
              示例视频：<code>assets/sample_traffic.mp4</code>。
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        clear_stale_video_result(video_upload)
        st.caption(f"当前文件：{video_upload.name} · {file_size_text(video_upload.size)}")
        settings_left, settings_right = st.columns(2, gap="large")
        with settings_left:
            line_orientation = st.radio(
                "计数线方向",
                options=["horizontal", "vertical"],
                format_func=lambda value: "水平线（车辆上下越线）"
                if value == "horizontal"
                else "垂直线（车辆左右越线）",
                horizontal=False,
                key="line_orientation",
            )
        with settings_right:
            line_position = st.slider(
                "计数线位置（占画面比例）",
                min_value=0.20,
                max_value=0.90,
                value=0.78,
                step=0.02,
                key="line_position",
                help="百分数从画面顶部或左侧开始计算。",
            )
        st.caption("黄色线为计数线；车辆中心越过该线时计数。修改参数后需要重新点击开始按钮。")

        run_video = st.button(
            "开始视频检测与计数",
            key="run_video",
            type="primary",
            width="stretch",
        )

        if run_video:
            suffix = Path(video_upload.name).suffix.lower()
            if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
                suffix = ".mp4"
            stamp = make_stamp()
            input_path = OUTPUT_DIR / f"input_{stamp}{suffix}"
            output_path = OUTPUT_DIR / f"video_{stamp}.mp4"
            input_path.write_bytes(video_upload.getvalue())
            progress_bar = st.progress(0.0, text="准备处理视频...")
            last_percent = {"value": -1}

            def on_progress(fraction: float, message: str) -> None:
                percent = int(round(fraction * 100))
                if percent != last_percent["value"]:
                    progress_bar.progress(
                        max(0.0, min(1.0, fraction)),
                        text=f"{message}（{percent}%）",
                    )
                    last_percent["value"] = percent

            try:
                result = process_video(
                    input_path,
                    output_path,
                    detector,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    line_orientation=line_orientation,
                    line_position=line_position,
                    progress_callback=on_progress,
                )
                saved_video = save_video_result(
                    result,
                    video_upload.name,
                    conf=conf_threshold,
                    iou=iou_threshold,
                )
                st.session_state["video_result"] = saved_video
                st.toast("视频处理完成，结果已保存。")
            except Exception as exc:
                st.error(f"视频处理失败：{exc}")
                st.session_state.pop("video_result", None)
            finally:
                progress_bar.empty()
                try:
                    input_path.unlink(missing_ok=True)
                except OSError:
                    pass

        video_result_data = st.session_state.get("video_result")
        if video_result_data is not None:
            st.markdown("### 处理结果")
            if video_result_data.get("warning"):
                st.warning(video_result_data["warning"])
            video_path = Path(video_result_data["video_path"])
            if not video_path.exists():
                st.error("结果视频文件不存在，请重新处理。")
            else:
                st.video(str(video_path))
                st.caption(
                    f"共处理 {video_result_data['frames']} 帧，画面分辨率 "
                    f"{video_result_data['resolution'][0]}×{video_result_data['resolution'][1]}，"
                    f"耗时 {video_result_data['elapsed']:.1f} 秒；"
                    f"累计建立 {video_result_data['unique_tracks']} 条轨迹（含未越线车辆）。"
                )

            st.markdown("### 越线分类计数")
            render_count_metrics(video_result_data["counts"])
            orientation_text = (
                "水平线" if video_result_data["line_orientation"] == "horizontal" else "垂直线"
            )
            st.caption(
                f"计数线：{orientation_text}，位置 {video_result_data['line_position']:.0%}；"
                f"共 {total_count(video_result_data['counts'])} 辆车越过计数线。"
            )

            download_a, download_b, download_c = st.columns(3)
            with download_a:
                st.download_button(
                    "下载结果视频",
                    data=video_path.read_bytes(),
                    file_name=video_path.name,
                    mime="video/mp4",
                    key="download_video",
                    width="stretch",
                )
            with download_b:
                st.download_button(
                    "下载计数结果（JSON）",
                    data=video_result_data["json_bytes"],
                    file_name=Path(video_result_data["json_path"]).name,
                    mime="application/json",
                    key="download_video_json",
                    width="stretch",
                )
            with download_c:
                st.download_button(
                    "下载越线事件（CSV）",
                    data=video_result_data["csv_bytes"],
                    file_name=Path(video_result_data["csv_path"]).name,
                    mime="text/csv",
                    key="download_video_csv",
                    width="stretch",
                )
            st.caption(
                "已保存："
                f"`{relative_path(video_path)}`、"
                f"`{relative_path(video_result_data['json_path'])}`、"
                f"`{relative_path(video_result_data['csv_path'])}`"
            )

# ---------------------------------------------------------------------------
# 使用说明
# ---------------------------------------------------------------------------
with tab_help:
    st.markdown("### 操作流程")
    st.markdown(
        """
        1. **图片检测**：上传道路图片 → 点击“开始图片检测” → 查看标注图和四类车辆数量 →
           下载标注图片与 JSON 结果。
        2. **视频跟踪计数**：上传短视频 → 选择计数线方向与位置 → 点击“开始视频检测与计数” →
           等待逐帧处理 → 查看结果视频、分类计数和越线事件记录。
        3. **结果保存**：所有结果自动写入项目的 `outputs/` 目录；界面上的下载按钮可单独保存。
        """
    )

    st.markdown("### 参数怎么调")
    st.markdown(
        """
        - **置信度阈值**：默认 0.25。误检较多时提高到 0.35–0.50；远处小目标漏检时可降低到 0.15–0.20。
        - **NMS IoU 阈值**：默认 0.45。同一辆车出现多个重叠框时可适当降低。
        - **计数线位置**：水平线从画面上方向下计算，默认 78%。车辆由远及近行驶时，把线放在车辆
          驶出画面的位置附近，计数更稳定。
        - **计数线方向**：车辆主要上下运动用水平线；主要左右横穿用垂直线。
        """
    )

    st.markdown("### 跟踪与去重逻辑")
    st.markdown(
        """
        跟踪器为车辆维护 `Track ID`、类别、检测框和命中次数。相邻帧中同类别、IoU 超过阈值的
        检测框会继承已有 ID；连续丢失超过 20 帧的轨迹会被删除。计数器带有 6 像素滞回带，
        只有轨迹中心从计数线一侧明确移动到另一侧才计数；计数后将该轨迹标记为 `counted`，
        因此同一 ID 不会重复累加。计数事件会记录帧号、时间戳、Track ID 和类别。
        """
    )

    st.markdown("### 环境与素材")
    st.markdown(
        """
        - **运行环境**：Python 3.10+、Ultralytics YOLOv8、OpenCV、Streamlit，建议安装 CUDA 版 PyTorch 使用本机 GPU。
        - **模型**：`models/yolov8n.pt`，COCO 预训练权重，仅保留 car、bus、truck、motorcycle 四类。
        - **演示素材**：`assets/sample_city.jpg`（图片检测）、`assets/sample_traffic.mp4`（视频跟踪计数）。
        - **结果视频**：MP4（H.264）保存，不保留原视频音轨；若缺少 H.264 编码器会退回 mp4v 并给出提示。
        """
    )

    st.markdown("### 已知限制")
    st.markdown(
        """
        - 使用通用 COCO 预训练模型，不是专门训练的交通场景模型；夜间、严重遮挡、远距离小目标和
          低分辨率画面可能漏检或类别混淆。
        - IoU 跟踪适合固定机位短视频；车辆高速交叉、长时间遮挡或镜头剧烈移动时可能发生 ID 切换。
        - 计数线是几何规则，只统计越线车辆，不判断真实车道，也不输出速度等交通参数。
        - 仅用于课程学习和演示，不作为交通管理或安全决策依据。
        """
    )

    st.markdown("### 参考项目")
    st.markdown(
        """
        - [Ultralytics YOLO 开源源码](https://github.com/ultralytics/ultralytics)
        - [Ultralytics 官方文档](https://docs.ultralytics.com/)
        - 本项目在 Ultralytics YOLOv8 预训练模型基础上进行二次开发，自行实现跟踪、计数、可视化与界面。
        """
    )

st.markdown(
    """
    <div class="footer">
      基于 YOLO 的智能车辆检测与自动计数系统 · 计算机视觉课程设计<br>
      YOLOv8 模型与 Ultralytics 代码遵循 AGPL-3.0 许可，本项目仅用于课程学习与演示。
    </div>
    """,
    unsafe_allow_html=True,
)
