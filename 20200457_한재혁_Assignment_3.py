import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import find_peaks


def extract_pose(video, start, end):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if fps <= 0 or not np.isfinite(fps):
        cap.release()
        raise ValueError("Invalid video frame rate")
    frame_ids, world, image, visibility = [], [], [], []
    frame = 0
    last = int(np.floor(end * fps)) if end is not None else None
    try:
        with mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=2, smooth_landmarks=True,
            enable_segmentation=False, min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while last is None or frame <= last:
                ok, bgr = cap.read()
                if not ok:
                    break
                result = pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if frame >= int(np.ceil(start * fps)) and result.pose_world_landmarks:
                    points = result.pose_world_landmarks.landmark
                    frame_ids.append(frame)
                    world.append([(p.x, -p.y, p.z) for p in points])
                    image.append([(p.x, p.y) for p in result.pose_landmarks.landmark])
                    visibility.append([p.visibility for p in points])
                frame += 1
    finally:
        cap.release()
    if len(frame_ids) < 3:
        raise ValueError("Fewer than three detected frames in the requested interval")
    return dict(frames=np.asarray(frame_ids), raw=np.asarray(world), image=np.asarray(image),
                visibility=np.asarray(visibility), fps=np.asarray(fps),
                decoded_end=np.asarray(frame - 1), width=np.asarray(width))


def height_correction(raw):
    corrected = raw.copy()
    ground = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    corrected[:, :, 1] = np.maximum(raw[:, :, 1] - ground[:, None], 0)
    return corrected


def heel_anchor(basic, heel):
    corrected = basic.copy()
    reference = np.median(basic[:10, heel, 0])
    corrected[:, :, 0] += (reference - basic[:, heel, 0])[:, None]
    return corrected


def contiguous_segments(frames):
    return np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) != 1) + 1)


def mean_five(x, segments):
    filtered = x.copy()
    for indices in segments:
        padded = np.pad(x[indices], 2, mode="edge")
        filtered[indices] = np.convolve(padded, np.ones(5) / 5, mode="valid")
    return filtered


def peaks(signal, segments, fps, prominence):
    positions = []
    for indices in segments:
        local, _ = find_peaks(signal[indices], prominence=prominence,
                              distance=max(1, round(fps)))
        positions.extend(indices[local])
    return np.asarray(positions, dtype=int)


def summarize(data, basic, corrected, side, start, end):
    raw, frames, image = data["raw"], data["frames"], data["image"]
    fps, width = float(data["fps"]), int(data["width"])
    ankle, toe = (27, 31) if side == "left" else (28, 32)
    opposite = 55 - ankle
    segments = contiguous_segments(frames)
    x = basic[:, ankle, 0]
    average = mean_five(x, segments)
    gap = np.abs(basic[:, 27, 0] - basic[:, 28, 0])
    gap_after = np.abs(corrected[:, 27, 0] - corrected[:, 28, 0])
    screen_gap = np.abs(image[:, 27, 0] - image[:, 28, 0])
    peak = peaks(gap, segments, fps, 0.15)
    ground = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    result = {
        "requested_seconds": [start, end], "fps": fps, "width_px": width,
        "support_side": side, "first_last_detected_frame": [int(frames[0]), int(frames[-1])],
        "detected_frames": len(frames), "requested_frame_count":
            int(np.floor(end * fps)) - int(np.ceil(start * fps)) + 1,
        "last_decoded_frame": int(data["decoded_end"]),
        "image_support_ankle_x_span_px": float(np.ptp(image[:, ankle, 0]) * width),
        "image_moving_ankle_x_span_px": float(np.ptp(image[:, opposite, 0]) * width),
        "raw_lower_toe_y_range_cm": [float(ground.min() * 100), float(ground.max() * 100)],
        "basic_lower_toe_max_abs_y_cm": float(np.abs(np.minimum(basic[:,31,1], basic[:,32,1])).max() * 100),
        "support_ankle_x_span_cm": {
            "raw": float(100 * np.ptp(raw[:, ankle, 0])), "baseline": float(100 * np.ptp(x)),
            "five_frame_mean": float(100 * np.ptp(average)),
            "heel_anchor": float(100 * np.ptp(corrected[:, ankle, 0]))},
        "support_toe_x_span_cm": {"baseline": float(100 * np.ptp(basic[:, toe, 0])),
                                  "heel_anchor": float(100 * np.ptp(corrected[:, toe, 0]))},
        "ankle_gap_peaks_frame": frames[peak].tolist(),
        "ankle_gap_peaks_cm": (100 * gap[peak]).tolist(),
        "heel_anchor_peaks_frame": frames[peaks(gap_after, segments, fps, 0.15)].tolist(),
        "heel_anchor_peaks_cm": (100 * gap_after[peak]).tolist(),
        "gap_max_change_cm": float(100 * np.abs(gap_after - gap).max()),
        "image_ankle_gap_peaks_frame": frames[peaks(screen_gap, segments, fps, 0.04)].tolist(),
    }
    return result


def plot_traces(path, data, basic, corrected, side):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    frames = data["frames"]
    ankle = 27 if side == "left" else 28
    x = basic[:, ankle, 0]
    segments = contiguous_segments(frames)
    avg = mean_five(x, segments)
    figure = Figure(figsize=(9, 5.1), constrained_layout=True)
    FigureCanvasAgg(figure)
    upper, lower = figure.subplots(2, 1, sharex=True)
    for number, idx in enumerate(segments):
        items = [(x, "Height only", "#505c67", "-"), (avg, "5-frame mean", "#c47b19", ":"),
                 (corrected[:, ankle, 0], "Heel anchor", "#006e81", "-")]
        for trace, label, color, style in items:
            upper.plot(frames[idx], 100 * (trace[idx] - trace[0]), style,
                       label=label if number == 0 else None, color=color, linewidth=1.7)
        for seq, label, color, style in [(basic, "Height only", "#505c67", "-"),
                                        (corrected, "Heel anchor", "#008c93", "--")]:
            lower.plot(frames[idx], 100 * np.abs(seq[idx, 27, 0] - seq[idx, 28, 0]), style,
                       color=color, label=label if number == 0 else None, linewidth=1.9)
    upper.set_ylabel("Support ankle x\nfrom first frame (cm)")
    lower.set_ylabel("Lateral ankle gap (cm)")
    lower.set_xlabel("Source video frame (0-based)")
    for axis in (upper, lower):
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="upper right", ncol=3, fontsize=9)
    figure.savefig(path, dpi=170)


def export_csv(path, frames, xyz, visibility):
    with path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
        for frame, points, scores in zip(frames, xyz, visibility):
            for joint, (point, score) in enumerate(zip(points, scores)):
                writer.writerow([frame, joint, *point, score])


def analyze(video, start, end, side, output):
    output.mkdir(parents=True, exist_ok=True)
    data = extract_pose(video, start, end)
    np.savez_compressed(output / "poses.npz", **data)
    basic = height_correction(data["raw"])
    corrected = heel_anchor(basic, 29 if side == "left" else 30)
    for name, xyz in [("raw", data["raw"]), ("baseline", basic), ("custom", corrected)]:
        export_csv(output / (name + ".csv"), data["frames"], xyz, data["visibility"])
    metrics = summarize(data, basic, corrected, side, start, end)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_traces(output / "motion_traces.png", data, basic, corrected, side)
    return metrics


def report_video(folder, filename, expected_sha256):
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / filename
    if video.is_file() and hashlib.sha256(video.read_bytes()).hexdigest() == expected_sha256:
        return video

    url = "https://storage.googleapis.com/sworkit-assets/video/ios/" + filename
    print(f"다운로드: {url}", flush=True)
    with urlopen(url, timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != expected_sha256:
        raise ValueError(f"보고서에 사용한 원본과 다운로드한 파일이 다릅니다: {url}")

    download = NamedTemporaryFile(dir=folder, delete=False)
    temp = Path(download.name)
    try:
        with download:
            download.write(contents)
        temp.replace(video)
    finally:
        temp.unlink(missing_ok=True)
    return video


def run_report():
    try:
        from tools.view_raw_pose import export_frame, find_browser
    except ModuleNotFoundError as error:
        if error.name not in ("tools", "tools.view_raw_pose"):
            raise
        raise SystemExit("GitHub 저장소의 압축을 풀고 tools 폴더가 보이는 위치에서 제출용 파일을 실행하세요.") from None

    root = Path(__file__).resolve().parent
    browser = find_browser()
    side = report_video(root / "videos", "side-leg-raise.mp4",
                        "896c2522960429c7aa51895ed025c8f6af762b858dcc998e4e52255b75fc28da")
    lunge = report_video(root / "videos", "forward-lunge.mp4",
                         "bfef6bb20285b2e1055c08888627ffc5e9fed5579906ef1ecb0e57f51997cd82")

    print("옆으로 다리 들기: 0.90~7.35초 분석", flush=True)
    analyze(side, 0.90, 7.35, "left", root / "results")
    export_frame(root / "results" / "poses.npz", side, 105, root / "slide1", browser)

    print("전방 런지: 0~5.29초 분석", flush=True)
    metrics = analyze(lunge, 0, 5.29, "left", root / "lunge-results")
    span = metrics["support_ankle_x_span_cm"]
    print(f"4장 영상 속 왼쪽 발목의 가로 이동 폭: {metrics['image_support_ankle_x_span_px']:.1f} px")
    print(f"4장 뒤꿈치 보정 전후 3D 좌우 이동 폭: {span['baseline']:.2f} → {span['heel_anchor']:.2f} cm")
    print(f"런지 측정값: {root / 'lunge-results' / 'metrics.json'}")


def main():
    if len(sys.argv) == 1:
        run_report()
        return
    parser = argparse.ArgumentParser(description="Run without arguments to reproduce the report, or specify a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0.90, help="First second to analyze")
    parser.add_argument("--end", type=float, default=7.35, help="Last second to analyze")
    parser.add_argument("--support", choices=["left", "right"], default="left",
                        help="Stationary support foot in the selected clip")
    parser.add_argument("--output", type=Path, default=Path("motion_results"))
    args = parser.parse_args()
    if not 0 <= args.start < args.end:
        parser.error("Expected 0 <= start < end")
    metrics = analyze(args.video, args.start, args.end, args.support, args.output)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
