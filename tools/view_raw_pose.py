"""Export the source frame and the Viser view used on slide 1."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np
from PIL import Image
import viser


# Connections from the course's PoseViser, using MediaPipe landmark indices.
BONES = np.array([
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
])


def find_browser():
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        executable = shutil.which(name)
        if executable:
            return Path(executable)
    candidates = [
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    ]
    for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if name in os.environ:
            root = Path(os.environ[name])
            candidates.extend([root / "Microsoft/Edge/Application/msedge.exe",
                               root / "Google/Chrome/Application/chrome.exe"])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Install Edge, Chrome or Chromium, or pass --browser with its executable path.")


def read_source_frame(video, frame, expected_fps):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        if not math.isclose(cap.get(cv2.CAP_PROP_FPS), expected_fps, rel_tol=1e-5):
            raise ValueError("Video frame rate differs from the pose archive.")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot read source video frame {frame}.")
    finally:
        cap.release()
    if image.shape[:2] != (540, 960):
        raise ValueError("The report crop expects the original 960 x 540 Side Leg Raise video.")
    # Crop used on slide 1. Coordinates are relative to the original video.
    return Image.fromarray(cv2.cvtColor(image[46:529, 256:712], cv2.COLOR_BGR2RGB))


def render_pose(joints, browser):
    server = viser.ViserServer(host="127.0.0.1", port=8080, verbose=False)
    profile = tempfile.mkdtemp(prefix="viser-pose-")
    process = None
    try:
        server.scene.set_up_direction("+y")
        server.scene.world_axes.visible = False
        server.scene.add_point_cloud("/pose/joints", joints, colors=(0, 119, 179),
                                     point_size=0.032, point_shape="circle",
                                     point_shading="flat", precision="float32")
        server.scene.add_line_segments("/pose/bones", joints[BONES], colors=(30, 72, 100),
                                       thickness=0.013, thickness_units="world")
        # Let Viser handle a normal local request before opening the capture browser.
        url = f"http://127.0.0.1:{server.get_port()}/?fixedDpr=0.75"
        local_http = build_opener(ProxyHandler({}))
        with local_http.open(url, timeout=10) as page:
            if page.headers.get_content_type() != "text/html" or not page.read():
                raise RuntimeError("Viser did not serve its viewer page.")

        # Disable speculative connections in this temporary browser profile only.
        settings = Path(profile) / "Default" / "Preferences"
        settings.parent.mkdir()
        settings.write_text(json.dumps({"net": {"network_prediction_options": 2}}), encoding="utf-8")
        process = subprocess.Popen([
            str(browser), "--headless=new", "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-sync", "--disable-background-networking",
            "--disable-component-update", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
            "--window-size=1320,940", f"--user-data-dir={profile}",
            # Fix the render scale used in the report instead of adapting it to browser FPS.
            url,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + 45
        while not server.get_clients():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("No Viser client connected. Check the selected browser and WebGL support.")
            time.sleep(0.1)
        client = next(iter(server.get_clients().values()))
        position = (-0.22, -0.13, 8.0)
        fov = math.radians(11.45)
        client.camera.position = position
        client.camera.look_at = (position[0], position[1], 0.)
        client.camera.up_direction = (0., 1., 0.)
        client.camera.fov = fov
        # Viser sizes point sprites from the live camera before rendering the PNG.
        time.sleep(1)
        image = client.get_render(660, 880, wxyz=(0., 1., 0., 0.), position=position,
                                  fov=fov, transport_format="png", timeout=30)
        rgba = Image.fromarray(image).convert("RGBA")
        if not rgba.getchannel("A").getbbox():
            raise RuntimeError("Viser returned an empty scene.")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        return background.convert("RGB")
    finally:
        server.stop()
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=8)
        shutil.rmtree(profile, ignore_errors=True)


def export_frame(pose_file, video, frame, output, browser):
    with np.load(pose_file, allow_pickle=False) as poses:
        indices = np.flatnonzero(poses["frames"] == frame)
        if len(indices) != 1:
            raise ValueError(f"Frame {frame} has no unique detection in {pose_file}.")
        joints = poses["raw"][indices[0]]
        fps = float(poses["fps"])
    if joints.shape != (33, 3) or not np.isfinite(joints).all():
        raise ValueError("Expected 33 finite XYZ landmarks.")
    source = read_source_frame(video, frame, fps)
    view = render_pose(joints, browser)
    output.mkdir(parents=True, exist_ok=True)
    source.save(output / f"source_frame_{frame:04d}.png")
    view.save(output / f"viser_frame_{frame:04d}.png")
    print(f"Source frame {frame}, {frame / fps:.5f} s, 33 raw joints. PNGs saved in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True, help="poses.npz from the analysis")
    parser.add_argument("--video", type=Path, required=True, help="Original Side Leg Raise video")
    parser.add_argument("--frame", type=int, default=105, help="Zero-based frame in the source video")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--browser", type=Path, help="Edge, Chrome or Chromium executable")
    args = parser.parse_args()
    try:
        export_frame(args.poses, args.video, args.frame, args.output, args.browser or find_browser())
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
