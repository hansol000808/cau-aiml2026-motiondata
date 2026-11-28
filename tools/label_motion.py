"""Label three-character Blender renders and optionally encode their original timing."""

import argparse
import csv
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def find_font(override, bold=False):
    if override:
        return str(override)
    if os.name == "nt":
        fonts = Path(os.environ.get("WINDIR","C:/Windows")) / "Fonts"
        path = fonts / ("malgunbd.ttf" if bold else "malgun.ttf")
        if path.is_file():
            return str(path)
    for path in [Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]:
        if path.is_file():
            return str(path)
    try:
        path = subprocess.check_output(["fc-match", "-f", "%{file}", ":lang=ko"],
                                       text=True).strip()
        if path and Path(path).is_file():
            return path
    except (FileNotFoundError,subprocess.CalledProcessError):
        pass
    raise ValueError("Please supply a Korean-capable TrueType or OpenType font using --font")


def read_ankles(files):
    series = []
    for file in files:
        with file.open(encoding="utf-8-sig", newline="") as stream:
            tracks = {int(row["frame"]): 100*float(row["x"]) for row in csv.DictReader(stream)
                      if int(row["landmark"]) == 27}
        if not tracks or (series and set(tracks) != set(series[0])):
            raise ValueError("All three CSV files must contain the same source frames")
        series.append(tracks)
    return series


def with_labels(image_path, fps, font_path, title_font_path, custom_label, ankle_tracks):
    src = Image.open(image_path).convert("RGBA")
    width, height = src.size
    scale = width / 1500
    header, footer = round(64*scale), round(54*scale)
    detail = round(128*scale) if ankle_tracks else 0
    canvas = Image.new("RGBA", (width, height+header+detail+footer), "white")
    canvas.alpha_composite(src, (0,header))
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(title_font_path, round(30*scale))
    legend = ImageFont.truetype(font_path, round(21*scale))
    labels = ["원본", "제공 높이 보정", custom_label]
    for i, label in enumerate(labels):
        col = (i+.5)*width/3
        draw.text((col,header//2), label, anchor="mm", font=title, fill="#123C57")
        if i:
            x = i*width/3
            draw.line((x, header//4, x, height+header-10*scale), fill="#DCE4E8", width=max(1,round(2*scale)))
    frame_id = int(image_path.stem.split("_")[-1])
    if ankle_tracks:
        y0 = height+header
        left_bound = math.floor(min(min(s.values()) for s in ankle_tracks))
        right_bound = math.ceil(max(max(s.values()) for s in ankle_tracks))
        right_bound = max(right_bound, left_bound+1)
        draw.rectangle((0,y0,width,y0+detail),fill="#F3F7F8")
        note = ImageFont.truetype(font_path,round(21*scale))
        ticks = ImageFont.truetype(font_path,round(17*scale))
        draw.text((width/2,y0+round(20*scale)), "지지하는 왼쪽 발목의 좌우 위치 (cm)     굵은 선  전체 구간 범위     주황 점  현재 프레임",
                  font=note, anchor="mm", fill="#24485A")
        for i,track in enumerate(ankle_tracks):
            x0 = (i+0.10)*width/3
            x1 = (i+0.90)*width/3
            def xpos(value):
                return x0+(value-left_bound)/(right_bound-left_bound)*(x1-x0)
            line_y = y0+round(64*scale)
            draw.line((x0,line_y,x1,line_y),fill="#899CA7",width=max(1,round(2*scale)))
            for tick in range(left_bound,right_bound+1):
                x = xpos(tick)
                draw.line((x,line_y-6*scale,x,line_y+10*scale),fill="#66818F",
                          width=max(1,round(2*scale)))
                draw.text((x,y0+94*scale), str(tick), font=ticks, anchor="mm",fill="#355464")
            draw.line((xpos(min(track.values())),line_y,xpos(max(track.values())),line_y),
                      fill="#248188",width=max(2,round(8*scale)))
            x, radius = xpos(track[frame_id]), 8*scale
            draw.ellipse((x-radius,line_y-radius,x+radius,line_y+radius), fill="#D85519",
                         outline="white",width=max(1,round(2*scale)))
    y = height+header+detail+footer//2
    draw.text((round(26*scale),y), f"원본 프레임 {frame_id}  |  {frame_id/fps:.2f}초", font=legend,
              anchor="lm", fill="#264858")
    draw.text((width-round(26*scale),y), "청록 격자  높이 0 기준면     주황 점  양쪽 발끝 좌표",
              font=legend, anchor="rm", fill="#384E5A")
    return canvas.convert("RGB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("renders", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--movie", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--custom-label", default="높이 보정 + 지지발 고정")
    p.add_argument("--ankle-csv", nargs=3, type=Path, metavar=("RAW", "BASIC", "CUSTOM"))
    p.add_argument("--font", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(args.renders.glob("frame_*.png"))
    if not files:
        raise SystemExit("No rendered frames")
    container = None
    stream = None
    regular, bold = find_font(args.font), find_font(args.font,True)
    ankle_tracks = read_ankles(args.ankle_csv) if args.ankle_csv else []
    frame_ids = [int(f.stem.split("_")[-1]) for f in files]
    if args.movie and len(frame_ids)>1 and any(b-a!=args.stride for a,b in zip(frame_ids,frame_ids[1:])):
        raise ValueError("Video export requires uniform source-frame spacing; use selected stills otherwise")
    try:
        for index, f in enumerate(files):
            image = with_labels(f,args.fps,regular,bold,args.custom_label,ankle_tracks)
            if args.movie:
                import av

                rate = Fraction(str(args.fps)).limit_denominator(100000)/args.stride
                width, height = image.size
                image = image.crop((0, 0, width-width%2, height-height%2))
                if container is None:
                    container = av.open(str(args.movie),"w",options={"movflags":"+faststart"})
                    stream = container.add_stream("libx264", rate=rate)
                    stream.width, stream.height = image.size
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"crf":"17","preset":"medium"}
                frame = av.VideoFrame.from_ndarray(np.asarray(image),format="rgb24")
                frame.pts, frame.time_base = index, 1/rate
                for packet in stream.encode(frame):
                    container.mux(packet)
            else:
                image.save(args.output/f.name)
        if stream is not None:
            for packet in stream.encode():
                container.mux(packet)
    finally:
        if container is not None:
            container.close()


if __name__ == "__main__":
    main()
