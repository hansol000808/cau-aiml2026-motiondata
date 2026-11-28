# 과제 3 | 옆으로 다리 들기 동작의 3D 관절 보정

- **문제** 옆으로 다리를 들 때 바닥을 짚은 왼발의 3D 좌표에서 좌우 흔들림 발생
- **보정 기준** 처음 검출된 10개 프레임에서 왼쪽 뒤꿈치 x좌표의 중앙값
- **보정 방법** 수업의 지면 높이 보정 후, 왼쪽 뒤꿈치가 기준 위치에 오도록 모든 관절을 좌우로 이동

**분석 영상** Sworkit [옆으로 다리 들기 (0.90~7.35초)](https://sworkit.com/exercise/side-leg-raise) / [전방 런지 (0~5.29초)](https://sworkit.com/exercise/forward-lunges)

## 실행 방법

**실행 환경** Windows, Python 3.9.25, Edge 또는 Chrome

1. GitHub에서 **Code → Download ZIP** 선택 후 압축 해제
2. `tools` 폴더가 보이는 위치에서 PowerShell 열기

**처음 한 번만** 영문 경로에 가상환경 생성 후 패키지 설치

```powershell
$venv = Join-Path $env:LOCALAPPDATA 'venvs\motion3d-a3'
py -3.9 -m venv $venv
$python = Join-Path $venv 'Scripts\python.exe'
& $python -m pip install -r tools/requirements.txt
```

`py -3.9` 명령을 찾을 수 없는 경우, 설치된 Python 3.9의 실행 경로 사용

**제출용 파일 실행** (같은 PowerShell 창)

```powershell
& $python '.\20200457_한재혁_Assignment_3.py'
```

첫 실행 시 원본 영상 2개와 자세 추정 모델 자동 다운로드

## 보고서 결과

| 보고서 | 생성 파일 | 결과 |
| --- | --- | --- |
| 1장 옆으로 다리 들기 | `slide1/source_frame_0105.png`, `slide1/viser_frame_0105.png` | 105번 프레임(1.75초)의 영상과 보정 전 관절 33개 |
| 2장, 4장 옆으로 다리 들기 | `results/motion_traces.png`, `results/metrics.json` | 왼쪽 발목의 3D 좌우 이동 폭<br>지면 보정 3.57 cm / 이동평균 3.54 cm / 뒤꿈치 보정 0.51 cm |
| 4장 전방 런지 | `lunge-results/metrics.json` | 영상 속 왼쪽 발목의 좌우 이동 폭 208.5 px<br>뒤꿈치 보정 전후의 3D 좌우 이동 폭 91.91 → 6.85 cm |

- **효과** 옆으로 다리 들기에서 지지발의 좌우 흔들림 감소
- **한계** 전방 런지에서 실제로 내딛는 발의 이동까지 감소

<details>
<summary>3장 캐릭터 비교 그림과 영상 (Blender)</summary>

- **준비물** Blender 4.5, 수업 자료의 Ch03 캐릭터 파일과 텍스처
- **파일 위치** 캐릭터 파일과 텍스처는 `Assets` 폴더, 제출용 코드로 생성한 관절 좌표는 `results` 폴더

**105번 프레임 비교 그림** `labeled/frame_0105.png`에 저장

```powershell
$fbx = "Assets/Ch03_nonPBR@T-Pose.fbx"
$texture = "Assets/Ch03_1001_Diffuse.png"
blender -b -P tools/render_motion.py -- --fbx $fbx --texture $texture --raw results/raw.csv --basic results/baseline.csv --custom results/custom.csv --frames 105 --width 1500 --height 730 --out renders
& $python tools/label_motion.py renders labeled --fps 59.94005994 --ankle-csv results/raw.csv results/baseline.csv results/custom.csv
```

**54~438번 프레임 비교 영상** (같은 창에서 이어서 실행)

6프레임 간격으로 렌더링 후 `motion_comparison.mp4`로 저장

```powershell
$frames = 54..438 | Where-Object { ($_ - 54) % 6 -eq 0 }
blender -b -P tools/render_motion.py -- --fbx $fbx --texture $texture --raw results/raw.csv --basic results/baseline.csv --custom results/custom.csv --frames $frames --width 960 --height 470 --engine CYCLES_FAST --out movie_frames
& $python -m pip install av
& $python tools/label_motion.py movie_frames labeled --fps 59.94005994 --stride 6 --ankle-csv results/raw.csv results/baseline.csv results/custom.csv --movie motion_comparison.mp4
```

</details>
