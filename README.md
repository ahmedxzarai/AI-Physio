<div align="center">

# 🧬 AI-Physio v2

### Bilateral Squat Intelligence • MediaPipe Pose • Transparent Form Analytics

<img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11 or 3.12"/>
<img src="https://img.shields.io/badge/MediaPipe-Pose%20Landmarker-0081FB?style=flat-square&logo=google&logoColor=white" alt="MediaPipe Pose Landmarker"/>
<img src="https://img.shields.io/badge/OpenCV-Live%20Overlay-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV live overlay"/>
<img src="https://img.shields.io/badge/Tests-13%20passing-2EA44F?style=flat-square" alt="13 tests passing"/>
<img src="https://img.shields.io/badge/Project%20Code-MIT-FDD700?style=flat-square" alt="MIT project code"/>

**Both legs. Every rep. One explainable form score.**

</div>

---

## 🧠 Executive Overview

**AI-Physio v2** turns a webcam or video into a live squat-analysis instrument. MediaPipe tracks 33 body landmarks; the analytics layer measures **left and right knee angles, hip angles, knee symmetry, trunk lean, depth, tempo, and visibility**, then counts only complete reps through a hysteresis state machine.

A rep counter asks *how many*. AI-Physio also asks *how well*.

| Capability | Implementation |
|---|---|
| 🦴 Pose tracking | MediaPipe Pose Landmarker, lite / full / heavy |
| 🦵 Bilateral kinematics | Left + right knee and hip angles every frame |
| ⚖️ Symmetry | Absolute left-right knee-angle difference |
| 🧍 Trunk control | Shoulder-midpoint to hip-midpoint lean from vertical |
| 🎯 Form score | Depth, symmetry, trunk, and tempo components |
| 🔁 Rep logic | UP → DESCENDING → DOWN → ASCENDING with hysteresis |
| 🧹 Signal quality | Visibility gating + exponential smoothing |
| 💾 Telemetry | Streaming CSV time series + JSON session summary |
| 🔐 Model integrity | Official model download verified by SHA-256 |

---

## 📐 The Form Score

Each completed rep receives four visible components, so the final number can always be explained:

$$
F = 0.35\,D + 0.25\,S + 0.20\,T + 0.20\,R
$$

- $D$ — **depth**, from the lowest mean knee angle
- $S$ — **symmetry**, from the largest left-right knee difference
- $T$ — **trunk**, from the largest trunk-lean angle
- $R$ — **tempo**, rewarding a controlled 2–4 second rep

The knee angle itself is the interior joint angle:

$$
\theta = \arccos\left(\frac{\vec{a}\cdot\vec{b}}{\lVert\vec{a}\rVert\,\lVert\vec{b}\rVert}\right)
$$

| State | Mean knee angle | Meaning |
|---|---:|---|
| 🟢 UP | $\geq 160^\circ$ | Standing / rep complete |
| 🟡 DESCENDING | $< 150^\circ$ | Rep started |
| 🔴 DOWN | $\leq 105^\circ$ | Depth gate reached |
| 🟠 ASCENDING | $> 115^\circ$ | Driving back up |

Shallow attempts that never reach the depth gate are not counted. Very fast cycles under the minimum rep duration are rejected as noise.

---

## 🏗 Architecture

```mermaid
flowchart TD
    A["Webcam or video file"] --> B["OpenCV BGR frame"]
    B --> C["Convert BGR to RGB"]
    C --> D["MediaPipe Pose Landmarker"]
    D --> E["33 landmarks with visibility"]
    E --> F["Bilateral angles, symmetry, trunk lean"]
    F --> G["Visibility gate and EMA smoothing"]
    G --> H["Squat state machine"]
    H --> I["Per-rep form components"]
    I --> J["Live dashboard and feedback"]
    J --> K["CSV telemetry and JSON summary"]
```

The analytics core is deliberately separate from camera and model code: `analytics.py` imports neither OpenCV nor MediaPipe, so the biomechanics logic is unit-testable anywhere.

---

## 📊 Synthetic Benchmark

`experiments/benchmark.py` sends five deterministic reps per scenario through the exact production analyzer (`results/benchmark.csv`):

| Scenario | Counted | Mean form | Min knee | Asymmetry | Trunk lean |
|---|---:|---:|---:|---:|---:|
| 🟢 Clean deep | 5/5 | **96.61** | 88.3° | 3.3° | 20.1° |
| 🟡 Shallow | 5/5 | 80.73 | 102.2° | 5.3° | 26.1° |
| 🟠 Asymmetric | 5/5 | 70.22 | 92.0° | 23.3° | 30.1° |
| 🔴 Fast + trunk lean | 5/5 | 61.20 | 94.0° | 7.3° | 54.1° |
| 🔵 Noisy clean | 5/5 | **91.59** | 86.6° | 6.3° | 24.1° |

Clean movement scores highest, noise is smoothed, and each form fault pulls the score down for a named reason. That separation is the behaviour the metric was designed for.

---

## ✨ Feature Matrix

| Feature | v2 behaviour |
|---|---|
| 🎥 Input | Webcam index or video file |
| 🤖 Models | Lite for speed, full by default, heavy for accuracy |
| 🪟 Dashboard | Skeleton, both knees, asymmetry, trunk, state, last form score |
| 🗣 Feedback | Live cue plus weakest-component rep feedback |
| ⏱ Tempo | Eccentric, concentric, and total rep duration |
| 📁 Sessions | Timestamped files under `sessions/` |
| ⚙️ Configuration | CLI flags and `AI_PHYSIO_*` environment variables |
| 🧪 Verification | 13 tests + reproducible synthetic benchmark |

---

## 🚀 Run It

### 1️⃣ Install

```bash
git clone https://github.com/ahmedxzarai/AI-Physio.git
cd AI-Physio
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2️⃣ Webcam

```bash
python main.py
```

On first run, the official MediaPipe **full** pose model downloads into `models/` and is verified against its pinned SHA-256 before use. Press `q` to finish and save the session.

### 3️⃣ Video file

```bash
python main.py --video squat.mp4
python main.py --video squat.mp4 --no-window
```

### 4️⃣ Model and threshold options

```bash
python main.py --model lite
python main.py --model heavy --down-threshold 100 --min-visibility 0.6
python main.py --camera 1 --output-dir sessions
```

| Option | Default | Meaning |
|---|---|---|
| `--model` | `full` | `lite`, `full`, or `heavy` Pose Landmarker |
| `--video` | — | Analyse a file instead of the webcam |
| `--camera` | `0` | Webcam index |
| `--up-threshold` | `160` | Standing / completion angle |
| `--down-threshold` | `105` | Depth gate angle |
| `--min-visibility` | `0.5` | Minimum required landmark visibility |
| `--smoothing` | `0.35` | EMA alpha; lower is smoother |
| `--output-dir` | `sessions` | CSV/JSON destination |
| `--no-download` | off | Require an existing verified model file |

For a clear side or three-quarter view, keep shoulders, hips, knees, and ankles inside the frame.

---

## 💾 Session Output

Every session writes two files:

```text
sessions/session_2026-12-30_01-50-00.csv
sessions/session_2026-12-30_01-50-00.json
```

The CSV streams one row per frame: timestamp, state, visibility, both knee angles, smoothed angle, asymmetry, trunk lean, reps, and feedback. The JSON contains the session summary and one record per rep:

```json
{
  "total_reps": 5,
  "mean_form_score": 91.4,
  "best_form_score": 96.2,
  "mean_min_knee_angle": 89.7,
  "valid_pose_share": 0.98
}
```

---

## 🧪 Tests and Benchmark

```bash
pip install -r requirements-dev.txt
pytest -q
python experiments/benchmark.py
```

13 tests cover joint geometry, bilateral metrics, trunk lean, visibility gating, EMA smoothing, full/shallow/too-fast rep decisions, invalid frames, and bounded score components.

---

## 📁 Project Structure

```text
AI-Physio/
├── main.py                  # CLI, camera/video loop, dashboard, sessions
├── pose_module.py           # MediaPipe wrapper + verified model download
├── analytics.py             # Pure bilateral biomechanics + form scoring
├── experiments/benchmark.py # Deterministic synthetic scenarios
├── results/benchmark.csv    # Benchmark output
├── tests/test_analytics.py  # Unit tests
├── requirements.txt         # Pinned runtime dependencies
├── requirements-dev.txt     # Test dependencies
└── LICENSE.txt              # MIT project licence
```

Downloaded `.task` models and recorded sessions stay local: both are ignored by Git.

---

## 🎯 Scope

AI-Physio is a focused real-time squat-form analytics system: bilateral pose kinematics, transparent rep scoring, live visual feedback, and session telemetry, running locally with no paid services. The form score is an interpretable movement-quality heuristic for training feedback, presented with its components rather than as a black box.

---

## ⚖️ Licensing

Ahmed Zarai's project code in this repository is released under the **MIT License** (`LICENSE.txt`).

MediaPipe and its Pose Landmarker models are separate works by Google, offered under the **Apache License 2.0**. Model files are downloaded from Google's official MediaPipe model storage on first run and verified by SHA-256; they are not redistributed in this repository.

---

### 👤 Author

**Ahmed Zarai** — AI Systems & Computer Vision Engineer

*Count the rep. Then read the rep.*
