"""AI-Physio v2: bilateral squat form analytics from webcam or video."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from analytics import SquatAnalyzer, compute_frame_metrics
from pose_module import PoseDetector

SKELETON = [(11, 12), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28)]


def env(name: str, default: str) -> str:
    return os.getenv(name, default)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Physio v2 squat analytics")
    parser.add_argument("--camera", type=int, default=int(env("AI_PHYSIO_CAMERA", "0")))
    parser.add_argument("--video", default=env("AI_PHYSIO_VIDEO", ""),
                        help="Video file path; overrides camera")
    parser.add_argument("--model", choices=["lite", "full", "heavy"],
                        default=env("AI_PHYSIO_MODEL", "full"))
    parser.add_argument("--model-path", default=env("AI_PHYSIO_MODEL_PATH", ""))
    parser.add_argument("--no-download", action="store_true",
                        help="Fail instead of downloading the official model")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--up-threshold", type=float, default=160.0)
    parser.add_argument("--down-threshold", type=float, default=105.0)
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--smoothing", type=float, default=0.35,
                        help="EMA alpha in (0,1]; lower is smoother")
    parser.add_argument("--output-dir", default=env("AI_PHYSIO_OUTPUT_DIR", "sessions"))
    parser.add_argument("--no-window", action="store_true",
                        help="Process video without displaying a window")
    return parser.parse_args()


def draw_overlay(frame, landmarks, metrics, analyzer: SquatAnalyzer) -> None:
    height, width = frame.shape[:2]
    if landmarks:
        for a, b in SKELETON:
            pa = (int(landmarks[a]["pixel_x"]), int(landmarks[a]["pixel_y"]))
            pb = (int(landmarks[b]["pixel_x"]), int(landmarks[b]["pixel_y"]))
            cv2.line(frame, pa, pb, (80, 220, 255), 3, cv2.LINE_AA)
        for index in (11, 12, 23, 24, 25, 26, 27, 28):
            point = (int(landmarks[index]["pixel_x"]), int(landmarks[index]["pixel_y"]))
            cv2.circle(frame, point, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 6, (30, 30, 30), 1, cv2.LINE_AA)

    panel_w = min(430, width - 30)
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (15 + panel_w, 245), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (15, 15), (15 + panel_w, 245), (80, 220, 255), 2)

    def text(value: str, y: int, scale: float = 0.72,
             color=(245, 245, 245), thickness: int = 2) -> None:
        cv2.putText(frame, value, (32, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    text("AI-PHYSIO v2", 48, 0.9, (80, 220, 255), 2)
    text(f"REPS  {analyzer.rep_count}    STATE  {analyzer.state}", 84, 0.85)
    if metrics.valid:
        text(f"L knee {metrics.left_knee_angle:5.1f}   R knee {metrics.right_knee_angle:5.1f}", 120)
        text(f"Asymmetry {metrics.knee_asymmetry_deg:4.1f} deg   Trunk {metrics.trunk_lean_deg:4.1f} deg", 152)
    else:
        text("Pose not reliable yet", 120, color=(120, 190, 255))
        text(f"Visibility {metrics.visibility:.2f}", 152)
    if analyzer.reps:
        last = analyzer.reps[-1]
        text(f"Last form {last.form_score:.0f}/100  depth {last.min_knee_angle:.0f} deg", 186,
             color=(140, 255, 170))
    else:
        text("Last form --/100", 186, color=(190, 190, 190))
    text(metrics.feedback[:48], 220, 0.68, (255, 225, 130))
    cv2.putText(frame, "q: finish + save", (max(15, width - 210), height - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    source: Any = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f"Cannot open source: {source}")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    csv_path = output_dir / f"session_{session_id}.csv"
    json_path = output_dir / f"session_{session_id}.json"
    analyzer = SquatAnalyzer(up_threshold=args.up_threshold,
                             down_threshold=args.down_threshold,
                             smoothing_alpha=args.smoothing)
    started = time.monotonic()
    frame_count = 0
    valid_frames = 0

    try:
        with PoseDetector(model_path=args.model_path or None, variant=args.model,
                          download_model=not args.no_download) as detector, \
                csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "timestamp_sec", "state", "valid", "visibility",
                "left_knee_angle", "right_knee_angle", "mean_knee_angle",
                "smoothed_knee_angle", "knee_asymmetry_deg", "trunk_lean_deg",
                "reps", "feedback"])
            writer.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                elapsed = time.monotonic() - started
                detector.detect(frame, int(elapsed * 1000))
                landmarks = detector.get_landmarks(frame)
                metrics = compute_frame_metrics(landmarks, args.min_visibility)
                completed = analyzer.update(metrics, elapsed)
                frame_count += 1
                valid_frames += int(metrics.valid)
                writer.writerow({
                    "timestamp_sec": round(elapsed, 3), "state": analyzer.state,
                    "valid": metrics.valid, "visibility": round(metrics.visibility, 3),
                    "left_knee_angle": _round(metrics.left_knee_angle),
                    "right_knee_angle": _round(metrics.right_knee_angle),
                    "mean_knee_angle": _round(metrics.mean_knee_angle),
                    "smoothed_knee_angle": _round(analyzer.smoothed_knee_angle),
                    "knee_asymmetry_deg": _round(metrics.knee_asymmetry_deg),
                    "trunk_lean_deg": _round(metrics.trunk_lean_deg),
                    "reps": analyzer.rep_count, "feedback": metrics.feedback,
                })
                if completed:
                    print(f"Rep {completed.rep}: form {completed.form_score:.1f}/100 "
                          f"({completed.feedback})")
                draw_overlay(frame, landmarks, metrics, analyzer)
                if not args.no_window:
                    cv2.imshow("AI-Physio v2 | Ahmed Zarai", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        print("Interrupted; saving session.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    duration = time.monotonic() - started
    summary: Dict[str, Any] = {
        "session_id": session_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "video" if args.video else f"camera:{args.camera}",
        "model_variant": args.model,
        "duration_sec": round(duration, 3),
        "frames": frame_count,
        "valid_pose_share": round(valid_frames / frame_count, 4) if frame_count else 0,
        **analyzer.summary(),
        "reps": [rep.to_dict() for rep in analyzer.reps],
        "telemetry_csv": csv_path.name,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {csv_path} and {json_path}")
    print(json.dumps({k: summary[k] for k in
                      ("total_reps", "mean_form_score", "valid_pose_share")}, indent=2))
    return 0


def _round(value: Optional[float]) -> Optional[float]:
    return round(value, 2) if value is not None else None


if __name__ == "__main__":
    raise SystemExit(main())
