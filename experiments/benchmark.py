"""Deterministic synthetic benchmark through the production SquatAnalyzer."""
from __future__ import annotations

import csv
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import FrameMetrics, SquatAnalyzer  # noqa: E402

SCENARIOS = {
    "clean_deep": dict(bottom=88, asymmetry=2, trunk=18, duration=3.0, noise=0.5),
    "shallow": dict(bottom=102, asymmetry=4, trunk=24, duration=2.6, noise=0.5),
    "asymmetric": dict(bottom=92, asymmetry=22, trunk=28, duration=3.0, noise=0.8),
    "fast_trunk_lean": dict(bottom=94, asymmetry=6, trunk=52, duration=1.2, noise=0.8),
    "noisy_clean": dict(bottom=90, asymmetry=5, trunk=22, duration=3.2, noise=5.0),
}


def run_scenario(name, cfg, reps=5):
    rng = random.Random(42)
    analyzer = SquatAnalyzer(smoothing_alpha=0.35)
    time_sec = 0.0
    for _ in range(reps):
        steps = 90
        for i in range(steps + 1):
            phase = i / steps
            angle = cfg["bottom"] + (172 - cfg["bottom"]) * (
                0.5 + 0.5 * math.cos(2 * math.pi * phase))
            angle += rng.gauss(0, cfg["noise"])
            asymmetry = max(0.0, cfg["asymmetry"] + rng.gauss(0, 0.5))
            trunk = max(0.0, cfg["trunk"] + rng.gauss(0, 1.0))
            analyzer.update(FrameMetrics(
                valid=True, visibility=0.95,
                left_knee_angle=angle - asymmetry / 2,
                right_knee_angle=angle + asymmetry / 2,
                mean_knee_angle=angle, knee_asymmetry_deg=asymmetry,
                trunk_lean_deg=trunk, feedback="benchmark"),
                time_sec + cfg["duration"] * phase)
        time_sec += cfg["duration"] + 0.5
        # Standing pause lets EMA settle before the next rep.
        for j in range(10):
            analyzer.update(FrameMetrics(
                valid=True, visibility=0.95, left_knee_angle=172,
                right_knee_angle=172, mean_knee_angle=172,
                knee_asymmetry_deg=0, trunk_lean_deg=8, feedback="rest"),
                time_sec + j * 0.05)
        time_sec += 0.5
    records = analyzer.reps
    return {
        "scenario": name,
        "attempted_reps": reps,
        "counted_reps": len(records),
        "mean_form_score": round(statistics.mean(r.form_score for r in records), 2) if records else 0,
        "mean_min_knee_angle": round(statistics.mean(r.min_knee_angle for r in records), 2) if records else "",
        "mean_asymmetry_deg": round(statistics.mean(r.max_knee_asymmetry_deg for r in records), 2) if records else "",
        "mean_trunk_lean_deg": round(statistics.mean(r.max_trunk_lean_deg for r in records), 2) if records else "",
    }


def main():
    rows = [run_scenario(name, cfg) for name, cfg in SCENARIOS.items()]
    output = Path(__file__).resolve().parents[1] / "results" / "benchmark.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
