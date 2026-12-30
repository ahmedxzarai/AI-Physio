import math

import pytest

from analytics import EMA, FrameMetrics, SquatAnalyzer, calculate_angle, compute_frame_metrics, score_rep


def landmarks(visibility=0.95):
    points = [{"x": 0.5, "y": 0.5, "visibility": visibility} for _ in range(33)]
    coords = {
        11: (0.42, 0.20), 12: (0.58, 0.20),
        23: (0.44, 0.48), 24: (0.56, 0.48),
        25: (0.43, 0.72), 26: (0.57, 0.72),
        27: (0.43, 0.95), 28: (0.57, 0.95),
    }
    for index, (x, y) in coords.items():
        points[index] = {"x": x, "y": y, "visibility": visibility}
    return points


def metric(angle, asymmetry=2.0, trunk=18.0):
    return FrameMetrics(
        valid=True, visibility=0.95,
        left_knee_angle=angle - asymmetry / 2,
        right_knee_angle=angle + asymmetry / 2,
        mean_knee_angle=angle, knee_asymmetry_deg=asymmetry,
        trunk_lean_deg=trunk, feedback="test")


def run_rep(analyzer, start=0.0, bottom=88.0, duration=3.0, asymmetry=2.0, trunk=18.0):
    # Cosine path: standing -> bottom -> standing.
    steps = 90
    completed = None
    for i in range(steps + 1):
        phase = i / steps
        angle = bottom + (172 - bottom) * (0.5 + 0.5 * math.cos(2 * math.pi * phase))
        result = analyzer.update(metric(angle, asymmetry, trunk), start + duration * phase)
        completed = result or completed
    return completed


def test_right_angle():
    assert calculate_angle((0, 1), (0, 0), (1, 0)) == pytest.approx(90)


def test_straight_leg_angle():
    assert calculate_angle((0, 2), (0, 1), (0, 0)) == pytest.approx(180)


def test_bilateral_metrics_and_trunk():
    result = compute_frame_metrics(landmarks())
    assert result.valid
    assert result.left_knee_angle > 170
    assert result.right_knee_angle > 170
    assert result.knee_asymmetry_deg < 2
    assert result.trunk_lean_deg < 5


def test_visibility_gating():
    result = compute_frame_metrics(landmarks(visibility=0.2), min_visibility=0.5)
    assert not result.valid


def test_missing_landmarks_invalid():
    assert not compute_frame_metrics([]).valid


def test_ema_smooths_spike():
    ema = EMA(alpha=0.25)
    assert ema.update(170) == 170
    assert ema.update(90) == pytest.approx(150)


def test_fsm_counts_full_rep():
    analyzer = SquatAnalyzer(smoothing_alpha=1.0)
    record = run_rep(analyzer)
    assert record is not None
    assert analyzer.rep_count == 1
    assert record.min_knee_angle < 95
    assert record.form_score > 90


def test_fsm_rejects_shallow_attempt():
    analyzer = SquatAnalyzer(smoothing_alpha=1.0)
    assert run_rep(analyzer, bottom=125) is None
    assert analyzer.rep_count == 0
    assert analyzer.state == "UP"


def test_fsm_rejects_too_fast_rep():
    analyzer = SquatAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.8)
    assert run_rep(analyzer, duration=0.5) is None
    assert analyzer.rep_count == 0


def test_invalid_frames_do_not_move_fsm():
    analyzer = SquatAnalyzer(smoothing_alpha=1.0)
    analyzer.update(FrameMetrics(valid=False), 0)
    assert analyzer.state == "UP"


@pytest.mark.parametrize("kwargs", [
    {"min_angle": 88, "max_asymmetry": 2, "max_trunk_lean": 18, "duration": 3},
    {"min_angle": 125, "max_asymmetry": 20, "max_trunk_lean": 55, "duration": 1},
])
def test_score_components_bounded(kwargs):
    scores = score_rep(**kwargs)
    assert set(scores) == {"depth_score", "symmetry_score", "trunk_score",
                           "tempo_score", "form_score"}
    assert all(0 <= value <= 100 for value in scores.values())


def test_clean_rep_scores_above_asymmetric_fast_rep():
    clean = score_rep(88, 2, 18, 3)["form_score"]
    messy = score_rep(112, 22, 52, 1.1)["form_score"]
    assert clean > messy + 35
