"""Pure squat analytics: no OpenCV or MediaPipe imports.

Landmarks are mappings with normalized x/y and optional visibility.
The form score is a transparent movement-quality heuristic for feedback,
not a medical assessment or diagnosis.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

Point = Tuple[float, float]
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
REQUIRED = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
            LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def calculate_angle(a: Point, b: Point, c: Point) -> float:
    """Interior angle ABC in degrees."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        raise ValueError("angle points must not coincide")
    cosine = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _point(landmarks: Sequence[Mapping[str, float]], index: int) -> Point:
    lm = landmarks[index]
    return float(lm["x"]), float(lm["y"])


def _midpoint(a: Point, b: Point) -> Point:
    return (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0


@dataclass
class FrameMetrics:
    valid: bool
    visibility: float = 0.0
    left_knee_angle: Optional[float] = None
    right_knee_angle: Optional[float] = None
    mean_knee_angle: Optional[float] = None
    left_hip_angle: Optional[float] = None
    right_hip_angle: Optional[float] = None
    knee_asymmetry_deg: Optional[float] = None
    trunk_lean_deg: Optional[float] = None
    feedback: str = "Step into frame"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_frame_metrics(
    landmarks: Optional[Sequence[Mapping[str, float]]],
    min_visibility: float = 0.5,
) -> FrameMetrics:
    if not landmarks or len(landmarks) <= max(REQUIRED):
        return FrameMetrics(valid=False, feedback="Full body not visible")
    visibility = min(float(landmarks[i].get("visibility", 1.0)) for i in REQUIRED)
    if visibility < min_visibility:
        return FrameMetrics(valid=False, visibility=visibility,
                            feedback="Move so shoulders, hips, knees and ankles are visible")
    ls, rs = _point(landmarks, LEFT_SHOULDER), _point(landmarks, RIGHT_SHOULDER)
    lh, rh = _point(landmarks, LEFT_HIP), _point(landmarks, RIGHT_HIP)
    lk, rk = _point(landmarks, LEFT_KNEE), _point(landmarks, RIGHT_KNEE)
    la, ra = _point(landmarks, LEFT_ANKLE), _point(landmarks, RIGHT_ANKLE)
    left_knee = calculate_angle(lh, lk, la)
    right_knee = calculate_angle(rh, rk, ra)
    shoulder_mid, hip_mid = _midpoint(ls, rs), _midpoint(lh, rh)
    trunk_vector = (shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
    # Image y grows downward, so upright trunk points toward negative y.
    trunk_lean = math.degrees(math.atan2(abs(trunk_vector[0]), -trunk_vector[1])) \
        if trunk_vector[1] < 0 else 90.0
    mean_knee = (left_knee + right_knee) / 2.0
    asymmetry = abs(left_knee - right_knee)
    if asymmetry > 18:
        feedback = "Balance both legs"
    elif trunk_lean > 45:
        feedback = "Chest taller, hips back"
    elif mean_knee > 150:
        feedback = "Ready: sit down with control"
    elif mean_knee > 110:
        feedback = "Keep descending"
    else:
        feedback = "Depth reached: drive up evenly"
    return FrameMetrics(
        valid=True, visibility=visibility,
        left_knee_angle=left_knee, right_knee_angle=right_knee,
        mean_knee_angle=mean_knee,
        left_hip_angle=calculate_angle(ls, lh, lk),
        right_hip_angle=calculate_angle(rs, rh, rk),
        knee_asymmetry_deg=asymmetry, trunk_lean_deg=trunk_lean,
        feedback=feedback,
    )


class EMA:
    """Exponential moving average for noisy joint angles."""

    def __init__(self, alpha: float = 0.35):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: Optional[float] = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else \
            self.alpha * value + (1 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


@dataclass
class RepRecord:
    rep: int
    start_sec: float
    bottom_sec: float
    end_sec: float
    duration_sec: float
    eccentric_sec: float
    concentric_sec: float
    min_knee_angle: float
    max_knee_asymmetry_deg: float
    max_trunk_lean_deg: float
    depth_score: float
    symmetry_score: float
    trunk_score: float
    tempo_score: float
    form_score: float
    feedback: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def score_rep(min_angle: float, max_asymmetry: float,
              max_trunk_lean: float, duration: float) -> Dict[str, float]:
    depth = clamp((140.0 - min_angle) / 50.0 * 100.0)
    symmetry = clamp(100.0 - max_asymmetry * 4.0)
    trunk = clamp((60.0 - max_trunk_lean) / 40.0 * 100.0)
    if 2.0 <= duration <= 4.0:
        tempo = 100.0
    elif duration < 2.0:
        tempo = clamp(duration / 2.0 * 100.0)
    else:
        tempo = clamp(100.0 - (duration - 4.0) * 20.0)
    form = 0.35 * depth + 0.25 * symmetry + 0.20 * trunk + 0.20 * tempo
    return {"depth_score": depth, "symmetry_score": symmetry,
            "trunk_score": trunk, "tempo_score": tempo, "form_score": form}


@dataclass
class SquatAnalyzer:
    up_threshold: float = 160.0
    descent_threshold: float = 150.0
    down_threshold: float = 105.0
    ascent_threshold: float = 115.0
    min_rep_duration: float = 0.8
    smoothing_alpha: float = 0.35
    state: str = "UP"
    reps: List[RepRecord] = field(default_factory=list)
    _ema: EMA = field(init=False)
    _start: Optional[float] = None
    _bottom_time: Optional[float] = None
    _min_angle: float = 180.0
    _max_asymmetry: float = 0.0
    _max_trunk: float = 0.0
    last_metrics: Optional[FrameMetrics] = None
    smoothed_knee_angle: Optional[float] = None

    def __post_init__(self) -> None:
        self._ema = EMA(self.smoothing_alpha)

    @property
    def rep_count(self) -> int:
        return len(self.reps)

    def update(self, metrics: FrameMetrics, timestamp_sec: float) -> Optional[RepRecord]:
        self.last_metrics = metrics
        if not metrics.valid or metrics.mean_knee_angle is None:
            return None
        angle = self._ema.update(metrics.mean_knee_angle)
        self.smoothed_knee_angle = angle
        asymmetry = metrics.knee_asymmetry_deg or 0.0
        trunk = metrics.trunk_lean_deg or 0.0

        if self.state == "UP" and angle < self.descent_threshold:
            self.state = "DESCENDING"
            self._start = timestamp_sec
            self._bottom_time = None
            self._min_angle = angle
            self._max_asymmetry = asymmetry
            self._max_trunk = trunk
            return None

        if self.state in {"DESCENDING", "DOWN", "ASCENDING"}:
            if angle < self._min_angle:
                self._min_angle = angle
                self._bottom_time = timestamp_sec
            self._max_asymmetry = max(self._max_asymmetry, asymmetry)
            self._max_trunk = max(self._max_trunk, trunk)

        if self.state == "DESCENDING" and angle <= self.down_threshold:
            self.state = "DOWN"
            if self._bottom_time is None:
                self._bottom_time = timestamp_sec
        elif self.state == "DOWN" and angle > self.ascent_threshold:
            self.state = "ASCENDING"
        elif self.state == "ASCENDING" and angle <= self.down_threshold:
            self.state = "DOWN"
        elif self.state == "ASCENDING" and angle >= self.up_threshold:
            return self._complete(timestamp_sec)
        elif self.state == "DESCENDING" and angle >= self.up_threshold:
            self.state = "UP"  # shallow attempt, not counted
            self._start = None
        return None

    def _complete(self, end: float) -> Optional[RepRecord]:
        start = self._start if self._start is not None else end
        bottom = self._bottom_time if self._bottom_time is not None else start
        duration = end - start
        self.state = "UP"
        self._start = None
        if duration < self.min_rep_duration:
            return None
        scores = score_rep(self._min_angle, self._max_asymmetry,
                           self._max_trunk, duration)
        weakest = min(
            (("depth", scores["depth_score"], "Go a little deeper"),
             ("symmetry", scores["symmetry_score"], "Balance both legs"),
             ("trunk", scores["trunk_score"], "Keep chest taller"),
             ("tempo", scores["tempo_score"], "Slow the tempo")),
            key=lambda item: item[1],
        )
        record = RepRecord(
            rep=len(self.reps) + 1, start_sec=round(start, 3),
            bottom_sec=round(bottom, 3), end_sec=round(end, 3),
            duration_sec=round(duration, 3),
            eccentric_sec=round(bottom - start, 3),
            concentric_sec=round(end - bottom, 3),
            min_knee_angle=round(self._min_angle, 2),
            max_knee_asymmetry_deg=round(self._max_asymmetry, 2),
            max_trunk_lean_deg=round(self._max_trunk, 2),
            depth_score=round(scores["depth_score"], 2),
            symmetry_score=round(scores["symmetry_score"], 2),
            trunk_score=round(scores["trunk_score"], 2),
            tempo_score=round(scores["tempo_score"], 2),
            form_score=round(scores["form_score"], 2),
            feedback="Clean rep" if weakest[1] >= 80 else weakest[2],
        )
        self.reps.append(record)
        return record

    def summary(self) -> Dict[str, object]:
        if not self.reps:
            return {"total_reps": 0, "mean_form_score": None,
                    "best_form_score": None, "mean_min_knee_angle": None,
                    "mean_duration_sec": None}
        return {
            "total_reps": len(self.reps),
            "mean_form_score": round(sum(r.form_score for r in self.reps) / len(self.reps), 2),
            "best_form_score": max(r.form_score for r in self.reps),
            "mean_min_knee_angle": round(sum(r.min_knee_angle for r in self.reps) / len(self.reps), 2),
            "mean_duration_sec": round(sum(r.duration_sec for r in self.reps) / len(self.reps), 2),
        }
