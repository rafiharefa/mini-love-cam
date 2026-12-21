from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

Point3D = Sequence[float]
TriggerState = Literal["idle", "holding", "playing", "cooldown"]

_EPSILON = 1e-6
_CURLED_FINGER_PAIRS = ((10, 12), (14, 16), (18, 20))
_ALL_FINGER_PAIRS = ((6, 8), (10, 12), (14, 16), (18, 20))


@dataclass(frozen=True)
class TriggerSnapshot:
    state: TriggerState
    confidence: float
    hold_progress: float
    triggered: bool
    cooldown_remaining: float
    active_slot_id: str | None = None


def _to_array(points: Sequence[Point3D]) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) landmarks, got {arr.shape}")
    return arr


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def normalize_landmarks(points: Sequence[Point3D]) -> np.ndarray:
    """Center on palm centroid, scale by palm length, and return a unit 63-dim vector."""
    arr = _to_array(points)
    palm_len = float(np.linalg.norm(arr[9] - arr[0]))
    palm_center = arr[[0, 5, 9, 13, 17]].mean(axis=0)
    centered = arr - palm_center
    if palm_len > _EPSILON:
        centered = centered / palm_len
    flat = centered.reshape(-1)
    vec_norm = float(np.linalg.norm(flat))
    if vec_norm > _EPSILON:
        flat = flat / vec_norm
    return flat


def _curl_score(arr: np.ndarray, pairs: Sequence[tuple[int, int]]) -> float:
    wrist = arr[0]
    scores: list[float] = []
    for pip_idx, tip_idx in pairs:
        pip_dist = max(float(np.linalg.norm(arr[pip_idx] - wrist)), _EPSILON)
        tip_dist = float(np.linalg.norm(arr[tip_idx] - wrist))
        scores.append(_clip01((1.22 - (tip_dist / pip_dist)) / 0.30))
    return 0.5 * (sum(scores) / len(scores)) + 0.5 * min(scores)


def _score_heuristic(arr: np.ndarray) -> float:
    wrist = arr[0]
    palm_len = float(np.linalg.norm(arr[9] - wrist))
    if palm_len <= _EPSILON:
        return 0.0

    pinch_ratio = float(np.linalg.norm(arr[4] - arr[8])) / palm_len
    pinch_score = _clip01((0.50 - pinch_ratio) / 0.30)

    thumb_elev = _clip01((float(np.linalg.norm(arr[4] - wrist)) / palm_len - 0.75) / 0.40)
    index_elev = _clip01((float(np.linalg.norm(arr[8] - wrist)) / palm_len - 0.90) / 0.45)
    elevation_score = min(thumb_elev, index_elev)

    curl_score = _curl_score(arr, _CURLED_FINGER_PAIRS)
    return float((pinch_score ** 0.4) * (elevation_score ** 0.3) * (curl_score ** 0.3))


def score_calibrated_pose(
    points: Sequence[Point3D],
    calibrated_vector: Sequence[float] | None,
) -> float:
    """Return [0.0, 1.0] cosine similarity score against a recorded 63-dim hand vector."""
    if calibrated_vector is None or len(calibrated_vector) != 63:
        return 0.0

    cal = np.asarray(calibrated_vector, dtype=np.float64)
    cal_norm = float(np.linalg.norm(cal))
    if cal_norm <= _EPSILON:
        return 0.0
    cal = cal / cal_norm

    arr = _to_array(points)
    raw_vec = normalize_landmarks(arr)
    mirrored = arr.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    mirrored_vec = normalize_landmarks(mirrored)

    sim = max(float(np.dot(raw_vec, cal)), float(np.dot(mirrored_vec, cal)))
    return _clip01((sim - 0.85) / 0.13)


def score_korean_finger_heart(
    points: Sequence[Point3D],
    calibrated_vector: Sequence[float] | None = None,
) -> float:
    """Return [0.0, 1.0] confidence for a Korean finger heart pose."""
    arr = _to_array(points)
    heuristic_score = _score_heuristic(arr)
    if calibrated_vector is None:
        return heuristic_score
    return max(heuristic_score, score_calibrated_pose(arr, calibrated_vector))


def score_peace_sign(points: Sequence[Point3D]) -> float:
    """Return [0.0, 1.0] confidence for a V-spread peace sign."""
    arr = _to_array(points)
    wrist = arr[0]
    palm_len = float(np.linalg.norm(arr[9] - wrist))
    if palm_len <= _EPSILON:
        return 0.0

    index_ratio = float(np.linalg.norm(arr[8] - wrist)) / max(float(np.linalg.norm(arr[6] - wrist)), _EPSILON)
    middle_ratio = float(np.linalg.norm(arr[12] - wrist)) / max(float(np.linalg.norm(arr[10] - wrist)), _EPSILON)
    index_ext = _clip01((index_ratio - 1.12) / 0.25)
    middle_ext = _clip01((middle_ratio - 1.12) / 0.25)
    ext_score = min(index_ext, middle_ext)

    spread_ratio = float(np.linalg.norm(arr[8] - arr[12])) / palm_len
    spread_score = _clip01((spread_ratio - 0.16) / 0.20)

    ring_middle_curl = _curl_score(arr, ((14, 16), (18, 20)))
    return float((ext_score ** 0.4) * (spread_score ** 0.25) * (ring_middle_curl ** 0.35))


def score_thumbs_up(points: Sequence[Point3D]) -> float:
    """Return [0.0, 1.0] confidence for an upright thumbs-up pose."""
    arr = _to_array(points)
    wrist = arr[0]
    palm_len = float(np.linalg.norm(arr[9] - wrist))
    if palm_len <= _EPSILON:
        return 0.0

    upward = _clip01(((float(arr[2][1]) - float(arr[4][1])) / palm_len - 0.18) / 0.32)
    thumb_ext = _clip01((float(np.linalg.norm(arr[4] - wrist)) / palm_len - 0.95) / 0.30)
    thumb_clear = _clip01((float(np.linalg.norm(arr[4] - arr[8])) / palm_len - 0.30) / 0.30)
    fingers_curled = _curl_score(arr, _ALL_FINGER_PAIRS)
    return float(((upward * thumb_ext * thumb_clear) ** 0.5) * (fingers_curled ** 0.5))


def score_slot_pose(
    points: Sequence[Point3D],
    gesture: str,
    calibrated_vector: Sequence[float] | None = None,
) -> float:
    """Dispatch pose scoring for a slot preset and optional personal calibration."""
    if gesture == "custom":
        return score_calibrated_pose(points, calibrated_vector)

    if gesture == "korean_finger_heart":
        heuristic_score = _score_heuristic(_to_array(points))
    elif gesture == "peace_sign":
        heuristic_score = score_peace_sign(points)
    elif gesture == "thumbs_up":
        heuristic_score = score_thumbs_up(points)
    else:
        heuristic_score = 0.0

    return max(heuristic_score, score_calibrated_pose(points, calibrated_vector))


class TriggerStateMachine:
    """Debounced hold-and-cooldown state machine for gesture activation."""

    def __init__(
        self,
        hold_seconds: float = 0.8,
        playback_seconds: float = 5.0,
        cooldown_seconds: float = 3.0,
        grace_seconds: float = 0.15,
    ) -> None:
        self.hold_seconds = hold_seconds
        self.playback_seconds = playback_seconds
        self.cooldown_seconds = cooldown_seconds
        self.grace_seconds = grace_seconds
        self._state: TriggerState = "idle"
        self._hold_started_at: float | None = None
        self._last_above_at: float | None = None
        self._holding_slot_id: str | None = None
        self._active_slot_id: str | None = None
        self._state_until: float = 0.0

    @staticmethod
    def threshold_for_sensitivity(sensitivity: float) -> float:
        return max(0.35, min(0.92, 1.0 - sensitivity * 0.55))

    def update(
        self,
        confidence: float,
        now: float,
        sensitivity: float,
        slot_id: str | None = None,
    ) -> TriggerSnapshot:
        if self._state == "playing" and now >= self._state_until:
            if self.cooldown_seconds > 0:
                self._state = "cooldown"
                self._state_until = self._state_until + self.cooldown_seconds
                if now >= self._state_until:
                    self._state = "idle"
                    self._active_slot_id = None
            else:
                self._state = "idle"
                self._active_slot_id = None

        if self._state == "cooldown" and now >= self._state_until:
            self._state = "idle"
            self._hold_started_at = None
            self._last_above_at = None
            self._holding_slot_id = None
            self._active_slot_id = None

        if self._state in ("playing", "cooldown"):
            remaining = max(0.0, self._state_until - now)
            if self._state == "playing":
                remaining += self.cooldown_seconds
            return TriggerSnapshot(
                state=self._state,
                confidence=confidence,
                hold_progress=1.0 if self._state == "playing" else 0.0,
                triggered=False,
                cooldown_remaining=remaining,
                active_slot_id=self._active_slot_id,
            )

        threshold = self.threshold_for_sensitivity(sensitivity)
        if confidence >= threshold:
            if self._state == "idle" or slot_id != self._holding_slot_id:
                self._state = "holding"
                self._hold_started_at = now
                self._holding_slot_id = slot_id
            self._last_above_at = now
            started = self._hold_started_at if self._hold_started_at is not None else now
            elapsed = max(0.0, now - started)
            progress = min(1.0, elapsed / self.hold_seconds) if self.hold_seconds > 0 else 1.0
            if elapsed >= self.hold_seconds:
                self._state = "playing"
                self._state_until = now + self.playback_seconds
                self._active_slot_id = self._holding_slot_id
                self._hold_started_at = None
                self._last_above_at = None
                self._holding_slot_id = None
                return TriggerSnapshot(
                    state="playing",
                    confidence=confidence,
                    hold_progress=1.0,
                    triggered=True,
                    cooldown_remaining=self.playback_seconds + self.cooldown_seconds,
                    active_slot_id=self._active_slot_id,
                )
            return TriggerSnapshot(
                state="holding",
                confidence=confidence,
                hold_progress=progress,
                triggered=False,
                cooldown_remaining=0.0,
                active_slot_id=self._holding_slot_id,
            )

        # Preserve hold progress across brief landmark dropouts within the grace window.
        if (
            self._state == "holding"
            and self._last_above_at is not None
            and (now - self._last_above_at) <= self.grace_seconds
        ):
            started = self._hold_started_at if self._hold_started_at is not None else now
            progress = min(1.0, max(0.0, now - started) / self.hold_seconds)
            return TriggerSnapshot(
                state="holding",
                confidence=confidence,
                hold_progress=progress,
                triggered=False,
                cooldown_remaining=0.0,
                active_slot_id=self._holding_slot_id,
            )

        self._state = "idle"
        self._hold_started_at = None
        self._last_above_at = None
        self._holding_slot_id = None
        self._active_slot_id = None
        return TriggerSnapshot(
            state="idle",
            confidence=confidence,
            hold_progress=0.0,
            triggered=False,
            cooldown_remaining=0.0,
            active_slot_id=None,
        )
