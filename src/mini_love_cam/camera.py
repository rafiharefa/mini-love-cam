from __future__ import annotations

import asyncio
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np

from mini_love_cam.config import AppSettings, DEFAULT_MODEL_PATH
from mini_love_cam.gesture import (
    TriggerSnapshot,
    TriggerStateMachine,
    normalize_landmarks,
    score_slot_pose,
)

LOGGER = logging.getLogger(__name__)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
CALIBRATION_FRAMES_TARGET = 15
FRAME_INTERVAL_SECONDS = 1.0 / 15.0
CAMERA_RETRY_SECONDS = 3.0


@dataclass(frozen=True)
class TelemetryState:
    camera_status: str = "starting"
    state: str = "idle"
    confidence: float = 0.0
    hold_progress: float = 0.0
    cooldown_remaining: float = 0.0
    calibrating: bool = False
    calibration_progress: float = 0.0
    active_slot_id: str | None = None
    calibrating_slot_id: str | None = None


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    tmp_path.replace(model_path)
    return model_path


class CameraGestureWorker:
    """Background camera capture and multi-slot MediaPipe hand-gesture worker."""

    def __init__(
        self,
        settings: AppSettings,
        loop: asyncio.AbstractEventLoop,
        on_trigger: Callable[[str | None], None],
        on_telemetry: Callable[[TelemetryState], None],
        on_calibrated: Callable[[str, list[float]], None],
        model_path: Path = DEFAULT_MODEL_PATH,
        camera_index: int = 0,
    ) -> None:
        self._settings = settings
        self._loop = loop
        self._on_trigger = on_trigger
        self._on_telemetry = on_telemetry
        self._on_calibrated = on_calibrated
        self._model_path = model_path
        self._camera_index = camera_index

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._calibrating = False
        self._calibrating_slot_id: str | None = None
        self._calibration_samples: list[np.ndarray] = []
        self._telemetry = TelemetryState()
        self._state_machine = TriggerStateMachine(
            hold_seconds=settings.hold_seconds,
            playback_seconds=settings.playback_seconds,
            cooldown_seconds=settings.cooldown_seconds,
        )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="mini-love-cam-detector",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None

    def update_settings(self, settings: AppSettings) -> None:
        with self._lock:
            self._settings = settings

    def get_telemetry(self) -> TelemetryState:
        with self._lock:
            return self._telemetry

    def start_calibration(self, slot_id: str | None = None) -> bool:
        with self._lock:
            if self._telemetry.camera_status != "active":
                return False
            target_id = slot_id
            if target_id is None:
                enabled = [s for s in self._settings.slots if s.enabled]
                fallback = enabled[0] if enabled else (self._settings.slots[0] if self._settings.slots else None)
                target_id = fallback.id if fallback is not None else "mini-love"
            self._calibrating = True
            self._calibrating_slot_id = target_id
            self._calibration_samples = []
            self._telemetry = TelemetryState(
                camera_status=self._telemetry.camera_status,
                state=self._telemetry.state,
                confidence=self._telemetry.confidence,
                hold_progress=self._telemetry.hold_progress,
                cooldown_remaining=self._telemetry.cooldown_remaining,
                calibrating=True,
                calibration_progress=0.0,
                active_slot_id=self._telemetry.active_slot_id,
                calibrating_slot_id=target_id,
            )
            snapshot = self._telemetry
        self._emit_telemetry(snapshot)
        return True

    def _emit_telemetry(self, snapshot: TelemetryState) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._on_telemetry, snapshot)

    def _set_camera_status(self, status: str) -> None:
        with self._lock:
            self._telemetry = TelemetryState(
                camera_status=status,
                state="idle",
                confidence=0.0,
                hold_progress=0.0,
                cooldown_remaining=0.0,
                calibrating=self._calibrating,
                calibration_progress=len(self._calibration_samples) / CALIBRATION_FRAMES_TARGET,
                active_slot_id=None,
                calibrating_slot_id=self._calibrating_slot_id,
            )
            snapshot = self._telemetry
        self._emit_telemetry(snapshot)

    def _create_landmarker(self) -> mp.tasks.vision.HandLandmarker:
        model_file = ensure_model_file(self._model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_file)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        return mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _run_loop(self) -> None:
        try:
            landmarker = self._create_landmarker()
        except Exception as exc:
            LOGGER.exception("Failed to initialize HandLandmarker: %s", exc)
            self._set_camera_status("error")
            return

        cap: cv2.VideoCapture | None = None
        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(self._camera_index)
                    if not cap.isOpened():
                        cap.release()
                        cap = None
                        self._set_camera_status("unavailable")
                        self._stop_event.wait(CAMERA_RETRY_SECONDS)
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                    cap.set(cv2.CAP_PROP_FPS, 15)
                    self._set_camera_status("active")

                tick_start = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self._set_camera_status("unavailable")
                    self._stop_event.wait(CAMERA_RETRY_SECONDS)
                    continue

                small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_image)

                self._process_result(result, tick_start)

                elapsed = time.monotonic() - tick_start
                sleep_for = FRAME_INTERVAL_SECONDS - elapsed
                if sleep_for > 0:
                    self._stop_event.wait(sleep_for)
        finally:
            if cap is not None:
                cap.release()
            landmarker.close()

    def _process_result(self, result: object, now: float) -> None:
        with self._lock:
            settings = self._settings
            calibrating = self._calibrating
            calibrating_slot_id = self._calibrating_slot_id

        hand_landmarks = getattr(result, "hand_landmarks", None) or []
        enabled_slots = [s for s in settings.slots if s.enabled]

        best_confidence = 0.0
        best_slot_id: str | None = None
        calibration_points: list[tuple[float, float, float]] | None = None

        for hand in hand_landmarks:
            points = [(float(lm.x), float(lm.y), float(lm.z)) for lm in hand]
            if calibration_points is None:
                calibration_points = points
            for slot in enabled_slots:
                score = score_slot_pose(points, slot.gesture, slot.calibrated_vector)
                if best_slot_id is None or score > best_confidence:
                    best_confidence = score
                    best_slot_id = slot.id

        completed_vector: list[float] | None = None
        completed_slot_id: str | None = None
        cal_progress = 0.0
        still_calibrating = False
        active_cal_slot = calibrating_slot_id

        if calibrating:
            with self._lock:
                if calibration_points is not None:
                    self._calibration_samples.append(normalize_landmarks(calibration_points))
                count = len(self._calibration_samples)
                cal_progress = min(1.0, count / CALIBRATION_FRAMES_TARGET)
                if count >= CALIBRATION_FRAMES_TARGET:
                    mean_vec = np.mean(self._calibration_samples, axis=0)
                    norm = float(np.linalg.norm(mean_vec))
                    if norm > 1e-6:
                        mean_vec = mean_vec / norm
                    completed_vector = [float(x) for x in mean_vec.tolist()]
                    completed_slot_id = self._calibrating_slot_id
                    self._calibrating = False
                    self._calibrating_slot_id = None
                    self._calibration_samples = []
                    still_calibrating = False
                    active_cal_slot = None
                else:
                    still_calibrating = True

        if completed_vector is not None and completed_slot_id is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._on_calibrated, completed_slot_id, completed_vector)

        snapshot: TriggerSnapshot = self._state_machine.update(
            confidence=best_confidence,
            now=now,
            sensitivity=settings.sensitivity,
            slot_id=best_slot_id,
        )

        if snapshot.triggered and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._on_trigger, snapshot.active_slot_id)

        telemetry = TelemetryState(
            camera_status="active",
            state=snapshot.state,
            confidence=round(snapshot.confidence, 3),
            hold_progress=round(snapshot.hold_progress, 3),
            cooldown_remaining=round(snapshot.cooldown_remaining, 2),
            calibrating=still_calibrating,
            calibration_progress=round(cal_progress, 3),
            active_slot_id=snapshot.active_slot_id,
            calibrating_slot_id=active_cal_slot,
        )
        with self._lock:
            self._telemetry = telemetry
        self._emit_telemetry(telemetry)
