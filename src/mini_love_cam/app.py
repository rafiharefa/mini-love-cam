from __future__ import annotations

import asyncio
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mini_love_cam.camera import CameraGestureWorker, TelemetryState
from mini_love_cam.config import (
    AppSettings,
    DEFAULT_CONFIG_PATH,
    FontPreset,
    GesturePreset,
    ParticleTheme,
    ReactionSlot,
    ThemePreset,
    load_settings,
    save_settings,
    slot_control_payload,
    slot_overlay_payload,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SettingsUpdate(BaseModel):
    sensitivity: float | None = Field(default=None, ge=0.2, le=0.95)
    mirror_text: bool | None = None


class TriggerRequest(BaseModel):
    slot_id: str | None = None


class SlotCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    enabled: bool = True
    gesture: GesturePreset = "korean_finger_heart"
    text: str = Field(default="I love you\nRania Balqis\nIlyasa", min_length=1, max_length=240)
    theme: ThemePreset = "pure_white_2d"
    color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    sync_particles_to_color: bool = False
    font: FontPreset = "macintosh_skeletal"
    particles: ParticleTheme = "huge_love_hearts"


class SlotUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    enabled: bool | None = None
    gesture: GesturePreset | None = None
    text: str | None = Field(default=None, min_length=1, max_length=240)
    theme: ThemePreset | None = None
    color: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    sync_particles_to_color: bool | None = None
    font: FontPreset | None = None
    particles: ParticleTheme | None = None


def _generate_slot_id(name: str, existing_ids: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "slot"
    slug = slug[:40]
    if slug not in existing_ids:
        return slug
    index = 2
    while f"{slug}-{index}" in existing_ids:
        index += 1
    return f"{slug}-{index}"


class RuntimeHub:
    """Owns persisted settings, reaction slots, WebSocket clients, and camera worker."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = config_path
        self.settings: AppSettings = load_settings(config_path)
        self.telemetry: TelemetryState = TelemetryState(
            camera_status="disabled" if os.environ.get("MINI_LOVE_CAM_NO_CAMERA") == "1" else "starting"
        )
        self.overlay_clients: set[WebSocket] = set()
        self.control_clients: set[WebSocket] = set()
        self.worker: CameraGestureWorker | None = None
        self._control_task: asyncio.Task[None] | None = None

    def find_slot_index(self, slot_id: str | None) -> int | None:
        if slot_id is None:
            return None
        for idx, slot in enumerate(self.settings.slots):
            if slot.id == slot_id:
                return idx
        return None

    def find_slot(self, slot_id: str | None) -> ReactionSlot | None:
        idx = self.find_slot_index(slot_id)
        return self.settings.slots[idx] if idx is not None else None

    def default_slot(self) -> ReactionSlot | None:
        for slot in self.settings.slots:
            if slot.enabled:
                return slot
        return self.settings.slots[0] if self.settings.slots else None

    def settings_payload(self) -> dict[str, Any]:
        return {
            "sensitivity": self.settings.sensitivity,
            "hold_seconds": self.settings.hold_seconds,
            "playback_seconds": self.settings.playback_seconds,
            "cooldown_seconds": self.settings.cooldown_seconds,
            "mirror_text": self.settings.mirror_text,
            "has_calibration": any(s.calibrated_vector is not None for s in self.settings.slots),
        }

    def state_payload(self) -> dict[str, Any]:
        return {
            "camera_status": self.telemetry.camera_status,
            "state": self.telemetry.state,
            "confidence": self.telemetry.confidence,
            "hold_progress": self.telemetry.hold_progress,
            "cooldown_remaining": self.telemetry.cooldown_remaining,
            "calibrating": self.telemetry.calibrating,
            "calibration_progress": self.telemetry.calibration_progress,
            "active_slot_id": self.telemetry.active_slot_id,
            "calibrating_slot_id": self.telemetry.calibrating_slot_id,
            "has_calibration": any(s.calibrated_vector is not None for s in self.settings.slots),
            "settings": self.settings_payload(),
            "slots": [slot_control_payload(s) for s in self.settings.slots],
        }

    def persist_settings(self, updated: AppSettings) -> None:
        self.settings = updated
        save_settings(self.settings, self.config_path)
        if self.worker is not None:
            self.worker.update_settings(self.settings)

    async def broadcast_overlay(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.overlay_clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.overlay_clients.discard(ws)

    async def broadcast_control(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.control_clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.control_clients.discard(ws)

    async def emit_trigger(self, slot: ReactionSlot | None, source: str) -> None:
        payload: dict[str, Any] = {"type": "trigger", "source": source}
        if slot is not None:
            payload["slot"] = slot_overlay_payload(slot)
        await self.broadcast_overlay(payload)

    def handle_worker_trigger(self, slot_id: str | None) -> None:
        slot = self.find_slot(slot_id) or self.default_slot()
        asyncio.create_task(self.emit_trigger(slot, source="gesture"))

    def handle_worker_telemetry(self, telemetry: TelemetryState) -> None:
        self.telemetry = telemetry

    def handle_worker_calibrated(self, slot_id: str, vector: list[float]) -> None:
        idx = self.find_slot_index(slot_id)
        if idx is None:
            return
        slots = list(self.settings.slots)
        slots[idx] = slots[idx].model_copy(update={"calibrated_vector": vector})
        self.persist_settings(self.settings.model_copy(update={"slots": slots}))
        asyncio.create_task(self.broadcast_control({"type": "telemetry", **self.state_payload()}))

    async def _control_broadcast_loop(self) -> None:
        try:
            while True:
                if self.control_clients:
                    await self.broadcast_control({"type": "telemetry", **self.state_payload()})
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            return

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._control_task = asyncio.create_task(self._control_broadcast_loop())
        if os.environ.get("MINI_LOVE_CAM_NO_CAMERA") == "1":
            self.telemetry = TelemetryState(camera_status="disabled")
            return
        self.worker = CameraGestureWorker(
            settings=self.settings,
            loop=loop,
            on_trigger=self.handle_worker_trigger,
            on_telemetry=self.handle_worker_telemetry,
            on_calibrated=self.handle_worker_calibrated,
        )
        self.worker.start()

    async def stop(self) -> None:
        if self._control_task is not None:
            self._control_task.cancel()
            try:
                await self._control_task
            except asyncio.CancelledError:
                pass
            self._control_task = None
        if self.worker is not None:
            self.worker.stop()
            self.worker = None


def create_app(config_path: Path = DEFAULT_CONFIG_PATH) -> FastAPI:
    hub = RuntimeHub(config_path=config_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop = asyncio.get_running_loop()
        hub.start(loop)
        try:
            yield
        finally:
            await hub.stop()

    fastapi_app = FastAPI(title="MiniLoveCam", version="0.1.0", lifespan=lifespan)
    fastapi_app.state.hub = hub
    fastapi_app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @fastapi_app.get("/")
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/control")

    @fastapi_app.get("/overlay")
    async def overlay_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "overlay.html")

    @fastapi_app.get("/control")
    async def control_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "control.html")

    @fastapi_app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return hub.state_payload()

    @fastapi_app.post("/api/trigger")
    async def trigger_overlay(payload: TriggerRequest | None = Body(default=None)) -> dict[str, Any]:
        slot = hub.find_slot(payload.slot_id) if payload and payload.slot_id else hub.default_slot()
        if payload and payload.slot_id and slot is None:
            raise HTTPException(status_code=404, detail=f"Slot '{payload.slot_id}' not found.")
        await hub.emit_trigger(slot, source="manual")
        return {"status": "triggered", "slot_id": slot.id if slot else None}

    @fastapi_app.post("/api/settings")
    async def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if payload.sensitivity is not None:
            updates["sensitivity"] = payload.sensitivity
        if payload.mirror_text is not None:
            updates["mirror_text"] = payload.mirror_text
        if updates:
            hub.persist_settings(hub.settings.model_copy(update=updates))
            await hub.broadcast_overlay(
                {
                    "type": "settings",
                    "mirror_text": hub.settings.mirror_text,
                    "playback_seconds": hub.settings.playback_seconds,
                }
            )
            await hub.broadcast_control({"type": "telemetry", **hub.state_payload()})
        return hub.state_payload()

    @fastapi_app.post("/api/slots", status_code=201)
    async def create_slot(payload: SlotCreate) -> dict[str, Any]:
        existing_ids = {s.id for s in hub.settings.slots}
        slot_id = _generate_slot_id(payload.name, existing_ids)
        new_slot = ReactionSlot(id=slot_id, **payload.model_dump())
        slots = [*hub.settings.slots, new_slot]
        hub.persist_settings(hub.settings.model_copy(update={"slots": slots}))
        await hub.broadcast_control({"type": "telemetry", **hub.state_payload()})
        return {"created_slot_id": slot_id, **hub.state_payload()}

    @fastapi_app.put("/api/slots/{slot_id}")
    async def update_slot(slot_id: str, payload: SlotUpdate) -> dict[str, Any]:
        idx = hub.find_slot_index(slot_id)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Slot '{slot_id}' not found.")
        updates = payload.model_dump(exclude_unset=True)
        if updates:
            slots = list(hub.settings.slots)
            slots[idx] = slots[idx].model_copy(update=updates)
            hub.persist_settings(hub.settings.model_copy(update={"slots": slots}))
            await hub.broadcast_control({"type": "telemetry", **hub.state_payload()})
        return hub.state_payload()

    @fastapi_app.delete("/api/slots/{slot_id}")
    async def delete_slot(slot_id: str) -> dict[str, Any]:
        idx = hub.find_slot_index(slot_id)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Slot '{slot_id}' not found.")
        slots = [s for s in hub.settings.slots if s.id != slot_id]
        hub.persist_settings(hub.settings.model_copy(update={"slots": slots}))
        await hub.broadcast_control({"type": "telemetry", **hub.state_payload()})
        return hub.state_payload()

    @fastapi_app.post("/api/slots/{slot_id}/trigger")
    async def trigger_slot(slot_id: str) -> dict[str, Any]:
        slot = hub.find_slot(slot_id)
        if slot is None:
            raise HTTPException(status_code=404, detail=f"Slot '{slot_id}' not found.")
        await hub.emit_trigger(slot, source="manual")
        return {"status": "triggered", "slot_id": slot.id}

    @fastapi_app.post("/api/slots/{slot_id}/calibrate")
    async def start_slot_calibration(slot_id: str) -> dict[str, Any]:
        if hub.find_slot(slot_id) is None:
            raise HTTPException(status_code=404, detail=f"Slot '{slot_id}' not found.")
        if hub.worker is None or not hub.worker.start_calibration(slot_id):
            raise HTTPException(
                status_code=409,
                detail="Live camera is not active yet. Allow Camera access and wait for active status.",
            )
        return {"calibrating": True, "slot_id": slot_id}

    @fastapi_app.delete("/api/slots/{slot_id}/calibrate")
    async def clear_slot_calibration(slot_id: str) -> dict[str, Any]:
        idx = hub.find_slot_index(slot_id)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Slot '{slot_id}' not found.")
        slots = list(hub.settings.slots)
        slots[idx] = slots[idx].model_copy(update={"calibrated_vector": None})
        hub.persist_settings(hub.settings.model_copy(update={"slots": slots}))
        await hub.broadcast_control({"type": "telemetry", **hub.state_payload()})
        return hub.state_payload()

    @fastapi_app.post("/api/calibrate")
    async def start_calibration() -> dict[str, Any]:
        slot = hub.default_slot()
        slot_id = slot.id if slot is not None else "mini-love"
        if hub.worker is None or not hub.worker.start_calibration(slot_id):
            raise HTTPException(
                status_code=409,
                detail="Live camera is not active yet. Allow Camera access and wait for active status.",
            )
        return {"calibrating": True, "slot_id": slot_id}

    @fastapi_app.delete("/api/calibrate")
    async def clear_calibration() -> dict[str, Any]:
        slot = hub.default_slot()
        if slot is not None:
            idx = hub.find_slot_index(slot.id)
            if idx is not None:
                slots = list(hub.settings.slots)
                slots[idx] = slots[idx].model_copy(update={"calibrated_vector": None})
                hub.persist_settings(hub.settings.model_copy(update={"slots": slots}))
        await hub.broadcast_control({"type": "telemetry", **hub.state_payload()})
        return hub.state_payload()

    @fastapi_app.websocket("/ws/overlay")
    async def overlay_ws(ws: WebSocket) -> None:
        await ws.accept()
        hub.overlay_clients.add(ws)
        try:
            default_slot = hub.default_slot()
            await ws.send_json(
                {
                    "type": "settings",
                    "mirror_text": hub.settings.mirror_text,
                    "playback_seconds": hub.settings.playback_seconds,
                    **({"slot": slot_overlay_payload(default_slot)} if default_slot else {}),
                }
            )
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            hub.overlay_clients.discard(ws)

    @fastapi_app.websocket("/ws/control")
    async def control_ws(ws: WebSocket) -> None:
        await ws.accept()
        hub.control_clients.add(ws)
        try:
            await ws.send_json({"type": "telemetry", **hub.state_payload()})
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            hub.control_clients.discard(ws)

    return fastapi_app


app = create_app()
