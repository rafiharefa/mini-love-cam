from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

GesturePreset = Literal["korean_finger_heart", "peace_sign", "thumbs_up", "custom"]
ThemePreset = Literal["pure_white_2d", "pastel_rainbow_3d", "neon_rose", "warm_gold", "custom_color"]
FontPreset = Literal["macintosh_skeletal", "snell_roundhand", "apple_chancery", "sf_pro_bold", "brush_script"]
ParticleTheme = Literal["huge_love_hearts", "pastel_confetti", "sparkles_only", "none"]


class ReactionSlot(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=60)
    enabled: bool = True
    gesture: GesturePreset = "korean_finger_heart"
    calibrated_vector: list[float] | None = None
    text: str = Field(default="I love you\nRania Balqis\nIlyasa", min_length=1, max_length=240)
    theme: ThemePreset = "pure_white_2d"
    color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    sync_particles_to_color: bool = False
    font: FontPreset = "macintosh_skeletal"
    particles: ParticleTheme = "huge_love_hearts"


def default_reaction_slots() -> list[ReactionSlot]:
    return [
        ReactionSlot(
            id="mini-love",
            name="Mini Love",
            enabled=True,
            gesture="korean_finger_heart",
            text="I love you\nRania Balqis\nIlyasa",
            theme="pure_white_2d",
            color="#FFFFFF",
            sync_particles_to_color=False,
            font="macintosh_skeletal",
            particles="huge_love_hearts",
        )
    ]


def slot_overlay_payload(slot: ReactionSlot) -> dict[str, Any]:
    return {
        "id": slot.id,
        "name": slot.name,
        "text": slot.text,
        "theme": slot.theme,
        "color": slot.color,
        "sync_particles_to_color": slot.sync_particles_to_color,
        "font": slot.font,
        "particles": slot.particles,
    }


def slot_control_payload(slot: ReactionSlot) -> dict[str, Any]:
    return {
        **slot_overlay_payload(slot),
        "enabled": slot.enabled,
        "gesture": slot.gesture,
        "has_calibration": slot.calibrated_vector is not None,
    }


class AppSettings(BaseModel):
    sensitivity: float = Field(default=0.65, ge=0.2, le=0.95)
    hold_seconds: float = Field(default=0.8, ge=0.1, le=5.0)
    playback_seconds: float = Field(default=5.0, ge=1.0, le=15.0)
    cooldown_seconds: float = Field(default=3.0, ge=0.0, le=15.0)
    mirror_text: bool = False
    calibrated_vector: list[float] | None = None
    slots: list[ReactionSlot] = Field(default_factory=default_reaction_slots)


def load_settings(path: Path = DEFAULT_CONFIG_PATH) -> AppSettings:
    if not path.exists():
        return AppSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "slots" not in raw:
            slots = default_reaction_slots()
            legacy_vec = raw.get("calibrated_vector")
            if isinstance(legacy_vec, list) and len(legacy_vec) == 63:
                slots[0] = slots[0].model_copy(update={"calibrated_vector": legacy_vec})
            raw = {**raw, "slots": [s.model_dump() for s in slots]}
        return AppSettings.model_validate(raw)
    except (OSError, ValueError):
        return AppSettings()


def save_settings(settings: AppSettings, path: Path = DEFAULT_CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(path)
