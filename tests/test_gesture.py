from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from mini_love_cam.app import create_app
from mini_love_cam.config import load_settings
from mini_love_cam.gesture import (
    TriggerStateMachine,
    normalize_landmarks,
    score_korean_finger_heart,
    score_peace_sign,
    score_slot_pose,
    score_thumbs_up,
)


def _base_hand() -> list[tuple[float, float, float]]:
    return [
        (0.0, 0.0, 0.0),     # 0 wrist
        (0.20, -0.25, 0.0),  # 1 thumb cmc
        (0.32, -0.55, 0.0),  # 2 thumb mcp
        (0.40, -0.95, 0.0),  # 3 thumb ip
        (0.28, -1.35, 0.0),  # 4 thumb tip
        (0.15, -0.95, 0.0),  # 5 index mcp
        (0.28, -1.28, 0.0),  # 6 index pip
        (0.35, -1.40, 0.0),  # 7 index dip
        (0.25, -1.36, 0.0),  # 8 index tip
        (0.00, -1.00, 0.0),  # 9 middle mcp
        (0.00, -1.15, 0.0),  # 10 middle pip
        (0.00, -0.92, 0.0),  # 11 middle dip
        (0.00, -0.72, 0.0),  # 12 middle tip
        (-0.15, -0.95, 0.0), # 13 ring mcp
        (-0.15, -1.12, 0.0), # 14 ring pip
        (-0.15, -0.90, 0.0), # 15 ring dip
        (-0.15, -0.70, 0.0), # 16 ring tip
        (-0.30, -0.88, 0.0), # 17 pinky mcp
        (-0.30, -1.05, 0.0), # 18 pinky pip
        (-0.30, -0.86, 0.0), # 19 pinky dip
        (-0.30, -0.68, 0.0), # 20 pinky tip
    ]


def _ok_sign_hand() -> list[tuple[float, float, float]]:
    pts = _base_hand()
    pts[11] = (0.00, -1.42, 0.0)
    pts[12] = (0.00, -1.70, 0.0)
    pts[15] = (-0.17, -1.38, 0.0)
    pts[16] = (-0.18, -1.65, 0.0)
    pts[19] = (-0.34, -1.28, 0.0)
    pts[20] = (-0.36, -1.52, 0.0)
    return pts


def _open_palm_hand() -> list[tuple[float, float, float]]:
    pts = _ok_sign_hand()
    pts[3] = (0.50, -0.70, 0.0)
    pts[4] = (0.65, -0.80, 0.0)
    pts[7] = (0.22, -1.52, 0.0)
    pts[8] = (0.25, -1.75, 0.0)
    return pts


def _closed_fist_hand() -> list[tuple[float, float, float]]:
    pts = _base_hand()
    pts[3] = (0.18, -0.72, 0.0)
    pts[4] = (0.05, -0.70, 0.0)
    pts[7] = (0.12, -0.85, 0.0)
    pts[8] = (0.10, -0.68, 0.0)
    return pts


def _peace_sign_hand() -> list[tuple[float, float, float]]:
    pts = _base_hand()
    pts[3] = (0.05, -0.85, 0.0)
    pts[4] = (-0.08, -0.88, 0.0)
    pts[6] = (0.24, -1.25, 0.0)
    pts[7] = (0.32, -1.52, 0.0)
    pts[8] = (0.40, -1.78, 0.0)
    pts[10] = (-0.02, -1.28, 0.0)
    pts[11] = (-0.08, -1.55, 0.0)
    pts[12] = (-0.14, -1.82, 0.0)
    return pts


def _thumbs_up_hand() -> list[tuple[float, float, float]]:
    pts = _closed_fist_hand()
    pts[2] = (0.24, -0.52, 0.0)
    pts[3] = (0.28, -0.92, 0.0)
    pts[4] = (0.28, -1.36, 0.0)
    pts[6] = (0.14, -1.06, 0.0)
    pts[7] = (0.08, -0.85, 0.0)
    pts[8] = (0.04, -0.68, 0.0)
    return pts


def test_korean_finger_heart_distinguishes_other_poses() -> None:
    assert score_korean_finger_heart(_base_hand()) >= 0.85
    assert score_korean_finger_heart(_ok_sign_hand()) < 0.35
    assert score_korean_finger_heart(_open_palm_hand()) < 0.25
    assert score_korean_finger_heart(_closed_fist_hand()) < 0.35


def test_peace_sign_and_thumbs_up_discrimination() -> None:
    peace = _peace_sign_hand()
    thumbs = _thumbs_up_hand()

    assert score_peace_sign(peace) >= 0.85
    assert score_peace_sign(_base_hand()) < 0.25
    assert score_peace_sign(_open_palm_hand()) < 0.25
    assert score_peace_sign(thumbs) < 0.25

    assert score_thumbs_up(thumbs) >= 0.85
    assert score_thumbs_up(_base_hand()) < 0.25
    assert score_thumbs_up(_closed_fist_hand()) < 0.25
    assert score_thumbs_up(peace) < 0.25


def test_calibrated_pose_and_custom_slot_scoring() -> None:
    custom = _base_hand()
    custom[4] = (0.36, -1.28, 0.0)
    custom[8] = (0.12, -1.32, 0.0)
    cal_vec = normalize_landmarks(custom).tolist()

    mirrored = [(-x, y, z) for x, y, z in custom]
    assert score_korean_finger_heart(custom, cal_vec) >= 0.95
    assert score_korean_finger_heart(mirrored, cal_vec) >= 0.95
    assert score_korean_finger_heart(_open_palm_hand(), cal_vec) < 0.3

    assert score_slot_pose(custom, "custom", cal_vec) >= 0.95
    assert score_slot_pose(_open_palm_hand(), "custom", cal_vec) < 0.3
    assert score_slot_pose(_peace_sign_hand(), "peace_sign") >= 0.85
    assert score_slot_pose(_thumbs_up_hand(), "thumbs_up") >= 0.85


def test_state_machine_hold_grace_cooldown_and_slot_switch() -> None:
    sm = TriggerStateMachine(hold_seconds=0.8, playback_seconds=5.0, cooldown_seconds=3.0)

    s1 = sm.update(0.9, now=1.0, sensitivity=0.65, slot_id="mini-love")
    assert s1.state == "holding"
    assert not s1.triggered
    assert s1.hold_progress == pytest.approx(0.0)

    # Single-frame drop within 0.15s grace window must not reset hold
    s2 = sm.update(0.1, now=1.1, sensitivity=0.65, slot_id=None)
    assert s2.state == "holding"
    assert not s2.triggered

    # Switching to a different slot resets hold elapsed time cleanly
    s_switch = sm.update(0.9, now=1.5, sensitivity=0.65, slot_id="peace")
    assert s_switch.state == "holding"
    assert s_switch.active_slot_id == "peace"
    assert s_switch.hold_progress == pytest.approx(0.0)

    s3 = sm.update(0.9, now=1.9, sensitivity=0.65, slot_id="peace")
    assert s3.hold_progress == pytest.approx(0.4 / 0.8)

    s4 = sm.update(0.9, now=2.32, sensitivity=0.65, slot_id="peace")
    assert s4.state == "playing"
    assert s4.triggered
    assert s4.active_slot_id == "peace"

    assert sm.update(0.95, now=5.0, sensitivity=0.65, slot_id="peace").state == "playing"
    assert sm.update(0.95, now=8.0, sensitivity=0.65, slot_id="peace").state == "cooldown"

    # Re-armed after 10.32
    s5 = sm.update(0.9, now=10.5, sensitivity=0.65, slot_id="mini-love")
    assert s5.state == "holding"
    assert not s5.triggered

    s6 = sm.update(0.9, now=11.35, sensitivity=0.65, slot_id="mini-love")
    assert s6.triggered
    assert s6.active_slot_id == "mini-love"


def test_legacy_config_migration(tmp_path) -> None:
    legacy_vec = normalize_landmarks(_base_hand()).tolist()
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "sensitivity": 0.75,
                "mirror_text": True,
                "calibrated_vector": legacy_vec,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_settings(config_file)
    assert loaded.sensitivity == pytest.approx(0.75)
    assert loaded.mirror_text is True
    assert len(loaded.slots) == 1
    assert loaded.slots[0].id == "mini-love"
    assert loaded.slots[0].calibrated_vector == legacy_vec


def test_api_routes_slot_crud_and_overlay_websocket(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MINI_LOVE_CAM_NO_CAMERA", "1")
    app = create_app(config_path=tmp_path / "config.json")

    with TestClient(app) as client:
        overlay_res = client.get("/overlay")
        assert overlay_res.status_code == 200
        assert "I love you" in overlay_res.text
        assert "Rania Balqis" in overlay_res.text
        assert "Ilyasa" in overlay_res.text
        assert "MacintoshSkeletal" in overlay_res.text

        font_res = client.get("/static/fonts/MacintoshSkeletalVariable.otf")
        assert font_res.status_code == 200
        assert len(font_res.content) > 10_000

        control_res = client.get("/control")
        assert control_res.status_code == 200

        state_res = client.get("/api/state")
        assert state_res.status_code == 200
        state_json = state_res.json()
        assert state_json["camera_status"] == "disabled"
        assert len(state_json["slots"]) == 1
        assert state_json["slots"][0]["id"] == "mini-love"

        create_res = client.post(
            "/api/slots",
            json={
                "name": "Peace Glow",
                "gesture": "peace_sign",
                "text": "Good Vibes\nAlways",
                "theme": "custom_color",
                "color": "#FF66AA",
                "sync_particles_to_color": True,
                "font": "sf_pro_bold",
                "particles": "sparkles_only",
            },
        )
        assert create_res.status_code == 201
        created_id = create_res.json()["created_slot_id"]
        assert created_id == "peace-glow"

        update_res = client.put(
            f"/api/slots/{created_id}",
            json={"text": "Updated Line 1\nLine 2", "color": "#00FFAA"},
        )
        assert update_res.status_code == 200
        updated_slot = next(s for s in update_res.json()["slots"] if s["id"] == created_id)
        assert updated_slot["text"] == "Updated Line 1\nLine 2"
        assert updated_slot["color"] == "#00FFAA"
        assert "calibrated_vector" not in updated_slot

        settings_res = client.post(
            "/api/settings",
            json={"sensitivity": 0.8, "mirror_text": True},
        )
        assert settings_res.status_code == 200
        assert settings_res.json()["settings"]["mirror_text"] is True

        with client.websocket_connect("/ws/overlay") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "settings"
            assert initial["mirror_text"] is True

            trig = client.post(f"/api/slots/{created_id}/trigger")
            assert trig.status_code == 200
            event = ws.receive_json()
            assert event["type"] == "trigger"
            assert event["source"] == "manual"
            assert event["slot"]["id"] == created_id
            assert event["slot"]["text"] == "Updated Line 1\nLine 2"
            assert event["slot"]["sync_particles_to_color"] is True
            assert "calibrated_vector" not in event["slot"]

        del_res = client.delete(f"/api/slots/{created_id}")
        assert del_res.status_code == 200
        assert all(s["id"] != created_id for s in del_res.json()["slots"])
        assert client.delete(f"/api/slots/{created_id}").status_code == 404
