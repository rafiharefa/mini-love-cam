# MiniLoveCam

Korean finger heart ("mini love") gesture reaction overlay for **OBS Virtual Camera** and **WhatsApp** on macOS.

Holding a Korean finger heart for `0.8s` triggers a progressive Apple `"hello"`-style cursive write-on animation displaying `"I love you Rania Balqis Ilyasa"` with a `~5.0s` playback window and `3.0s` cooldown.

## Quick Start

### 1-Click macOS App (`MiniLoveCam.app`)

Launch **MiniLoveCam** from Spotlight, `/Applications/MiniLoveCam.app`, or your Dock:

- Automatically starts `mini-love-cam` in the background (`~/Library/Logs/MiniLoveCam.log`).
- Launches **OBS Studio** in the background with `--startvirtualcam`.
- Opens `http://127.0.0.1:8765/control` and adds a Menu Bar icon (`Open Studio`, `Test Trigger`, `Open OBS Studio`, `Restart Detector Server`, `Quit MiniLoveCam`).
- Quitting `MiniLoveCam.app` (`Cmd + Q`) cleanly terminates the background server.

To rebuild `/Applications/MiniLoveCam.app` locally after updates:

```bash
./scripts/build_app.sh
```

### Terminal Start

```bash
uv run mini-love-cam
```

Open the local Control Panel in your browser:

- **Control Panel:** `http://127.0.0.1:8765/control`
- **OBS Browser Source Overlay:** `http://127.0.0.1:8765/overlay`

> Grant **Camera** permission to your terminal/IDE when macOS prompts so the background MediaPipe detector can read the MacBook Air Camera concurrently with OBS.

## OBS Studio → WhatsApp Setup

1. Open **OBS Studio** (`/Applications/OBS.app`) and grant Camera permission when prompted.
2. In **Sources**, add:
   - **Video Capture Device** → select **MacBook Air Camera**.
   - **Browser** (placed above the camera layer) → set URL to `http://127.0.0.1:8765/overlay`, Width `1920`, Height `1080` (or match your OBS canvas), and leave **Custom CSS** blank so transparency works cleanly.
3. Click **Start Virtual Camera** in OBS.
4. In **WhatsApp Desktop** or **WhatsApp Web**, open video call settings and select **OBS Virtual Camera**.

## Controls & Calibration

- **Test Trigger:** Fires the cursive overlay immediately without holding a gesture.
- **Sensitivity:** Adjusts the detection threshold (`0.20`–`0.95`).
- **Mirror Text:** Flips the overlay horizontally if your preview or call setup requires mirrored text.
- **Calibrate Pose:** Hold your preferred Korean finger heart pose in front of the camera for ~1 second to record a custom 21-landmark baseline.

## Running Tests

```bash
uv run pytest
```
