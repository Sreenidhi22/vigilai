# VigilAI — Police Yard Threat Detection v3.0

Real-time threat detection built for a **police-yard scenario**: the yard is publicly accessible (citizens can pass through) but the department stores confidential material there, so guards monitor a CCTV feed from their phones and need to be alerted when someone behaves suspiciously.

The system runs in the browser, sends frames to a local Python + YOLOv8-Pose backend, and surfaces six categories of suspicious behavior with separate badges, banners, and sounds.

---

## Threats Detected

| # | Threat | What triggers it |
|---|--------|------------------|
| 1 | **WEAPON** 🚨 | Knife, gun, or other weapon detected on or near a person |
| 2 | **ATTACK STANCE** 🔫 | Person advancing toward camera with arms raised / aimed at it |
| 3 | **THROW** 🎯 | Wrist raised above shoulder + high wrist velocity (winding up to throw) |
| 4 | **ERRATIC MOVEMENT** ⚡ | Running with no clear pattern — high speed + many sharp direction changes |
| 5 | **CAMERA STARE** 👁 | Person fixated on the camera (face toward camera for sustained time) |
| 6 | **LOITERING** ⚠ | Standing / pacing in the yard for too long |

Priority chain (highest first): **WEAPON → ATTACK → THROW → ERRATIC → LOITERING → CAMERA STARE → WATCH → NORMAL**

---

## Architecture

```
[Guard's phone / CCTV display]            [Python backend — local or cloud]
   index.html (webcam → JPEG)  ───────►   app.py (Flask + YOLOv8-Pose)
   Canvas overlay + skeleton              Person + pose detection
   Badges / banners / alarms              Weapon detection (secondary model)
                                           Threat reasoning + tracker
                                           Returns annotated JSON
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install flask flask-cors opencv-python ultralytics numpy
```

### 2. Start the backend
```bash
python app.py
```
On first run this auto-downloads:
- `yolov8n-pose.pt` (~7 MB) — person detection + pose keypoints
- `yolov8n.pt` (~6 MB) — used as a fallback for COCO-knife detection

### 3. Open the frontend
```bash
open index.html        # macOS
start index.html       # Windows
xdg-open index.html    # Linux
```

### 4. In the browser
1. **CONNECT** — verifies backend reachable; shows both models in the status pill
2. **START CAM** — grants webcam access and starts processing
3. *(Optional)* Enable **Audio alarm** — six distinct tones, one per threat

---

## Detection Logic

### 1. Weapon detection 🚨
A **secondary** YOLO model runs in parallel with the person detector.

Source priority:
1. **`weapons.pt`** — if you drop a custom-trained model (gun + knife) beside `app.py`, it's used automatically. Class names come from the model itself.
2. **COCO `yolov8n.pt`** — fallback. Detects **knife** (class 43) and **scissors** (class 76) out of the box. (No gun — COCO doesn't include firearms; train your own to add them.)

Each detected weapon is **linked to the nearest person** by:
- IoU overlap with a person's bounding box, **OR**
- Weapon centre falling inside the person bbox, **OR**
- Weapon centre within 100 px of a person centre

The associated person gets `threat_type = "weapon"` for the next 2 seconds (so brief frame drops don't lose the alert). Weapons not linked to anyone are drawn with a dashed red box on the canvas.

### 2. Camera stare 👁
A person is "facing the camera" when:
- Both shoulders visible
- Nose visible AND its x-coordinate falls **between** the two shoulders (with a small margin) — when they turn sideways the nose drifts past one shoulder
- At least one eye visible

If **≥ 65 %** of the last 30 usable frames meet this condition (and the person has been tracked for at least 3 seconds), they're flagged. This avoids false-positives from people who are simply walking past while facing forward.

### 3. Erratic movement ⚡
Looking at the last 15 tracked positions:
- Average per-frame speed > **12 px/frame**
- Number of "sharp turns" (heading vector flipped > 90°) ≥ **4**

Both conditions must hold — fast walking in a straight line is fine; spinning in place is fine; **fast and unpredictable** is the alert.

### 4. Loitering (existing) ⚠
Score 0–100 from five factors:

| Factor | Max Points |
|--------|-----------|
| Dwell time | 40 |
| Low movement variance | 25 |
| Small displacement from origin | 15 |
| Pacing (back-and-forth) | 15 |
| Posture (bbox aspect ratio) | 10 |

`>= 65 %` → **LOITERING ALERT**, `>= 40 %` → **WATCH**.

### 5. Throw (existing) 🎯
Three+ events in the last 12 frames where:
- A wrist sits **above** the same-side shoulder (arm raised), **OR**
- A wrist moves faster than 18 px/frame (release snap)

### 6. Attack stance (existing) 🔫
**Advancing** (bbox area grew ≥ 18 % over 8 frames) **AND** an aggressive arm pose:
- Wrists close together at shoulder height (gun-aim)
- Both wrists raised to or above shoulder level
- Wrists spread > 2× shoulder width (brandishing)

The "wrists aimed at camera" condition triggers the alert even without forward movement.

---

## Training a custom weapon model

Out of the box you only get **knife / scissors** detection. To detect **guns** as well:

1. Collect or download a labeled dataset (e.g., from Roboflow Universe — search "weapons" / "gun knife")
2. Train a YOLOv8 model:
   ```bash
   yolo detect train data=weapons.yaml model=yolov8n.pt epochs=80 imgsz=640
   ```
3. Copy the resulting `runs/detect/train/weights/best.pt` into the project folder, renamed to **`weapons.pt`**
4. Restart `python app.py` — you'll see `✅ Custom weapons.pt loaded — gun + knife detection active`

---

## Dashboard reference

| UI element | Threat |
|---|---|
| Pulsing red `WEAPON <name>` badge + dashed/solid red box on weapon | Weapon detected |
| Crimson flashing `ATTACK` badge + 🔫 icon | Attack stance |
| Orange pulsing `THROW` badge + 🎯 icon | Throwing motion |
| Pink `ERRATIC` badge + ⚡ icon | Erratic running |
| Purple `STARE` badge + 👁 icon | Camera stare |
| Red `LOITERING` badge + ⚠ icon | Dwell-time alert |
| Yellow `WATCH` badge | Elevated suspicion (loitering score 40–64 %) |
| Skeleton overlay | Shoulders / elbows / wrists / hips visualized |
| Stats grid | PERSONS · WATCH · STARE · ERRATIC · THROW · ATTACK · WEAPON |
| Event log | Color-coded per threat type, newest first |

---

## API Reference

| Endpoint | Method | Body | Description |
|----------|--------|------|-------------|
| `/detect` | POST | `{frame: "data:image/jpeg;base64,…"}` | Run detection on a frame |
| `/status` | GET | — | `{model, weapon_model, active_tracks, total_frames}` |
| `/reset`  | POST | — | Clears all tracks |

### `/detect` Response
```json
{
  "persons":      [...],
  "free_weapons": [...],
  "total":        2,
  "alerts":       1,
  "watches":      0,
  "throws":       0,
  "attacks":      1,
  "weapons":      1,
  "erratics":     0,
  "stares":       1,
  "frame_id":     412,
  "timestamp":    1714490000.12
}
```

### Person object
```json
{
  "id": 3,
  "bbox": [x1, y1, x2, y2],
  "confidence": 87.4,
  "loiter_seconds": 42.1,
  "suspicious_score": 100,
  "alert_level": "alert",
  "threat_type": "weapon",
  "weapons": [
    { "bbox": [x1,y1,x2,y2], "conf": 0.74, "name": "knife" }
  ],
  "weapon_label": "KNIFE",
  "movement_variance": 12.3,
  "displacement": 28.5,
  "keypoints": {
    "n":  [x, y, conf],
    "le_eye":[x,y,c], "re_eye":[x,y,c],
    "ls": [x, y, conf], "rs": [x, y, conf],
    "le": [x, y, conf], "re": [x, y, conf],
    "lw": [x, y, conf], "rw": [x, y, conf],
    "lh": [x, y, conf], "rh": [x, y, conf]
  }
}
```

`threat_type` values: `"none"` · `"loitering"` · `"camera_stare"` · `"erratic"` · `"throw"` · `"attack"` · `"weapon"`

---

## Configuration (top of `app.py`)

| Constant | Default | Description |
|---|---|---|
| `LOITER_THRESHOLD_SEC` | 15 | Seconds before loitering score starts rising |
| `MOVEMENT_RADIUS_PX` | 60 | Pixel radius treated as "not moved" |
| `STARE_FACING_RATIO` | 0.65 | Ratio of recent frames showing face-toward-camera |
| `STARE_WINDOW` | 30 | Window size for stare evaluation |
| `STARE_MIN_FRAMES` | 18 | Min usable frames in window |
| `ERRATIC_MIN_SPEED` | 12 | px/frame avg speed threshold |
| `ERRATIC_DIR_CHANGES` | 4 | Sharp turns required in window |
| `ERRATIC_WINDOW` | 15 | Position-history window |
| `THROW_WRIST_ABOVE_PX` | 20 | How far above shoulder wrist must be |
| `THROW_MIN_VELOCITY` | 18 | Min wrist speed (px/frame) for throw |
| `THROW_TRIGGER_EVENTS` | 3 | Throw events in 12-frame window to trigger |
| `ATTACK_ADVANCE_RATIO` | 1.18 | Bbox area growth ratio = advancing |
| `ATTACK_WRIST_MARGIN` | 40 | Wrist-to-shoulder-height tolerance (px) |
| `WEAPON_CONF_THRESH` | 0.35 | YOLO conf threshold for weapon detection |
| `WEAPON_LINK_DIST_PX` | 100 | Max distance to associate weapon with a person |
| `MIN_DETECTION_CONF` | 0.45 | YOLO conf threshold for persons |
| `IDLE_PURGE_SEC` | 8 | Remove track after N seconds without detection |

---

## Expose backend remotely (optional)

### ngrok (best for live demos)
```bash
ngrok http 5050
# Copy the https://xxxx.ngrok.io URL into the frontend's BACKEND URL field
```

### Render.com (free persistent HTTPS)
1. Push this folder to GitHub
2. Render.com → New Web Service → connect repo
3. Start Command: `python app.py`

---

## Requirements

- Python 3.9+
- Webcam, IP camera (RTSP), or CCTV feed
- Chrome / Edge browser (for the Camera API)
- 2 GB RAM minimum
- GPU optional — CPU inference runs at ~3–5 FPS with both models loaded
- DEMO mode (no `ultralytics` installed) works without any model and simulates loitering, throw, erratic, stare, and a knife appearing in person 1's hand
