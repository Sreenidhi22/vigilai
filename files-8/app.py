"""
VigilAI Detection Backend - Flask + YOLOv8-Pose
Detects persons, tracks movement, identifies:
  - Loitering    : dwell-time + movement heuristics
  - Camera stare  : face directed at camera for sustained period
  - Erratic       : running with frequent direction changes (no clear path)
  - Throw         : wrist raised above shoulder + high wrist velocity
  - Attack stance : person advancing + arms raised/aimed at camera
  - Weapon        : knife / gun (COCO knife + optional custom weapons.pt)
Run: python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import time
import os
from collections import deque
import math

app = Flask(__name__)
CORS(app)

# ── CONFIG ────────────────────────────────────────────────────────────────────
LOITER_THRESHOLD_SEC  = 15
MOVEMENT_RADIUS_PX    = 60
MIN_DETECTION_CONF    = 0.45
SUSPICIOUS_SCORE_LOW  = 40
SUSPICIOUS_SCORE_HIGH = 65
TRACK_HISTORY_LEN     = 60
IDLE_PURGE_SEC        = 8

# Pose / action thresholds
POSE_CONF_THRESH      = 0.35
THROW_WRIST_ABOVE_PX  = 20
THROW_MIN_VELOCITY    = 18
THROW_TRIGGER_EVENTS  = 3
ATTACK_ADVANCE_RATIO  = 1.18
ATTACK_WRIST_MARGIN   = 40

# ── NEW: camera-stare thresholds ──────────────────────────────────────────────
STARE_FACING_RATIO    = 0.65   # >65 % of recent frames must show face-toward-camera
STARE_MIN_FRAMES      = 18     # require this many usable frames in window
STARE_WINDOW          = 30     # last N frames considered

# ── NEW: erratic-movement thresholds ──────────────────────────────────────────
ERRATIC_MIN_SPEED     = 12     # px/frame average speed in last 15 frames
ERRATIC_DIR_CHANGES   = 4      # number of >90° turns in last 15 frames
ERRATIC_WINDOW        = 15

# ── NEW: weapon detection ─────────────────────────────────────────────────────
WEAPON_CONF_THRESH    = 0.35
COCO_WEAPON_CLASSES   = {43: "knife", 76: "scissors"}   # COCO IDs we treat as weapons
WEAPON_LINK_IOU       = 0.02     # weapon counts as held if its bbox even slightly
                                 # overlaps a person bbox
WEAPON_LINK_DIST_PX   = 100      # OR centre is within this distance of person bbox

# COCO 17-keypoint indices
KP_NOSE        = 0
KP_L_EYE       = 1
KP_R_EYE       = 2
KP_L_EAR       = 3
KP_R_EAR       = 4
KP_L_SHOULDER  = 5
KP_R_SHOULDER  = 6
KP_L_ELBOW     = 7
KP_R_ELBOW     = 8
KP_L_WRIST     = 9
KP_R_WRIST     = 10
KP_L_HIP       = 11
KP_R_HIP       = 12

# Skeleton edges for server-side visualization
SKELETON = [
    (KP_L_SHOULDER, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_L_ELBOW),
    (KP_L_ELBOW,    KP_L_WRIST),
    (KP_R_SHOULDER, KP_R_ELBOW),
    (KP_R_ELBOW,    KP_R_WRIST),
    (KP_L_SHOULDER, KP_L_HIP),
    (KP_R_SHOULDER, KP_R_HIP),
    (KP_L_HIP,      KP_R_HIP),
]


# ── TRACKER ───────────────────────────────────────────────────────────────────
class PersonTrack:
    def __init__(self, track_id, bbox, timestamp, keypoints=None):
        self.track_id         = track_id
        self.first_seen       = timestamp
        self.last_seen        = timestamp
        self.positions        = deque(maxlen=TRACK_HISTORY_LEN)
        self.bbox_history     = deque(maxlen=TRACK_HISTORY_LEN)
        self.keypoint_history = deque(maxlen=TRACK_HISTORY_LEN)
        self.alert_level      = "normal"
        self.threat_type      = "none"
        self.loiter_sec       = 0.0
        self.confidence       = 0.0
        self.suspicious_score = 0
        self.weapons          = []   # weapons currently linked to this person
        self.weapon_seen_sec  = 0.0  # last time a weapon was associated

        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        self.positions.append((cx, cy, timestamp))
        self.origin = (cx, cy)
        self.bbox_history.append(bbox)
        self.keypoint_history.append(keypoints)

    def update(self, bbox, conf, timestamp, keypoints=None):
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        self.positions.append((cx, cy, timestamp))
        self.bbox_history.append(bbox)
        self.keypoint_history.append(keypoints)
        self.last_seen   = timestamp
        self.confidence  = conf
        self.loiter_sec  = timestamp - self.first_seen

    # ── LOITERING helpers ─────────────────────────────────────────────────────
    def displacement_from_origin(self):
        if len(self.positions) < 2:
            return 0.0
        ox, oy = self.origin
        cx, cy, _ = self.positions[-1]
        return math.hypot(cx - ox, cy - oy)

    def movement_variance(self):
        if len(self.positions) < 5:
            return 999.0
        xs = [p[0] for p in self.positions]
        ys = [p[1] for p in self.positions]
        return float(np.std(xs) + np.std(ys))

    def pace_score(self):
        if len(self.positions) < 12:
            return 0
        xs = [p[0] for p in list(self.positions)[-20:]]
        changes = 0
        for i in range(1, len(xs) - 1):
            if (xs[i] - xs[i-1]) * (xs[i+1] - xs[i]) < -10:
                changes += 1
        return changes

    def _posture_score(self, bbox):
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if w < 1:
            return 0
        ratio = h / w
        if ratio < 1.5:
            return 20
        if ratio > 3.5:
            return 10
        return 0

    def _compute_loitering_score(self):
        score = 0
        score += min(40, int(self.loiter_sec / LOITER_THRESHOLD_SEC * 20))
        mv = self.movement_variance()
        score += 25 if mv < 15 else 15 if mv < 30 else 8 if mv < 50 else 0
        disp = self.displacement_from_origin()
        score += 15 if disp < MOVEMENT_RADIUS_PX / 2 else 8 if disp < MOVEMENT_RADIUS_PX else 0
        score += min(15, self.pace_score() * 3)
        if self.bbox_history:
            score += self._posture_score(self.bbox_history[-1])
        self.suspicious_score = min(100, score)
        return self.suspicious_score

    # ── THROW DETECTION ───────────────────────────────────────────────────────
    def _check_throw(self):
        kp_list = [kp for kp in list(self.keypoint_history)[-12:] if kp is not None]
        if len(kp_list) < 3:
            return False
        events = 0
        for kp in kp_list:
            l_wr = kp[KP_L_WRIST];  l_sh = kp[KP_L_SHOULDER]
            r_wr = kp[KP_R_WRIST];  r_sh = kp[KP_R_SHOULDER]
            if (l_wr[2] > POSE_CONF_THRESH and l_sh[2] > POSE_CONF_THRESH and
                    l_wr[1] < l_sh[1] - THROW_WRIST_ABOVE_PX):
                events += 1
            if (r_wr[2] > POSE_CONF_THRESH and r_sh[2] > POSE_CONF_THRESH and
                    r_wr[1] < r_sh[1] - THROW_WRIST_ABOVE_PX):
                events += 1
        for j in range(1, len(kp_list)):
            prev_kp = kp_list[j - 1]
            curr_kp = kp_list[j]
            for wi in [KP_L_WRIST, KP_R_WRIST]:
                if (prev_kp[wi][2] > POSE_CONF_THRESH and
                        curr_kp[wi][2] > POSE_CONF_THRESH):
                    vel = math.hypot(curr_kp[wi][0] - prev_kp[wi][0],
                                     curr_kp[wi][1] - prev_kp[wi][1])
                    if vel > THROW_MIN_VELOCITY:
                        events += 1
        return events >= THROW_TRIGGER_EVENTS

    # ── ATTACK-STANCE DETECTION ───────────────────────────────────────────────
    def _check_attack_stance(self):
        if len(self.bbox_history) < 8:
            return False
        bboxes     = list(self.bbox_history)
        early_area = max(1, (bboxes[-8][2] - bboxes[-8][0]) *
                            (bboxes[-8][3] - bboxes[-8][1]))
        curr_area  = (bboxes[-1][2] - bboxes[-1][0]) * (bboxes[-1][3] - bboxes[-1][1])
        advancing  = curr_area > early_area * ATTACK_ADVANCE_RATIO

        kp_list = [kp for kp in list(self.keypoint_history)[-5:] if kp is not None]
        if not kp_list:
            return False
        kp   = kp_list[-1]
        l_sh = kp[KP_L_SHOULDER]; r_sh = kp[KP_R_SHOULDER]
        l_wr = kp[KP_L_WRIST];    r_wr = kp[KP_R_WRIST]
        if not (l_sh[2] > POSE_CONF_THRESH and r_sh[2] > POSE_CONF_THRESH and
                l_wr[2] > POSE_CONF_THRESH and r_wr[2] > POSE_CONF_THRESH):
            return False
        sh_dist  = abs(l_sh[0] - r_sh[0])
        wr_dist  = abs(l_wr[0] - r_wr[0])
        avg_sh_y = (l_sh[1] + r_sh[1]) / 2
        avg_wr_y = (l_wr[1] + r_wr[1]) / 2
        arms_forward = (wr_dist < sh_dist * 0.55 and
                        abs(avg_wr_y - avg_sh_y) < ATTACK_WRIST_MARGIN)
        both_raised  = (l_wr[1] < l_sh[1] + 15 and r_wr[1] < r_sh[1] + 15)
        arms_spread  = wr_dist > sh_dist * 2.2
        aggressive = arms_forward or both_raised or arms_spread
        return (advancing and aggressive) or arms_forward

    # ── NEW: CAMERA-STARE DETECTION ───────────────────────────────────────────
    def _is_facing_camera(self, kp):
        """
        Heuristic: face is toward the camera if
          - both shoulders visible AND
          - nose visible AND its x lies BETWEEN the two shoulder xs (with margin)
            (when person turns sideways the nose drifts past one shoulder)
          - AND ideally both eyes are visible (face not pointing away)
        """
        if kp is None:
            return False
        nose, l_sh, r_sh = kp[KP_NOSE], kp[KP_L_SHOULDER], kp[KP_R_SHOULDER]
        if (nose[2] < POSE_CONF_THRESH or
                l_sh[2] < POSE_CONF_THRESH or
                r_sh[2] < POSE_CONF_THRESH):
            return False
        sh_left  = min(l_sh[0], r_sh[0])
        sh_right = max(l_sh[0], r_sh[0])
        sh_width = max(1.0, sh_right - sh_left)
        margin   = sh_width * 0.15
        if not (sh_left - margin < nose[0] < sh_right + margin):
            return False

        # Bonus check: at least one eye visible
        l_eye, r_eye = kp[KP_L_EYE], kp[KP_R_EYE]
        eyes_ok = (l_eye[2] > POSE_CONF_THRESH) or (r_eye[2] > POSE_CONF_THRESH)
        return eyes_ok

    def _check_camera_stare(self):
        """
        Person is staring at the camera if they remain face-to-camera for
        ≥ STARE_FACING_RATIO of the last STARE_WINDOW frames.
        Requires the person to have been tracked for at least 3 seconds
        (otherwise they might just be passing through).
        """
        if self.loiter_sec < 3.0:
            return False
        kp_window = list(self.keypoint_history)[-STARE_WINDOW:]
        usable    = [kp for kp in kp_window if kp is not None]
        if len(usable) < STARE_MIN_FRAMES:
            return False
        facing = sum(1 for kp in usable if self._is_facing_camera(kp))
        return (facing / len(usable)) >= STARE_FACING_RATIO

    # ── NEW: ERRATIC MOVEMENT DETECTION ───────────────────────────────────────
    def _check_erratic(self):
        """
        Erratic running: high speed PLUS many sharp direction changes.
        Looks at last ERRATIC_WINDOW positions:
          • avg per-frame speed > ERRATIC_MIN_SPEED
          • count of turns where the heading vector flips by > 90°
            >= ERRATIC_DIR_CHANGES
        """
        pts = [(p[0], p[1]) for p in list(self.positions)[-ERRATIC_WINDOW:]]
        if len(pts) < ERRATIC_WINDOW - 2:
            return False

        speeds = []
        vecs   = []
        for i in range(1, len(pts)):
            dx = pts[i][0] - pts[i-1][0]
            dy = pts[i][1] - pts[i-1][1]
            d  = math.hypot(dx, dy)
            speeds.append(d)
            if d > 1e-3:
                vecs.append((dx / d, dy / d))
            else:
                vecs.append(None)

        if not speeds:
            return False
        avg_speed = sum(speeds) / len(speeds)
        if avg_speed < ERRATIC_MIN_SPEED:
            return False

        sharp_turns = 0
        for j in range(1, len(vecs)):
            if vecs[j-1] is None or vecs[j] is None:
                continue
            dot = vecs[j-1][0] * vecs[j][0] + vecs[j-1][1] * vecs[j][1]
            # dot < 0 → angle change > 90°
            if dot < 0:
                sharp_turns += 1
        return sharp_turns >= ERRATIC_DIR_CHANGES

    # ── NEW: WEAPON HELPER ────────────────────────────────────────────────────
    def has_recent_weapon(self, now, max_age=2.0):
        return self.weapons and (now - self.weapon_seen_sec) < max_age

    # ── MASTER EVALUATOR ──────────────────────────────────────────────────────
    def evaluate_threats(self, now):
        """
        Threat priority (highest first):
          weapon > attack > throw > erratic > camera_stare > loitering
        """
        # 1. WEAPON — overrides everything
        if self.has_recent_weapon(now):
            wname = self.weapons[0].get("name", "weapon").upper()
            self.threat_type      = "weapon"
            self.alert_level      = "alert"
            self.suspicious_score = 100
            self.weapon_label     = wname
            return

        if self._check_attack_stance():
            self.threat_type      = "attack"
            self.alert_level      = "alert"
            self.suspicious_score = 100
            return

        if self._check_throw():
            self.threat_type      = "throw"
            self.alert_level      = "alert"
            self.suspicious_score = 95
            return

        if self._check_erratic():
            self.threat_type      = "erratic"
            self.alert_level      = "alert"
            self.suspicious_score = 80
            return

        if self._check_camera_stare():
            self.threat_type      = "camera_stare"
            self.alert_level      = "watch"
            self.suspicious_score = max(self.suspicious_score, 70)
            return

        # Fallback: dwell-time loitering
        self.threat_type = "none"
        score = self._compute_loitering_score()
        if score >= SUSPICIOUS_SCORE_HIGH:
            self.alert_level = "alert"
            self.threat_type = "loitering"
        elif score >= SUSPICIOUS_SCORE_LOW:
            self.alert_level = "watch"
        else:
            self.alert_level = "normal"


# ── GLOBAL STATE ──────────────────────────────────────────────────────────────
tracks: dict        = {}
next_track_id       = 1
yolo_model          = None       # primary: pose / person
weapon_model        = None       # secondary: weapons
yolo_model_type     = "DEMO"
weapon_model_type   = "none"
frame_count         = 0


def load_model():
    global yolo_model, weapon_model, yolo_model_type, weapon_model_type
    try:
        from ultralytics import YOLO
        # --- primary person/pose model ---
        try:
            yolo_model = YOLO("yolov8n-pose.pt")
            yolo_model_type = "YOLOv8n-Pose"
            print("✅  YOLOv8n-Pose loaded — pose-based detection active")
        except Exception as e:
            print(f"⚠️  Pose model unavailable ({e}), falling back to YOLOv8n")
            yolo_model = YOLO("yolov8n.pt")
            yolo_model_type = "YOLOv8n"
            print("✅  YOLOv8n loaded — pose-dependent threats disabled")

        # --- secondary weapon model ---
        # Priority:  weapons.pt (custom-trained guns + knives) → COCO yolov8n.pt knife
        if os.path.exists("weapons.pt"):
            try:
                weapon_model      = YOLO("weapons.pt")
                weapon_model_type = "custom-weapons"
                print("✅  Custom weapons.pt loaded — gun + knife detection active")
            except Exception as e:
                print(f"⚠️  Failed to load custom weapons.pt: {e}")
                weapon_model = None
        if weapon_model is None:
            try:
                weapon_model      = YOLO("yolov8n.pt")
                weapon_model_type = "coco-knife"
                print("✅  YOLOv8n (COCO) loaded for KNIFE detection — for guns place a custom 'weapons.pt' beside app.py")
            except Exception as e:
                print(f"⚠️  Could not load any weapon model: {e}")
                weapon_model = None
                weapon_model_type = "none"

    except ImportError:
        print("⚠️  ultralytics not installed — DEMO mode active")
        yolo_model        = None
        weapon_model      = None
        yolo_model_type   = "DEMO"
        weapon_model_type = "demo"


# ── IOU + MATCHING ────────────────────────────────────────────────────────────
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    aA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    aB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (aA + aB - inter)


def match_detections(detections, timestamp, frame_w, frame_h):
    global tracks, next_track_id
    for bbox, conf, keypoints in detections:
        best_id, best_iou_val = None, 0.25
        for tid, trk in tracks.items():
            if trk.bbox_history:
                v = iou(bbox, trk.bbox_history[-1])
                if v > best_iou_val:
                    best_iou_val = v
                    best_id = tid
        if best_id is not None:
            tracks[best_id].update(bbox, conf, timestamp, keypoints)
        else:
            tracks[next_track_id] = PersonTrack(next_track_id, bbox, timestamp, keypoints)
            tracks[next_track_id].confidence = conf
            next_track_id += 1

    stale = [tid for tid, trk in tracks.items()
             if timestamp - trk.last_seen > IDLE_PURGE_SEC]
    for tid in stale:
        del tracks[tid]


def _link_weapons_to_persons(weapon_dets, timestamp):
    """
    Each weapon dict: {"bbox":[x1,y1,x2,y2], "conf":float, "name":str}
    Assign each weapon to the closest containing/overlapping person track.
    """
    # Reset per-frame weapons; weapon_seen_sec keeps decaying naturally
    for trk in tracks.values():
        trk.weapons = []

    for w in weapon_dets:
        wb = w["bbox"]
        wcx = (wb[0] + wb[2]) / 2
        wcy = (wb[1] + wb[3]) / 2
        best_tid, best_score = None, 0.0

        for tid, trk in tracks.items():
            if not trk.bbox_history:
                continue
            pb = trk.bbox_history[-1]
            iou_val = iou(wb, pb)
            inside  = pb[0] <= wcx <= pb[2] and pb[1] <= wcy <= pb[3]
            pcx = (pb[0] + pb[2]) / 2
            pcy = (pb[1] + pb[3]) / 2
            dist = math.hypot(wcx - pcx, wcy - pcy)
            close = dist < WEAPON_LINK_DIST_PX

            score = (1.0 if inside else 0) + iou_val + (0.3 if close else 0)
            if score > best_score and (inside or iou_val > WEAPON_LINK_IOU or close):
                best_score = score
                best_tid   = tid

        if best_tid is not None:
            tracks[best_tid].weapons.append(w)
            tracks[best_tid].weapon_seen_sec = timestamp


# ── VISUALIZATION HELPERS ─────────────────────────────────────────────────────
def _draw_skeleton(frame, keypoints, color):
    for a, b in SKELETON:
        kpa, kpb = keypoints[a], keypoints[b]
        if kpa[2] > POSE_CONF_THRESH and kpb[2] > POSE_CONF_THRESH:
            cv2.line(frame, (int(kpa[0]), int(kpa[1])),
                     (int(kpb[0]), int(kpb[1])), color, 1, cv2.LINE_AA)
    for idx in [KP_L_SHOULDER, KP_R_SHOULDER,
                KP_L_ELBOW,    KP_R_ELBOW,
                KP_L_WRIST,    KP_R_WRIST]:
        kp = keypoints[idx]
        if kp[2] > POSE_CONF_THRESH:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 3, color, -1, cv2.LINE_AA)


def _kp_to_json(kp):
    if kp is None:
        return None
    keys = {
        "n":  KP_NOSE,
        "le_eye": KP_L_EYE, "re_eye": KP_R_EYE,
        "ls": KP_L_SHOULDER, "rs": KP_R_SHOULDER,
        "le": KP_L_ELBOW,    "re": KP_R_ELBOW,
        "lw": KP_L_WRIST,    "rw": KP_R_WRIST,
        "lh": KP_L_HIP,      "rh": KP_R_HIP,
    }
    return {k: [round(float(kp[idx][0]), 1),
                round(float(kp[idx][1]), 1),
                round(float(kp[idx][2]), 2)]
            for k, idx in keys.items()}


# ── WEAPON DETECTION ──────────────────────────────────────────────────────────
def _detect_weapons(frame):
    """Run secondary model and return a list of weapon dicts."""
    if weapon_model is None:
        return []
    weapons = []
    try:
        if weapon_model_type == "coco-knife":
            res = weapon_model(frame, verbose=False,
                               classes=list(COCO_WEAPON_CLASSES.keys()),
                               conf=WEAPON_CONF_THRESH)[0]
            for box in res.boxes:
                cls_id = int(box.cls[0])
                name   = COCO_WEAPON_CLASSES.get(cls_id, "weapon")
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                weapons.append({"bbox": [x1, y1, x2, y2],
                                "conf": round(float(box.conf[0]), 3),
                                "name": name})
        else:  # custom-weapons model — assume names are in model.names
            res = weapon_model(frame, verbose=False, conf=WEAPON_CONF_THRESH)[0]
            names = weapon_model.names if hasattr(weapon_model, "names") else {}
            for box in res.boxes:
                cls_id = int(box.cls[0])
                name   = names.get(cls_id, f"class{cls_id}").lower()
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                weapons.append({"bbox": [x1, y1, x2, y2],
                                "conf": round(float(box.conf[0]), 3),
                                "name": name})
    except Exception as e:
        print(f"⚠️  Weapon detection error: {e}")
    return weapons


# ── MAIN DETECTION PIPELINE ───────────────────────────────────────────────────
def detect_frame(frame_b64: str) -> dict:
    global frame_count
    frame_count += 1
    timestamp = time.time()

    img_data = base64.b64decode(frame_b64.split(',')[-1])
    nparr    = np.frombuffer(img_data, np.uint8)
    frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": "Could not decode frame"}

    h, w = frame.shape[:2]
    detections   = []
    weapon_dets  = []

    if yolo_model is not None:
        extra = {} if yolo_model_type == "YOLOv8n-Pose" else {"classes": [0]}
        results = yolo_model(frame, verbose=False,
                             conf=MIN_DETECTION_CONF, **extra)[0]
        has_pose = results.keypoints is not None
        for i, box in enumerate(results.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            kp   = None
            if has_pose and i < len(results.keypoints.data):
                kp = results.keypoints.data[i].cpu().numpy()
            detections.append(([x1, y1, x2, y2], conf, kp))

        weapon_dets = _detect_weapons(frame)
    else:
        detections, weapon_dets = _demo_detections(w, h, timestamp)

    match_detections(detections, timestamp, w, h)
    _link_weapons_to_persons(weapon_dets, timestamp)

    # Now evaluate threats AFTER weapon assignment
    for trk in tracks.values():
        trk.evaluate_threats(timestamp)

    # ── Annotate ─────────────────────────────────────────────────────────────
    vis = frame.copy()
    THREAT_COLORS = {
        "weapon":       (0,   0, 255),
        "attack":       (0,   0, 230),
        "throw":        (0, 110, 255),
        "erratic":      (0, 200, 255),
        "camera_stare": (0, 200, 255),
        "loitering":    (0,   0, 200),
    }
    LEVEL_COLORS = {
        "normal": (0, 200,   0),
        "watch":  (0, 165, 255),
        "alert":  (0,   0, 210),
    }
    THREAT_TAG = {
        "weapon":       "[WEAPON]",
        "attack":       "[ATTACK]",
        "throw":        "[THROW]",
        "erratic":      "[ERRATIC]",
        "camera_stare": "[STARE]",
        "loitering":    "[LOITER]",
    }

    persons_data = []
    for tid, trk in tracks.items():
        if not trk.bbox_history:
            continue
        bbox = trk.bbox_history[-1]
        x1, y1, x2, y2 = map(int, bbox)

        color = THREAT_COLORS.get(trk.threat_type,
                LEVEL_COLORS.get(trk.alert_level, (0, 200, 0)))

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        tag = THREAT_TAG.get(trk.threat_type, "")
        if trk.threat_type == "weapon" and getattr(trk, "weapon_label", None):
            tag = f"[{trk.weapon_label}]"
        label = f"ID:{tid} {trk.suspicious_score}% {tag}".strip()
        cv2.putText(vis, label, (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        # Trail
        pts = list(trk.positions)
        for i in range(1, len(pts)):
            cv2.line(vis, (int(pts[i-1][0]), int(pts[i-1][1])),
                     (int(pts[i][0]),   int(pts[i][1])),
                     (180, 180, 255), 1)

        # Skeleton
        last_kp = trk.keypoint_history[-1] if trk.keypoint_history else None
        if last_kp is not None:
            _draw_skeleton(vis, last_kp, color)

        # Draw weapon boxes if present
        for w_obj in trk.weapons:
            wx1, wy1, wx2, wy2 = w_obj["bbox"]
            cv2.rectangle(vis, (wx1, wy1), (wx2, wy2), (0, 0, 255), 2)
            cv2.putText(vis, w_obj["name"].upper(),
                        (wx1, max(wy1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

        persons_data.append({
            "id":               tid,
            "bbox":             [x1, y1, x2, y2],
            "confidence":       round(trk.confidence * 100, 1),
            "loiter_seconds":   round(trk.loiter_sec, 1),
            "suspicious_score": trk.suspicious_score,
            "alert_level":      trk.alert_level,
            "threat_type":      trk.threat_type,
            "movement_variance":round(trk.movement_variance(), 1),
            "displacement":     round(trk.displacement_from_origin(), 1),
            "keypoints":        _kp_to_json(last_kp),
            "weapons":          trk.weapons,
            "weapon_label":     getattr(trk, "weapon_label", None)
                                if trk.threat_type == "weapon" else None,
        })

    # Free-floating weapons (not associated with any person)
    free_weapons = [w for w in weapon_dets
                    if not any(any(w is wp for wp in t.weapons) for t in tracks.values())]
    for fw in free_weapons:
        wx1, wy1, wx2, wy2 = fw["bbox"]
        cv2.rectangle(vis, (wx1, wy1), (wx2, wy2), (0, 0, 255), 2)
        cv2.putText(vis, fw["name"].upper() + "?",
                    (wx1, max(wy1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    _, buf = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
    annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    alert_count   = sum(1 for p in persons_data if p["alert_level"]  == "alert")
    watch_count   = sum(1 for p in persons_data if p["alert_level"]  == "watch")
    throw_count   = sum(1 for p in persons_data if p["threat_type"]  == "throw")
    attack_count  = sum(1 for p in persons_data if p["threat_type"]  == "attack")
    weapon_count  = sum(1 for p in persons_data if p["threat_type"]  == "weapon")
    erratic_count = sum(1 for p in persons_data if p["threat_type"]  == "erratic")
    stare_count   = sum(1 for p in persons_data if p["threat_type"]  == "camera_stare")

    return {
        "frame":         annotated_b64,
        "persons":       persons_data,
        "free_weapons":  free_weapons,
        "total":         len(persons_data),
        "alerts":        alert_count,
        "watches":       watch_count,
        "throws":        throw_count,
        "attacks":       attack_count,
        "weapons":       weapon_count,
        "erratics":      erratic_count,
        "stares":        stare_count,
        "frame_id":      frame_count,
        "timestamp":     timestamp,
    }


# ── DEMO MODE ─────────────────────────────────────────────────────────────────
_demo_state: dict = {}


def _demo_detections(w, h, ts):
    """Synthetic detections + simulated weapons for offline testing."""
    if not _demo_state:
        _demo_state['frame']   = 0
        _demo_state['persons'] = [
            # Person 0 – loitering
            {'x': w * 0.25, 'y': h * 0.55, 'dx':  0.20, 'dy':  0.10, 'conf': 0.82},
            # Person 1 – throws every 150 frames
            {'x': w * 0.50, 'y': h * 0.40, 'dx': -0.10, 'dy':  0.05, 'conf': 0.78},
            # Person 2 – erratic running
            {'x': w * 0.75, 'y': h * 0.50, 'dx':  0,    'dy':  0,    'conf': 0.74},
            # Person 3 – stares at camera (face-on, doesn't move much)
            {'x': w * 0.60, 'y': h * 0.65, 'dx':  0,    'dy':  0,    'conf': 0.80},
        ]

    _demo_state['frame'] += 1
    fc = _demo_state['frame']

    dets = []
    for idx, p in enumerate(_demo_state['persons']):
        # Person 2: erratic — random jumps
        if idx == 2:
            p['dx'] = float(np.random.randn() * 8)
            p['dy'] = float(np.random.randn() * 4)
        p['x'] = max(50, min(w - 100, p['x'] + p['dx'] + np.random.randn() * 0.4))
        p['y'] = max(50, min(h - 100, p['y'] + p['dy'] + np.random.randn() * 0.3))
        bw = int(w * 0.10)
        bh = int(h * 0.30)
        x1 = int(p['x'] - bw / 2)
        y1 = int(p['y'] - bh / 2)
        kp = _make_demo_keypoints(x1, y1, bw, bh, fc, idx)
        dets.append(([x1, y1, x1 + bw, y1 + bh], p['conf'], kp))

    # Demo weapon — knife appears in person 1's hand every 200 frames
    weapons = []
    if (fc % 200) < 40:
        p = _demo_state['persons'][1]
        weapons.append({
            "bbox": [int(p['x'] + 5), int(p['y'] - 10),
                     int(p['x'] + 35), int(p['y'] + 25)],
            "conf": 0.72,
            "name": "knife"
        })
    return dets, weapons


def _make_demo_keypoints(x1, y1, bw, bh, fc, person_idx):
    kp  = np.zeros((17, 3), dtype=np.float32)
    cx  = x1 + bw * 0.5
    sh_y = y1 + bh * 0.22

    kp[KP_L_SHOULDER] = [cx - bw * 0.30, sh_y,          0.88]
    kp[KP_R_SHOULDER] = [cx + bw * 0.30, sh_y,          0.88]
    kp[KP_L_HIP]      = [cx - bw * 0.22, y1 + bh * 0.55, 0.82]
    kp[KP_R_HIP]      = [cx + bw * 0.22, y1 + bh * 0.55, 0.82]

    # Person 3 = staring (face-on, eyes visible, nose centered)
    if person_idx == 3:
        kp[KP_NOSE]  = [cx,             y1 + bh * 0.07, 0.95]
        kp[KP_L_EYE] = [cx - bw * 0.06, y1 + bh * 0.05, 0.90]
        kp[KP_R_EYE] = [cx + bw * 0.06, y1 + bh * 0.05, 0.90]
    else:
        # Slightly off-center so they aren't flagged as stare
        offset = math.sin(fc * 0.1 + person_idx) * bw * 0.45
        kp[KP_NOSE]  = [cx + offset, y1 + bh * 0.07, 0.85]
        if person_idx % 2 == 0:
            kp[KP_L_EYE] = [cx - bw * 0.06 + offset, y1 + bh * 0.05, 0.55]

    if person_idx == 1 and (fc % 150) < 28:
        # Throw motion
        phase = (fc % 150) / 28.0
        raise_frac = math.sin(phase * math.pi)
        kp[KP_R_ELBOW] = [cx + bw * 0.25, sh_y - bh * 0.18 * raise_frac, 0.85]
        kp[KP_R_WRIST] = [cx + bw * 0.12, sh_y - bh * 0.42 * raise_frac, 0.85]
        kp[KP_L_ELBOW] = [cx - bw * 0.38, y1 + bh * 0.40,                0.75]
        kp[KP_L_WRIST] = [cx - bw * 0.40, y1 + bh * 0.58,                0.70]
    else:
        kp[KP_L_ELBOW] = [cx - bw * 0.38, y1 + bh * 0.40, 0.75]
        kp[KP_R_ELBOW] = [cx + bw * 0.38, y1 + bh * 0.40, 0.75]
        kp[KP_L_WRIST] = [cx - bw * 0.40, y1 + bh * 0.58, 0.70]
        kp[KP_R_WRIST] = [cx + bw * 0.40, y1 + bh * 0.58, 0.70]

    return kp


# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.route('/detect', methods=['POST'])
def detect():
    data      = request.get_json(force=True)
    frame_b64 = data.get('frame', '')
    if not frame_b64:
        return jsonify({'error': 'No frame provided'}), 400
    return jsonify(detect_frame(frame_b64))


@app.route('/reset', methods=['POST'])
def reset():
    global tracks, frame_count
    tracks.clear()
    frame_count = 0
    return jsonify({'status': 'reset'})


@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        'status':         'running',
        'model':          yolo_model_type,
        'weapon_model':   weapon_model_type,
        'active_tracks':  len(tracks),
        'total_frames':   frame_count,
    })


@app.route('/', methods=['GET'])
def index():
    return "VigilAI Detection API — POST /detect with {frame: base64}"


if __name__ == '__main__':
    load_model()
    print("🚀  Server starting on http://localhost:5050")
    app.run(host='0.0.0.0', port=5050, debug=False)
