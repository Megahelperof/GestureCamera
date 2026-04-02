
import cv2
import numpy as np
import os, sys, json, time, threading, urllib.request, math
from pathlib import Path
from collections import deque

import tkinter as tk
from tkinter import ttk, messagebox

try:
    import pyvirtualcam
    VIRTUAL_CAM = True
except ImportError:
    VIRTUAL_CAM = False

import mediapipe as mp
USE_TASKS_API = False
try:
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision
    _HandLandmarker        = _mp_vision.HandLandmarker
    _HandLandmarkerOptions = _mp_vision.HandLandmarkerOptions
    _RunningMode           = _mp_vision.RunningMode
    _BaseOptions           = _mp_python.BaseOptions
    USE_TASKS_API = True
except Exception:
    pass

if not USE_TASKS_API:
    try:
        _mp_hands   = mp.solutions.hands
        _mp_drawing = mp.solutions.drawing_utils
        _mp_styles  = mp.solutions.drawing_styles
    except AttributeError:
        print("[ERROR] mediapipe broken. pip install mediapipe")
        sys.exit(1)

BASE_DIR        = Path(__file__).parent
IMAGES_FOLDER   = BASE_DIR / "images"
CONFIG_PATH     = BASE_DIR / "config.json"
HAND_MODEL_PATH = BASE_DIR / "hand_landmarker.task"
HAND_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
                   "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

IMAGES_FOLDER.mkdir(parents=True, exist_ok=True)

ALL_GESTURES = {
    "FIST":          "✊ Fist (all closed)",
    "INDEX":         "☝️ Index finger up",
    "PEACE":         "✌️ Peace / V sign",
    "THREE":         "🤟 Three fingers (IMR)",
    "FOUR":          "🖖 Four fingers (IMRP)",
    "OPEN":          "🖐️ Open hand (all up)",
    "THUMBS_UP":     "👍 Thumbs up",
    "THUMBS_DOWN":   "👎 Thumbs down (thumb+index down)",
    "PINCH":         "🤌 Pinch (thumb+index close)",
    "GUN":           "🔫 Gun (thumb+index L-shape)",
    "ROCK":          "🤘 Rock (index+pinky up)",
    "SPOCK":         "🖖 Spock (V between middle/ring)",
    "OK":            "👌 OK (ring+pinky up only)",
    "CALL_ME":       "🤙 Call me (thumb+pinky up)",
    "MIDDLE":        "🖕 Middle finger only",
    "CLAW":          "🦞 Claw (all half-bent)",
    "HEART":         "🫰 Snap / finger heart",
}

SYSTEM_GESTURES = {"OPEN"}   

DEFAULT_CONFIG = {
    "camera_index":    0,
    "frame_width":     1280,
    "frame_height":    720,
    "fps":             30,
    "flip_h":          True,  
    "flip_v":          False,
    "gesture_hold":    0.6,
    "overlay_alpha":   0.88,
    "overlay_mode":    "center",  
    "size_mode":       "fit",    
    "size_custom_pct": 80,       
    "show_skeleton":   True,
    "show_hud":        True,
    "vcam_enabled":    True,
    "gesture_map":     {},
}

def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH) as f:
                saved = json.load(f)
            cfg.update(saved)
        except Exception:
            pass
    return cfg

def save_config(cfg):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)

def load_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])
    images = {}
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is not None:
            images[p.name] = img
    return images  

def ensure_model():
    if HAND_MODEL_PATH.exists():
        return
    print("[INFO] Downloading hand model (~3 MB)...")
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
    print("[INFO] Model ready.")

def fingers_state(lms, is_right=True):
    """Returns [thumb, index, middle, ring, pinky] booleans (True = extended)."""
    tips = [4, 8, 12, 16, 20]
    pips = [3, 7, 11, 15, 19]
    f = []
    f.append(lms[tips[0]].x < lms[pips[0]].x if is_right else lms[tips[0]].x > lms[pips[0]].x)
    for i in range(1, 5):
        f.append(lms[tips[i]].y < lms[pips[i]].y)
    return f 

def landmark_dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def classify(lms, is_right=True):
    t, i, m, r, p = fingers_state(lms, is_right)

    if landmark_dist(lms[4], lms[8]) < 0.06 and not m and not r and not p:
        return "PINCH"

    if landmark_dist(lms[4], lms[12]) < 0.05:
        return "HEART"

    if landmark_dist(lms[4], lms[8]) < 0.07 and m and r and p:
        return "OK"

    if i and m and r and p and not t:
        mid_tip  = lms[12]
        ring_tip = lms[16]
        if abs(mid_tip.x - ring_tip.x) > 0.06:
            return "SPOCK"

    if not t and not i and not m and not r and not p: return "FIST"
    if t and not i and not m and not r and not p:     return "THUMBS_UP"
    if t and not i and not m and not r and not p:
        if lms[4].y > lms[3].y:                      return "THUMBS_DOWN"
        return "THUMBS_UP"
    if not t and i and not m and not r and not p:     return "INDEX"
    if not t and not i and not m and not r and p:     return "PINKY_UP"
    if not t and i and m and not r and not p:         return "PEACE"
    if not t and i and m and r and not p:             return "THREE"
    if not t and i and m and r and p:                 return "FOUR"
    if t and i and m and r and p:                     return "OPEN"

    if not t and i and not m and not r and p:         return "ROCK"

    if t and i and not m and not r and not p:         return "GUN"

    if t and not i and not m and not r and p:         return "CALL_ME"

    if not t and not i and m and not r and not p:     return "MIDDLE"

    claw_count = 0
    for tip, pip in zip([8,12,16,20],[6,10,14,18]):
        diff = abs(lms[tip].y - lms[pip].y)
        if diff < 0.04: claw_count += 1
    if claw_count >= 3:                               return "CLAW"

    return "NONE"

def get_face_center(frame):
    """Simple face detect using Haar cascade. Returns (cx, cy) or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(80, 80))
    if len(faces):
        x, y, w, h = faces[0]
        return x + w // 2, y + h // 2
    return None

def get_hand_center(lms, fw, fh):
    xs = [l.x * fw for l in lms]
    ys = [l.y * fh for l in lms]
    return int(np.mean(xs)), int(np.mean(ys))

def apply_size(img, fw, fh, size_mode, custom_pct):
    """Return resized image according to size mode."""
    h, w = img.shape[:2]
    if size_mode == "fit":
        s = min(fw / w, fh / h)
        nw, nh = int(w * s), int(h * s)
    elif size_mode == "fill":
        s = max(fw / w, fh / h)
        nw, nh = int(w * s), int(h * s)
    elif size_mode == "stretch":
        nw, nh = fw, fh
    elif size_mode == "custom":
        pct = custom_pct / 100.0
        nw, nh = int(fw * pct), int(fh * pct)
 
        s = min(nw / w, nh / h)
        nw, nh = int(w * s), int(h * s)
    else:
        nw, nh = int(w * min(fw/w, fh/h)), int(h * min(fw/w, fh/h))
    return cv2.resize(img, (max(1,nw), max(1,nh)), interpolation=cv2.INTER_LANCZOS4)

def blend_at(frame, ov_img, cx, cy, alpha):
    """Blend ov_img centred at (cx, cy) onto frame."""
    fh, fw = frame.shape[:2]
    oh, ow = ov_img.shape[:2]
    x1 = cx - ow // 2
    y1 = cy - oh // 2
    x2, y2 = x1 + ow, y1 + oh

    sx1 = max(0, -x1);  sy1 = max(0, -y1)
    sx2 = ow - max(0, x2 - fw);  sy2 = oh - max(0, y2 - fh)
    dx1 = max(0, x1);  dy1 = max(0, y1)
    dx2 = min(fw, x2); dy2 = min(fh, y2)

    if sx2 <= sx1 or sy2 <= sy1 or dx2 <= dx1 or dy2 <= dy1:
        return frame  

    ov_crop = ov_img[sy1:sy2, sx1:sx2]
    roi     = frame[dy1:dy2, dx1:dx2]

    if ov_img.ndim == 3 and ov_img.shape[2] == 4:
        a = ov_crop[:, :, 3:4] / 255.0 * alpha
        blended = (ov_crop[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)
    else:
        blended = cv2.addWeighted(ov_crop, alpha, roi, 1 - alpha, 0)

    result = frame.copy()
    result[dy1:dy2, dx1:dx2] = blended
    return result

def place_overlay(frame, img, cfg, hand_lms_list):
    """Main placement dispatcher."""
    fh, fw = frame.shape[:2]
    mode     = cfg["overlay_mode"]
    alpha    = cfg["overlay_alpha"]
    size_m   = cfg["size_mode"]
    cust_pct = cfg["size_custom_pct"]

    if mode == "cover":
        ov = apply_size(img, fw, fh, "stretch", 100)
        return blend_at(frame, ov, fw//2, fh//2, alpha)

    ov = apply_size(img, fw, fh, size_m, cust_pct)
    oh, ow = ov.shape[:2]

    if mode == "center":
        return blend_at(frame, ov, fw//2, fh//2, alpha)

    if mode == "on_hand" and hand_lms_list:
        cx, cy = get_hand_center(hand_lms_list[0], fw, fh)
        return blend_at(frame, ov, cx, cy, alpha)

    if mode == "other_side" and hand_lms_list:
        cx, cy = get_hand_center(hand_lms_list[0], fw, fh)
        mirror_x = fw - cx
        return blend_at(frame, ov, mirror_x, cy, alpha)

    if mode == "near_face":
        face = get_face_center(frame)
        if face:
            fx, fy = face
            target_x = min(fw - ow//2, fx + ow//2 + 20)
            return blend_at(frame, ov, target_x, fy, alpha)
        else:
            return blend_at(frame, ov, fw//2, fh//2, alpha)

    return blend_at(frame, ov, fw//2, fh//2, alpha)

_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]
def draw_skeleton(frame, all_lms):
    h, w = frame.shape[:2]
    for lms in all_lms:
        pts = [(int(l.x * w), int(l.y * h)) for l in lms]
        for a, b in _CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 210, 110), 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 5, (255,255,255), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 5, (0,170,80), 1, cv2.LINE_AA)

_COLORS = {
    "FIST":(0,80,255),"INDEX":(0,200,100),"PEACE":(255,120,0),"THREE":(180,0,255),
    "FOUR":(255,0,150),"OPEN":(0,220,220),"THUMBS_UP":(50,255,50),
    "THUMBS_DOWN":(50,50,255),"PINCH":(255,200,0),"GUN":(200,50,50),
    "ROCK":(150,0,200),"SPOCK":(0,200,200),"OK":(0,180,255),
    "CALL_ME":(255,100,200),"MIDDLE":(0,50,255),"CLAW":(200,100,0),
    "HEART":(255,50,150),"NONE":(100,100,100),
}

def draw_hud(frame, gesture, hold_prog, img_name, img_count, vcam_on, mode_label):
    h, w = frame.shape[:2]
    col = _COLORS.get(gesture, (160,160,160))

    bar = frame.copy()
    cv2.rectangle(bar, (0,0),(w,52),(10,10,10),-1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, "GestureCamera v2.0", (14,34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2, cv2.LINE_AA)

    vcol = (0,255,80) if vcam_on else (80,80,80)
    cv2.putText(frame, ("VCAM ON" if vcam_on else "VCAM OFF"), (w-155,34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, vcol, 2, cv2.LINE_AA)

    if gesture != "NONE":
        bar2 = frame.copy()
        cv2.rectangle(bar2,(0,h-62),(w,h),(10,10,10),-1)
        cv2.addWeighted(bar2, 0.6, frame, 0.4, 0, frame)
        label = ALL_GESTURES.get(gesture, gesture)
        cv2.putText(frame, label, (14, h-36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Mode: {mode_label}", (14, h-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180,180,180), 1, cv2.LINE_AA)

    if hold_prog > 0:
        cv2.rectangle(frame, (0,h-4),(int(w*hold_prog),h), col, -1)

    if img_name:
        cv2.putText(frame, img_name, (14, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)

    # Settings hint
    cv2.putText(frame, "Press S = Settings  Q = Quit", (w-290, h-14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140,140,140), 1, cv2.LINE_AA)
    return frame

class SettingsWindow:
    def __init__(self, cfg, images, on_apply):
        self.cfg      = cfg
        self.images   = images   
        self.on_apply = on_apply
        self.root     = None

    def open(self):
        if self.root and self.root.winfo_exists():
            self.root.lift(); return

        self.root = tk.Tk()
        self.root.title("GestureCamera Settings")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TNotebook",        background="#1a1a2e", borderwidth=0)
        style.configure("TNotebook.Tab",    background="#16213e", foreground="#a0a0c0",
                        padding=[12,6], font=("Consolas",10,"bold"))
        style.map("TNotebook.Tab",          background=[("selected","#0f3460")],
                  foreground=[("selected","#e0e0ff")])
        style.configure("TFrame",           background="#1a1a2e")
        style.configure("TLabel",           background="#1a1a2e", foreground="#c0c0e0",
                        font=("Consolas",9))
        style.configure("TButton",          background="#0f3460", foreground="#e0e0ff",
                        font=("Consolas",9,"bold"), padding=4)
        style.configure("TCombobox",        fieldbackground="#16213e", background="#16213e",
                        foreground="#e0e0ff", selectbackground="#0f3460")
        style.configure("TCheckbutton",     background="#1a1a2e", foreground="#c0c0e0",
                        font=("Consolas",9))
        style.configure("TScale",           background="#1a1a2e", troughcolor="#16213e")
        style.configure("TLabelframe",      background="#1a1a2e", foreground="#5588cc",
                        font=("Consolas",9,"bold"))
        style.configure("TLabelframe.Label",background="#1a1a2e", foreground="#5588cc")

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=10)

        self._build_camera_tab(nb)
        self._build_overlay_tab(nb)
        self._build_gestures_tab(nb)
        self._build_mappings_tab(nb)

        btn_frame = tk.Frame(self.root, bg="#1a1a2e")
        btn_frame.pack(fill="x", padx=10, pady=(0,10))
        ttk.Button(btn_frame, text="✓  Apply & Close", command=self._apply).pack(side="right", padx=4)
        ttk.Button(btn_frame, text="✗  Cancel",        command=self.root.destroy).pack(side="right", padx=4)

        self.root.mainloop()

    def _build_camera_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="  Camera  ")
        pad = dict(padx=10, pady=5, sticky="w")

        ttk.Label(f, text="Camera Device:").grid(row=0, column=0, **pad)
        self._cam_var = tk.IntVar(value=self.cfg["camera_index"])
        cam_frame = ttk.Frame(f); cam_frame.grid(row=0, column=1, **pad)
        ttk.Entry(cam_frame, textvariable=self._cam_var, width=5).pack(side="left")
        ttk.Button(cam_frame, text="Scan", command=self._scan_cameras).pack(side="left", padx=5)

        self._cam_list_label = ttk.Label(f, text="", foreground="#88aaff")
        self._cam_list_label.grid(row=1, column=0, columnspan=3, padx=10, pady=2, sticky="w")

        ttk.Label(f, text="Resolution:").grid(row=2, column=0, **pad)
        res_opts = ["640x360","640x480","1280x720","1920x1080","2560x1440"]
        cur_res  = f"{self.cfg['frame_width']}x{self.cfg['frame_height']}"
        self._res_var = tk.StringVar(value=cur_res if cur_res in res_opts else "1280x720")
        ttk.Combobox(f, textvariable=self._res_var, values=res_opts, width=14, state="readonly"
                     ).grid(row=2, column=1, **pad)

        ttk.Label(f, text="FPS:").grid(row=3, column=0, **pad)
        self._fps_var = tk.IntVar(value=self.cfg["fps"])
        ttk.Combobox(f, textvariable=self._fps_var, values=[15,24,30,60], width=6, state="readonly"
                     ).grid(row=3, column=1, **pad)

        sep = ttk.Separator(f, orient="horizontal")
        sep.grid(row=4, column=0, columnspan=3, sticky="ew", padx=10, pady=8)
        ttk.Label(f, text="Flip / Mirror:", font=("Consolas",9,"bold")).grid(row=5,column=0,**pad)

        self._flip_h = tk.BooleanVar(value=self.cfg["flip_h"])
        self._flip_v = tk.BooleanVar(value=self.cfg["flip_v"])
        ttk.Checkbutton(f, text="Horizontal Mirror (selfie mode)", variable=self._flip_h
                        ).grid(row=6, column=0, columnspan=2, **pad)
        ttk.Checkbutton(f, text="Vertical Flip (upside-down fix)", variable=self._flip_v
                        ).grid(row=7, column=0, columnspan=2, **pad)

        sep2 = ttk.Separator(f, orient="horizontal")
        sep2.grid(row=8, column=0, columnspan=3, sticky="ew", padx=10, pady=8)
        self._show_skel = tk.BooleanVar(value=self.cfg["show_skeleton"])
        self._show_hud  = tk.BooleanVar(value=self.cfg["show_hud"])
        ttk.Checkbutton(f, text="Show hand skeleton", variable=self._show_skel
                        ).grid(row=9, column=0, columnspan=2, **pad)
        ttk.Checkbutton(f, text="Show HUD (gesture label + status bar)", variable=self._show_hud
                        ).grid(row=10, column=0, columnspan=2, **pad)

        sep3 = ttk.Separator(f, orient="horizontal")
        sep3.grid(row=11,column=0,columnspan=3,sticky="ew",padx=10,pady=8)
        self._vcam_en = tk.BooleanVar(value=self.cfg["vcam_enabled"])
        vcam_state = "normal" if VIRTUAL_CAM else "disabled"
        ttk.Checkbutton(f, text="Enable Virtual Camera output (Discord / Zoom / OBS)",
                        variable=self._vcam_en, state=vcam_state
                        ).grid(row=12, column=0, columnspan=2, **pad)
        if not VIRTUAL_CAM:
            ttk.Label(f, text="⚠ pyvirtualcam not installed", foreground="#ff8844"
                      ).grid(row=13, column=0, columnspan=2, padx=10, pady=2, sticky="w")

    def _scan_cameras(self):
        found = []
        for i in range(8):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append(str(i))
                cap.release()
        if found:
            self._cam_list_label.config(text=f"Available cameras: {', '.join(found)}")
        else:
            self._cam_list_label.config(text="No cameras found!")

    def _build_overlay_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="  Overlay  ")
        pad = dict(padx=10, pady=6, sticky="w")

        ttk.Label(f, text="Placement Mode:", font=("Consolas",9,"bold")).grid(row=0,column=0,**pad)
        modes = [
            ("Center of frame",                "center"),
            ("Cover whole camera (flashbang)", "cover"),
            ("On top of hand",                 "on_hand"),
            ("Opposite side of hand",          "other_side"),
            ("Next to face",                   "near_face"),
        ]
        self._mode_var = tk.StringVar(value=self.cfg["overlay_mode"])
        for idx, (label, val) in enumerate(modes):
            ttk.Radiobutton(f, text=label, variable=self._mode_var, value=val
                            ).grid(row=idx+1, column=0, columnspan=2, padx=20, pady=2, sticky="w")

        sep = ttk.Separator(f, orient="horizontal")
        sep.grid(row=6, column=0, columnspan=3, sticky="ew", padx=10, pady=10)

        ttk.Label(f, text="Image Sizing:", font=("Consolas",9,"bold")).grid(row=7,column=0,**pad)
        size_modes = [
            ("Fit (preserve aspect, no crop)",  "fit"),
            ("Fill (zoom in, may crop)",         "fill"),
            ("Stretch (distorts to fill frame)", "stretch"),
            ("Custom %",                         "custom"),
        ]
        self._size_var = tk.StringVar(value=self.cfg["size_mode"])
        for idx, (label, val) in enumerate(size_modes):
            ttk.Radiobutton(f, text=label, variable=self._size_var, value=val
                            ).grid(row=idx+8, column=0, columnspan=2, padx=20, pady=2, sticky="w")

        pct_frame = ttk.Frame(f); pct_frame.grid(row=12, column=0, columnspan=2, padx=20, pady=4, sticky="w")
        ttk.Label(pct_frame, text="Custom size:").pack(side="left")
        self._pct_var = tk.IntVar(value=self.cfg["size_custom_pct"])
        pct_slider = ttk.Scale(pct_frame, from_=10, to=200, variable=self._pct_var,
                                orient="horizontal", length=180)
        pct_slider.pack(side="left", padx=6)
        self._pct_label = ttk.Label(pct_frame, text=f"{self._pct_var.get()}%", width=5)
        self._pct_label.pack(side="left")
        self._pct_var.trace_add("write", lambda *_: self._pct_label.config(
            text=f"{self._pct_var.get()}%"))

        sep2 = ttk.Separator(f, orient="horizontal")
        sep2.grid(row=13, column=0, columnspan=3, sticky="ew", padx=10, pady=10)

        op_row = ttk.Frame(f); op_row.grid(row=14, column=0, columnspan=2, padx=10, pady=4, sticky="w")
        ttk.Label(op_row, text="Opacity:").pack(side="left")
        self._alpha_var = tk.DoubleVar(value=self.cfg["overlay_alpha"])
        alpha_slider = ttk.Scale(op_row, from_=0.05, to=1.0, variable=self._alpha_var,
                                  orient="horizontal", length=180)
        alpha_slider.pack(side="left", padx=6)
        self._alpha_label = ttk.Label(op_row, text=f"{self._alpha_var.get():.0%}", width=6)
        self._alpha_label.pack(side="left")
        self._alpha_var.trace_add("write", lambda *_: self._alpha_label.config(
            text=f"{self._alpha_var.get():.0%}"))

        hold_row = ttk.Frame(f); hold_row.grid(row=15, column=0, columnspan=2, padx=10, pady=4, sticky="w")
        ttk.Label(hold_row, text="Gesture hold time:").pack(side="left")
        self._hold_var = tk.DoubleVar(value=self.cfg["gesture_hold"])
        hold_slider = ttk.Scale(hold_row, from_=0.1, to=2.0, variable=self._hold_var,
                                 orient="horizontal", length=160)
        hold_slider.pack(side="left", padx=6)
        self._hold_label = ttk.Label(hold_row, text=f"{self._hold_var.get():.1f}s", width=6)
        self._hold_label.pack(side="left")
        self._hold_var.trace_add("write", lambda *_: self._hold_label.config(
            text=f"{self._hold_var.get():.1f}s"))

    def _build_gestures_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="  Gestures  ")

        ttk.Label(f, text="All detected gestures:", font=("Consolas",10,"bold")
                  ).grid(row=0, column=0, columnspan=2, padx=10, pady=(10,4), sticky="w")
        ttk.Label(f, text="(System gesture OPEN HAND always hides overlay)",
                  foreground="#ff9944"
                  ).grid(row=1, column=0, columnspan=2, padx=10, pady=2, sticky="w")

        ttk.Separator(f, orient="horizontal").grid(row=2,column=0,columnspan=3,sticky="ew",padx=10,pady=6)

        for idx, (key, label) in enumerate(ALL_GESTURES.items()):
            is_system = key in SYSTEM_GESTURES
            color = "#ff9944" if is_system else "#88ccff"
            suffix = "  [system]" if is_system else ""
            ttk.Label(f, text=f"{label}{suffix}", foreground=color
                      ).grid(row=idx+3, column=0, padx=20, pady=2, sticky="w")

    def _build_mappings_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="  Mappings  ")

        ttk.Label(f, text="Assign each gesture to an image (or None to hide):",
                  font=("Consolas",9,"bold")
                  ).grid(row=0, column=0, columnspan=3, padx=10, pady=(10,4), sticky="w")
        ttk.Label(f, text="Multiple gestures can share the same image. One gesture = one image only.",
                  foreground="#88ccff"
                  ).grid(row=1, column=0, columnspan=3, padx=10, pady=2, sticky="w")

        ttk.Separator(f, orient="horizontal").grid(row=2,column=0,columnspan=4,sticky="ew",padx=10,pady=6)

        image_options = ["— None (hide) —"] + sorted(self.images.keys())
        self._map_vars = {}

        canvas = tk.Canvas(f, bg="#1a1a2e", highlightthickness=0, width=560, height=340)
        scroll = ttk.Scrollbar(f, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.grid(row=3, column=0, columnspan=3, padx=10, pady=4, sticky="nsew")
        scroll.grid(row=3, column=3, sticky="ns", pady=4)
        f.grid_rowconfigure(3, weight=1)

        inner = ttk.Frame(canvas)
        inner_id = canvas.create_window((0,0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        for row_idx, (key, label) in enumerate(ALL_GESTURES.items()):
            if key in SYSTEM_GESTURES:
                continue
            cur_img = self.cfg["gesture_map"].get(key, "")
            cur_val = cur_img if cur_img in self.images else "— None (hide) —"
            var = tk.StringVar(value=cur_val)
            self._map_vars[key] = var

            color = "#c0c0e0"
            tk.Label(inner, text=label, bg="#1a1a2e", fg=color,
                     font=("Consolas",9), width=30, anchor="w"
                     ).grid(row=row_idx, column=0, padx=(10,4), pady=3, sticky="w")

            cb = ttk.Combobox(inner, textvariable=var, values=image_options,
                               width=28, state="readonly")
            cb.grid(row=row_idx, column=1, padx=4, pady=3, sticky="w")

  
        ttk.Button(f, text="↺  Refresh image list",
                   command=lambda: self._refresh_mappings(image_options, inner)
                   ).grid(row=4, column=0, padx=10, pady=6, sticky="w")

    def _refresh_mappings(self, old_opts, inner):
        new_images = load_images(IMAGES_FOLDER)
        self.images.clear(); self.images.update(new_images)
        messagebox.showinfo("Refreshed",
                            f"Found {len(new_images)} image(s).\nClose and reopen Mappings tab to see new list.",
                            parent=self.root)

    def _apply(self):

        self.cfg["camera_index"] = self._cam_var.get()
        w_str, h_str = self._res_var.get().split("x")
        self.cfg["frame_width"]  = int(w_str)
        self.cfg["frame_height"] = int(h_str)
        self.cfg["fps"]          = int(self._fps_var.get())
        self.cfg["flip_h"]       = self._flip_h.get()
        self.cfg["flip_v"]       = self._flip_v.get()
        self.cfg["show_skeleton"]= self._show_skel.get()
        self.cfg["show_hud"]     = self._show_hud.get()
        self.cfg["vcam_enabled"] = self._vcam_en.get()

        self.cfg["overlay_mode"]    = self._mode_var.get()
        self.cfg["size_mode"]       = self._size_var.get()
        self.cfg["size_custom_pct"] = self._pct_var.get()
        self.cfg["overlay_alpha"]   = round(self._alpha_var.get(), 2)
        self.cfg["gesture_hold"]    = round(self._hold_var.get(), 2)

        gmap = {}
        for key, var in self._map_vars.items():
            val = var.get()
            if val != "— None (hide) —":
                gmap[key] = val
        self.cfg["gesture_map"] = gmap

        save_config(self.cfg)
        self.on_apply()
        if self.root:
            self.root.destroy()

def build_detector(cfg):
    if USE_TASKS_API:
        ensure_model()
        opts = _HandLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=_RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        return _HandLandmarker.create_from_options(opts)
    else:
        return _mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.7, min_tracking_confidence=0.6,
        )

def run_camera(cfg, images):
    """Main camera loop. Returns True if restart needed, False to quit."""

    detector = build_detector(cfg)
    cap = cv2.VideoCapture(cfg["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["frame_height"])
    cap.set(cv2.CAP_PROP_FPS,          cfg["fps"])

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {cfg['camera_index']}")
        return False

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    current_image_name  = None
    gesture_hold_start  = None
    last_stable         = "NONE"
    frame_ts_ms         = 0
    restart_flag        = threading.Event()
    settings_open       = False

    def open_settings():
        nonlocal settings_open
        if settings_open: return
        settings_open = True
        def _run():
            sw = SettingsWindow(cfg, images, lambda: restart_flag.set())
            sw.open()
            nonlocal settings_open
            settings_open = False
        t = threading.Thread(target=_run, daemon=True)
        t.start()

    MODE_LABELS = {
        "center":     "Center",
        "cover":      "Cover (flashbang)",
        "on_hand":    "On hand",
        "other_side": "Opposite side",
        "near_face":  "Near face",
    }

    def run_loop(vcam=None):
        nonlocal current_image_name, gesture_hold_start, last_stable, frame_ts_ms

        gesture_buf = deque(maxlen=5) 

        while not restart_flag.is_set():
            ret, frame = cap.read()
            if not ret: break

            if cfg["flip_h"]: frame = cv2.flip(frame, 1)
            if cfg["flip_v"]: frame = cv2.flip(frame, 0)

            fh, fw = frame.shape[:2]
            detected = "NONE"
            all_lms  = []
            handedness_list = []

            if USE_TASKS_API:
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_ts_ms += max(1, int(1000 / cfg["fps"]))
                result = detector.detect_for_video(mp_img, frame_ts_ms)
                if result.hand_landmarks:
                    for lm, info in zip(result.hand_landmarks, result.handedness):
                        all_lms.append(lm)
                        handedness_list.append(info[0].display_name)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = detector.process(rgb)
                if res.multi_hand_landmarks:
                    for lm, info in zip(res.multi_hand_landmarks, res.multi_handedness):
                        all_lms.append(lm.landmark)
                        handedness_list.append(info.classification[0].label)
                        if cfg["show_skeleton"]:
                            _mp_drawing.draw_landmarks(
                                frame, lm, _mp_hands.HAND_CONNECTIONS,
                                _mp_styles.get_default_hand_landmarks_style(),
                                _mp_styles.get_default_hand_connections_style(),
                            )

            if USE_TASKS_API and cfg["show_skeleton"] and all_lms:
                draw_skeleton(frame, all_lms)

            if all_lms:
                is_right = (handedness_list[0] == "Right")
                detected = classify(all_lms[0], is_right)

            gesture_buf.append(detected)
            stable = max(set(gesture_buf), key=list(gesture_buf).count)

            now = time.time()
            hold_prog = 0.0

            if stable == last_stable and stable != "NONE":
                if gesture_hold_start is None:
                    gesture_hold_start = now
                elapsed = now - gesture_hold_start
                hold_prog = min(elapsed / cfg["gesture_hold"], 1.0)

                if elapsed >= cfg["gesture_hold"]:
                    if stable == "OPEN":
                        current_image_name = None
                    elif stable in cfg["gesture_map"]:
                        mapped = cfg["gesture_map"][stable]
                        if mapped in images:
                            current_image_name = mapped
                        else:
                            current_image_name = None
                    gesture_hold_start = now
            else:
                last_stable        = stable
                gesture_hold_start = None

            if current_image_name and current_image_name in images:
                frame = place_overlay(frame, images[current_image_name], cfg, all_lms)

            if cfg["show_hud"]:
                frame = draw_hud(
                    frame, stable, hold_prog,
                    current_image_name or "",
                    len(images), vcam is not None,
                    MODE_LABELS.get(cfg["overlay_mode"], cfg["overlay_mode"])
                )

            if vcam is not None:
                vcam.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                vcam.sleep_until_next_frame()

            cv2.imshow("GestureCamera v2.0  |  S=Settings  Q=Quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                restart_flag.set()  
                break
            if key == ord("s"):
                open_settings()

    use_vcam = cfg["vcam_enabled"] and VIRTUAL_CAM
    if use_vcam:
        try:
            with pyvirtualcam.Camera(
                width=actual_w, height=actual_h, fps=cfg["fps"],
                fmt=pyvirtualcam.PixelFormat.RGB, print_fps=False,
            ) as vcam:
                print(f"[INFO] Virtual camera: {vcam.device}")
                run_loop(vcam)
        except Exception as e:
            print(f"[WARN] Virtual camera failed: {e}")
            run_loop(None)
    else:
        run_loop(None)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    was_restart = restart_flag.is_set() and not (
        cv2.getWindowProperty("GestureCamera v2.0  |  S=Settings  Q=Quit",
                               cv2.WND_PROP_VISIBLE) < 1
    )
    return restart_flag.is_set()

def main():
    print("\n+==========================================+")
    print("|       GestureCamera  v2.0                |")
    print("|  Full settings UI + 15 gestures + VCAM  |")
    print("+==========================================+\n")

    cfg    = load_config()
    images = load_images(IMAGES_FOLDER)
    print(f"[INFO] Loaded {len(images)} image(s) from {IMAGES_FOLDER}")
    if not images:
        print("[WARN] No images found. Add .jpg/.png to images/ folder.\n")

    first_launch = not CONFIG_PATH.exists() or not cfg.get("gesture_map")
    if first_launch:
        print("[INFO] First launch — opening settings so you can map gestures.")
        sw = SettingsWindow(cfg, images, lambda: None)
        sw.open()
        cfg    = load_config()
        images = load_images(IMAGES_FOLDER)

    while True:
        should_restart = run_camera(cfg, images)
        if not should_restart:
            break
        cfg    = load_config()
        images = load_images(IMAGES_FOLDER)
        print("\n[INFO] Restarting with new settings...\n")

    print("\n[INFO] GestureCamera closed. Bye!")

if __name__ == "__main__":
    main()
