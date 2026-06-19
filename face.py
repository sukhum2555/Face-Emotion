"""
Face Emotion & Age Detector
────────────────────────────────────────────────────
Requirements:  pip install opencv-python deepface tf-keras Pillow

Controls:  Q / ESC = Quit
"""

# ─── Suppress TensorFlow / DeepFace noise (must be BEFORE any imports) ────────
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["ABSL_MIN_LOG_LEVEL"]    = "3"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("deepface").setLevel(logging.ERROR)
# ──────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
import threading
import time

from PIL import Image, ImageDraw, ImageFont
from deepface import DeepFace

# ─── Config ───────────────────────────────────────────────────────────────────
ANALYSIS_INTERVAL = 1.5   # seconds between analyses
WEBCAM_INDEX      = 0
SHOW_CONFIDENCE   = True

# Font: tries common system paths, falls back to PIL default
_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",        # Windows
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",   # Linux
    "/Library/Fonts/Arial.ttf",            # macOS
    "/System/Library/Fonts/Helvetica.ttc",
]

# ─── Emotion map ──────────────────────────────────────────────────────────────
EMOTION_MAP = {
    "happy":    {"label": "Happy",    "color": (0,   210,  90)},
    "sad":      {"label": "Sad",      "color": (200,  90,  50)},
    "angry":    {"label": "Angry",    "color": ( 30,  30, 230)},
    "fear":     {"label": "Fear",     "color": (120,   0, 200)},
    "surprise": {"label": "Surprise", "color": (  0, 180, 255)},
    "disgust":  {"label": "Disgust",  "color": (  0, 150,  60)},
    "neutral":  {"label": "Neutral",  "color": (160, 160, 160)},
}

GENDER_MAP = {"Man": "Male", "Woman": "Female"}

# ─── Font loader ──────────────────────────────────────────────────────────────
_fonts: dict = {}
_font_path: str = ""

def _resolve_font() -> str:
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return ""   # Pillow will use its built-in bitmap font as fallback

def get_font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _fonts:
        global _font_path
        if not _font_path:
            _font_path = _resolve_font()
        if _font_path:
            _fonts[size] = ImageFont.truetype(_font_path, size)
        else:
            _fonts[size] = ImageFont.load_default()
    return _fonts[size]

# ─── Text rendering (Pillow → OpenCV) ─────────────────────────────────────────
def put_text(frame, text: str, pos, size=18, color=(220, 220, 220), bold=False):
    font = get_font(size + (2 if bold else 0))
    pil  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((pos[0]+1, pos[1]+1), text, font=font, fill=(10, 10, 10))       # shadow
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def text_width(text: str, size=18) -> int:
    bbox = get_font(size).getbbox(text)
    return bbox[2] - bbox[0]

# ─── Drawing helpers ──────────────────────────────────────────────────────────
def draw_rounded_rect(img, pt1, pt2, color, thickness=2, r=12):
    x1, y1 = pt1;  x2, y2 = pt2
    cv2.line(img,  (x1+r, y1), (x2-r, y1), color, thickness)
    cv2.line(img,  (x1+r, y2), (x2-r, y2), color, thickness)
    cv2.line(img,  (x1, y1+r), (x1, y2-r), color, thickness)
    cv2.line(img,  (x2, y1+r), (x2, y2-r), color, thickness)
    cv2.ellipse(img, (x1+r, y1+r), (r,r), 180,  0, 90, color, thickness)
    cv2.ellipse(img, (x2-r, y1+r), (r,r), 270,  0, 90, color, thickness)
    cv2.ellipse(img, (x1+r, y2-r), (r,r),  90,  0, 90, color, thickness)
    cv2.ellipse(img, (x2-r, y2-r), (r,r),   0,  0, 90, color, thickness)

# ─── Side panel ───────────────────────────────────────────────────────────────
PANEL_W = 270

def draw_panel(frame, results, fps, analyzing):
    h, w = frame.shape[:2]
    px   = w - PANEL_W - 8

    overlay = frame.copy()
    cv2.rectangle(overlay, (px - 8, 8), (w - 4, h - 8), (18, 18, 26), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    put_text(frame, "EMOTION DETECTOR", (px, 14), size=15, color=(100, 200, 255))
    cv2.line(frame, (px - 4, 40), (w - 8, 40), (55, 55, 75), 1)

    y = 52
    if results:
        for i, face in enumerate(results):
            emo    = face.get("dominant_emotion", "neutral")
            age    = face.get("age", "?")
            gender = face.get("dominant_gender", "?")
            emos   = face.get("emotion", {})

            info      = EMOTION_MAP.get(emo, EMOTION_MAP["neutral"])
            col       = info["color"]
            emo_label = info["label"]
            gen_label = GENDER_MAP.get(gender, gender)

            if len(results) > 1:
                put_text(frame, f"Face #{i+1}", (px, y), size=13, color=(140, 140, 170))
                y += 22

            put_text(frame, f"Age: {age}    {gen_label}", (px, y), size=15, color=(210, 210, 210))
            y += 26

            put_text(frame, emo_label, (px, y), size=22, color=col, bold=True)
            y += 34

            if SHOW_CONFIDENCE and emos:
                bar_area = PANEL_W - 85
                top5 = sorted(emos.items(), key=lambda x: x[1], reverse=True)[:5]
                for ek, score in top5:
                    ei   = EMOTION_MAP.get(ek, {"label": ek, "color": (100, 100, 100)})
                    elbl = ei["label"][:7]
                    bcol = ei["color"] if ek == emo else (55, 55, 72)
                    blen = int((score / 100) * bar_area)
                    put_text(frame, elbl, (px, y - 2), size=12, color=(170, 170, 195))
                    bx = px + 75
                    cv2.rectangle(frame, (bx, y - 11), (bx + blen, y - 3), bcol, -1)
                    put_text(frame, f"{score:.0f}%", (bx + blen + 4, y - 3), size=11, color=(140, 140, 165))
                    y += 17

            y += 10
            cv2.line(frame, (px - 4, y), (w - 8, y), (45, 45, 62), 1)
            y += 12
    else:
        put_text(frame, "No face detected", (px, y), size=15, color=(100, 100, 130))

    put_text(frame, "Q = Quit", (px, h - 42), size=12, color=(90, 90, 120))
    status_txt = "Analyzing..." if analyzing else f"FPS: {fps:.1f}"
    status_col = (80, 160, 255) if analyzing else (70, 200, 110)
    put_text(frame, status_txt, (px, h - 22), size=13, color=status_col)


def draw_face_box(frame, region, emotion, idx):
    info  = EMOTION_MAP.get(emotion, EMOTION_MAP["neutral"])
    col   = info["color"]
    label = info["label"]
    x, y, bw, bh = region.get("x", 0), region.get("y", 0), region.get("w", 50), region.get("h", 50)

    draw_rounded_rect(frame, (x, y), (x + bw, y + bh), col, 2, r=12)

    tag = f"#{idx+1} {label}"
    tw  = text_width(tag, 15) + 10
    cv2.rectangle(frame, (x, y - 26), (x + tw, y), col, -1)
    put_text(frame, tag, (x + 4, y - 25), size=14, color=(10, 10, 10))

# ─── Async analyser ───────────────────────────────────────────────────────────
class FaceAnalyzer:
    def __init__(self):
        self.results   = []
        self.analyzing = False
        self._lock     = threading.Lock()

    def analyze(self, frame):
        if self.analyzing: return
        threading.Thread(target=self._run, args=(frame.copy(),), daemon=True).start()

    def _run(self, frame):
        self.analyzing = True
        try:
            raw = DeepFace.analyze(frame, actions=["emotion", "age", "gender"],
                                   enforce_detection=False,
                                   detector_backend="opencv", silent=True)
            with self._lock:
                self.results = raw if isinstance(raw, list) else [raw]
        except Exception:
            with self._lock:
                self.results = []
        finally:
            self.analyzing = False

    def get_results(self):
        with self._lock:
            return list(self.results)

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    get_font(12)   # warm-up font cache

    print("Opening camera...")
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print(f"Cannot open camera (index {WEBCAM_INDEX}). Try changing WEBCAM_INDEX.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    analyzer = FaceAnalyzer()
    last_ana = 0.0
    fps_t    = time.time()
    fps_cnt  = 0
    fps      = 0.0

    print("Camera ready.  Q = Quit")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        fps_cnt += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps = fps_cnt / (now - fps_t)
            fps_cnt = 0;  fps_t = now

        if now - last_ana >= ANALYSIS_INTERVAL:
            analyzer.analyze(frame)
            last_ana = now

        results = analyzer.get_results()
        for i, face in enumerate(results):
            region = face.get("region", {})
            emo    = face.get("dominant_emotion", "neutral")
            if region:
                draw_face_box(frame, region, emo, i)

        draw_panel(frame, results, fps, analyzer.analyzing)

        cv2.imshow("Face Emotion & Age Detector  |  Q = Quit", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Goodbye!")

if __name__ == "__main__":
    main()