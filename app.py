import base64
import math
import os
import random
import threading
import time
import traceback
from collections import deque

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fruit Ninja",
    page_icon="🍉",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)       # so relative image / model paths always work
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
BEST_SCORE_FILE = os.path.join(BASE_DIR, "best_score.txt")

# Game canvas size (the webcam frame is resized to this)
WIDTH = 960
HEIGHT = 540

START_LIVES = 3          # the screenshot shows 3 hearts (notebook used 5)
SPRITE_SIZE = 80
BOMB_SIZE = 70
FRUIT_RADIUS = 40
BOMB_RADIUS = 32
COMBO_WINDOW = 1.0       # seconds in which slices count as a combo

FRUIT_FILES = {
    "Apple": "apple.webp",
    "Mango": "mango.webp",
    "Watermelon": "watermelon.webp",
    "Orange": "orange.webp",
    "Banana": "banana.webp",
    "Kiwi": "kiwi.webp",
    "Coconut": "coconut.webp",
    "Grape": "grape.webp",
    "Avocado": "avacado.webp",       # spelled like in your project
    "Muskmelon": "muskmelon.webp",
    "Papaya": "papaya.webp",
    "Pineapple": "pineapple.webp",
    "Pomegranate": "pomegranate.webp",
    "Strawberry": "strawberry.webp",
}

# BGR colours (used for particles and as fallback when an image is missing)
FRUIT_COLORS = {
    "Apple": (0, 0, 255),
    "Mango": (0, 165, 255),
    "Watermelon": (0, 200, 0),
    "Orange": (0, 140, 255),
    "Banana": (0, 255, 255),
    "Kiwi": (0, 200, 100),
    "Coconut": (150, 150, 150),
    "Grape": (180, 0, 180),
    "Avocado": (0, 128, 0),
    "Muskmelon": (100, 200, 255),
    "Papaya": (0, 100, 255),
    "Pineapple": (0, 220, 220),
    "Pomegranate": (0, 0, 180),
    "Strawberry": (0, 0, 255),
}

DIFFICULTY = {
    #           fruit interval, bomb interval
    "Easy":   (1.10, 4.5),
    "Normal": (0.80, 3.0),
    "Hard":   (0.55, 2.0),
}


# =========================================================
# BACKGROUND IMAGE LOADER & CUSTOM CSS (BROWN THEME)
# =========================================================

def set_bg_image(image_file):
    try:
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        ext = os.path.splitext(image_file)[1].lstrip(".").lower() or "png"
        bg_css = f'url("data:image/{ext};base64,{encoded}")'
        bg_layer = f"linear-gradient(rgba(30, 18, 8, 0.80), rgba(30, 18, 8, 0.90)), {bg_css}"
    except Exception:
        bg_layer = "linear-gradient(160deg, #2a170a, #1a0f06)"

    css = f"""
    <style>
        .stApp {{
            background: {bg_layer};
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        header[data-testid="stHeader"] {{ background-color: rgba(0,0,0,0); }}
        [data-testid="stToolbar"] {{ display: none; }}

        .block-container {{ max-width: 860px; padding-top: 1.2rem; }}

        .topbar {{
            background: #6b3d0f;
            padding: 14px 20px;
            border-radius: 10px;
            border: 1px solid rgba(255, 200, 120, 0.25);
            margin-bottom: 14px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.4);
        }}
        .topbar-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .brand {{ font-size: 17px; font-weight: 800; color: #fff; letter-spacing: .5px; }}
        .tagline {{ font-size: 11px; color: #f5d9a8; margin-top: 6px; letter-spacing: .4px; }}

        .badge {{
            font-size: 11px; font-weight: 700;
            padding: 3px 10px; border-radius: 6px;
            letter-spacing: .5px;
        }}
        .badge-ready {{ background: rgba(22,163,74,.25); color: #4ade80 !important; }}
        .badge-playing {{ background: rgba(234,179,8,.25); color: #facc15 !important; }}
        .badge-over {{ background: rgba(220,38,38,.30); color: #f87171 !important; }}

        .panel {{
            background: #4a2c14;
            padding: 14px 16px;
            border-radius: 12px;
            border: 1px solid rgba(255, 200, 120, 0.18);
            box-shadow: 0 6px 24px rgba(0,0,0,0.4);
            margin-bottom: 12px;
            color: #ffffff;
        }}
        .panel-title {{
            color: #f5a623;
            font-size: 16px;
            font-weight: 800;
            text-align: center;
            margin-bottom: 10px;
        }}
        .stat-label {{ color: #f5d9a8; font-size: 10px; letter-spacing: .6px; }}
        .stat-score {{ color: #f5a623; font-size: 26px; font-weight: 800; letter-spacing: 1px; }}
        .stat-hearts {{ font-size: 22px; letter-spacing: 6px; }}

        .ctrl-row {{
            display: flex; justify-content: space-between;
            font-size: 12px; color: #f5d9a8;
            padding: 8px 0;
        }}
        .ctrl-row b {{ color: #f5a623; }}

        .small-note {{ color: #f5d9a8; font-size: 11px; text-align: center; margin-top: 6px; }}

        p, label, span, .streamlit-expanderHeader {{ color: #ffffff !important; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# Page background image (background.png next to app.py; optional)
set_bg_image("background.jpg")


# =========================================================
# SHARED STATE BETWEEN STREAMLIT AND CAMERA THREAD
# =========================================================

def load_best_score():
    try:
        with open(BEST_SCORE_FILE) as f:
            return int(f.read().strip())
    except Exception:
        return 0


def save_best_score(value):
    try:
        with open(BEST_SCORE_FILE, "w") as f:
            f.write(str(int(value)))
    except Exception:
        pass


if "game_shared" not in st.session_state:
    st.session_state.game_shared = {
        "lock": threading.Lock(),
        "score": 0,
        "lives": START_LIVES,
        "combo": 0,
        "best_score": load_best_score(),
        "state": "ready",        # ready | playing | over
        "hand_detected": False,
        "restart": False,
        "difficulty": "Normal",
        "camera_opacity": 0.0,   # 0 = wood background only
        "processor_running": False,
        "processor_error": "",
    }

shared = st.session_state.game_shared


# =========================================================
# ASSET LOADING (fruit / bomb images with graceful fallback)
# =========================================================

def load_sprite(path, size):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    img = cv2.resize(img, (size, size))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        alpha = np.full(img.shape[:2] + (1,), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)
    return img


@st.cache_resource
def load_assets():
    fruits = {name: load_sprite(file, SPRITE_SIZE) for name, file in FRUIT_FILES.items()}
    bomb = load_sprite("bomb.webp", BOMB_SIZE)
    return fruits, bomb


FRUIT_IMAGES, BOMB_IMAGE = load_assets()


def make_background():
    """Game-area background: uses your image file, else draws a wood texture."""
    for name in ("background.jpg", "game_bg.png", "game_bg.jpg", "background.png", "background.jpeg"):
        path = os.path.join(BASE_DIR, name)
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                # resize to cover the canvas, then centre-crop (keeps the aspect ratio)
                h, w = img.shape[:2]
                scale = max(WIDTH / w, HEIGHT / h)
                img = cv2.resize(img, (int(w * scale) + 1, int(h * scale) + 1))
                y0 = (img.shape[0] - HEIGHT) // 2
                x0 = (img.shape[1] - WIDTH) // 2
                return img[y0:y0 + HEIGHT, x0:x0 + WIDTH].copy()

    bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    rng = np.random.default_rng(7)
    plank_w = WIDTH // 6
    for i in range(6):
        base = np.array([30 + rng.integers(0, 15), 55 + rng.integers(0, 20), 95 + rng.integers(0, 25)])
        bg[:, i * plank_w:(i + 1) * plank_w] = base
        cv2.line(bg, (i * plank_w, 0), (i * plank_w, HEIGHT), (15, 28, 50), 3)
    noise = rng.integers(-12, 12, size=(HEIGHT, WIDTH, 1))
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


BACKGROUND = make_background()


# =========================================================
# DRAWING HELPERS
# =========================================================

def overlay_sprite(canvas, sprite, cx, cy):
    """Alpha-blend a BGRA sprite centred at (cx, cy)."""
    sh, sw = sprite.shape[:2]
    x, y = int(cx - sw / 2), int(cy - sh / 2)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(WIDTH, x + sw), min(HEIGHT, y + sh)
    if x1 >= x2 or y1 >= y2:
        return
    part = sprite[y1 - y:y2 - y, x1 - x:x2 - x]
    alpha = part[:, :, 3:4] / 255.0
    region = canvas[y1:y2, x1:x2]
    canvas[y1:y2, x1:x2] = (alpha * part[:, :, :3] + (1 - alpha) * region).astype(np.uint8)


def point_segment_distance(px, py, ax, ay, bx, by):
    """Distance from point P to the line segment A-B (so fast swipes don't skip fruit)."""
    abx, aby = bx - ax, by - ay
    length_sq = abx * abx + aby * aby
    if length_sq == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / length_sq))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


# =========================================================
# GAME ENGINE (pure OpenCV / NumPy, no Streamlit inside)
# =========================================================

class FruitNinjaGame:
    def __init__(self):
        self.blade_trail = deque(maxlen=12)
        self.reset()

    def reset(self):
        self.score = 0
        self.lives = START_LIVES
        self.combo_display = 0
        self.state = "ready"
        self.fruits = []
        self.bombs = []
        self.particles = []
        self.blade_trail.clear()
        self.recent_slices = deque()
        self.last_fruit = time.time()
        self.last_bomb = time.time()
        self.flash = 0

    # ---------- spawning ----------
    def spawn_fruit(self):
        name = random.choice(list(FRUIT_FILES))
        x = random.randint(int(WIDTH * 0.12), int(WIDTH * 0.88))
        drift = (WIDTH / 2 - x) / WIDTH * 6          # drift toward the centre
        self.fruits.append({
            "name": name,
            "x": float(x),
            "y": float(HEIGHT + FRUIT_RADIUS),
            "vx": drift + random.uniform(-1.5, 1.5),
            "vy": -random.uniform(15.5, 19.5),
            "radius": FRUIT_RADIUS,
            "color": FRUIT_COLORS[name],
        })

    def spawn_bomb(self):
        x = random.randint(int(WIDTH * 0.15), int(WIDTH * 0.85))
        self.bombs.append({
            "x": float(x),
            "y": float(HEIGHT + BOMB_RADIUS),
            "vx": (WIDTH / 2 - x) / WIDTH * 5,
            "vy": -random.uniform(14.5, 18.0),
            "radius": BOMB_RADIUS,
        })

    def create_particles(self, x, y, color, count=14):
        for _ in range(count):
            self.particles.append({
                "x": x, "y": y,
                "vx": random.uniform(-6, 6),
                "vy": random.uniform(-8, 3),
                "color": color,
                "radius": random.randint(3, 6),
                "life": random.randint(18, 32),
            })

    # ---------- per-frame update ----------
    def step(self, finger, dt_scale, difficulty):
        """finger = (x, y) in canvas pixels or None. Returns nothing, mutates state."""
        fruit_gap, bomb_gap = DIFFICULTY.get(difficulty, DIFFICULTY["Normal"])
        now = time.time()

        if finger is not None:
            self.blade_trail.append(finger)
            if self.state == "ready":
                self.state = "playing"
                self.last_fruit = now
                self.last_bomb = now
        else:
            self.blade_trail.clear()

        if self.state == "playing":
            # spawn (speeds up slowly with score)
            speedup = min(0.45, self.score / 600.0)
            if now - self.last_fruit > fruit_gap * (1 - speedup):
                for _ in range(random.choice([1, 1, 2, 3])):
                    self.spawn_fruit()
                self.last_fruit = now
            if now - self.last_bomb > bomb_gap:
                self.spawn_bomb()
                self.last_bomb = now

        # physics (gravity arc)
        gravity = 0.42 * dt_scale
        for obj in self.fruits + self.bombs:
            obj["x"] += obj["vx"] * dt_scale
            obj["y"] += obj["vy"] * dt_scale
            obj["vy"] += gravity
        self.fruits = [f for f in self.fruits if not (f["y"] > HEIGHT + 80 and f["vy"] > 0)]
        self.bombs = [b for b in self.bombs if not (b["y"] > HEIGHT + 80 and b["vy"] > 0)]

        for p in self.particles:
            p["x"] += p["vx"] * dt_scale
            p["y"] += p["vy"] * dt_scale
            p["vy"] += 0.6 * dt_scale
            p["life"] -= 1
        self.particles = [p for p in self.particles if p["life"] > 0]

        if self.state == "playing":
            self.handle_slicing(now)

        if self.flash > 0:
            self.flash -= 1

        # combo shown = slices inside the last COMBO_WINDOW seconds
        while self.recent_slices and now - self.recent_slices[0] > COMBO_WINDOW:
            self.recent_slices.popleft()
        self.combo_display = len(self.recent_slices)

    def handle_slicing(self, now):
        if len(self.blade_trail) < 2:
            return
        (ax, ay), (bx, by) = self.blade_trail[-2], self.blade_trail[-1]
        if math.hypot(bx - ax, by - ay) < 6:      # ignore a hand that is just hovering
            return

        for fruit in self.fruits[:]:
            if point_segment_distance(fruit["x"], fruit["y"], ax, ay, bx, by) < fruit["radius"]:
                self.score += 5
                self.recent_slices.append(now)
                if len(self.recent_slices) >= 3:      # combo bonus
                    self.score += len(self.recent_slices)
                self.create_particles(fruit["x"], fruit["y"], fruit["color"])
                self.fruits.remove(fruit)

        for bomb in self.bombs[:]:
            if point_segment_distance(bomb["x"], bomb["y"], ax, ay, bx, by) < bomb["radius"]:
                self.lives -= 1
                self.flash = 8
                self.create_particles(bomb["x"], bomb["y"], (0, 0, 255), 24)
                self.bombs.remove(bomb)
                if self.lives <= 0:
                    self.state = "over"

    # ---------- rendering ----------
    def render(self, camera_frame, camera_opacity):
        canvas = BACKGROUND.copy()
        if camera_frame is not None and camera_opacity > 0:
            canvas = cv2.addWeighted(canvas, 1 - camera_opacity, camera_frame, camera_opacity, 0)

        for fruit in self.fruits:
            sprite = FRUIT_IMAGES.get(fruit["name"])
            if sprite is not None:
                overlay_sprite(canvas, sprite, fruit["x"], fruit["y"])
            else:
                center = (int(fruit["x"]), int(fruit["y"]))
                cv2.circle(canvas, center, fruit["radius"], fruit["color"], -1)
                cv2.circle(canvas, center, fruit["radius"], (255, 255, 255), 2)

        for bomb in self.bombs:
            if BOMB_IMAGE is not None:
                overlay_sprite(canvas, BOMB_IMAGE, bomb["x"], bomb["y"])
            else:
                center = (int(bomb["x"]), int(bomb["y"]))
                cv2.circle(canvas, center, bomb["radius"], (255, 255, 255), -1)
                cv2.circle(canvas, center, bomb["radius"] - 4, (30, 30, 30), -1)

        for p in self.particles:
            cv2.circle(canvas, (int(p["x"]), int(p["y"])), p["radius"], p["color"], -1)

        # blade (fading, tapered)
        trail = list(self.blade_trail)
        for i in range(1, len(trail)):
            thickness = max(1, int(2 + 9 * i / len(trail)))
            cv2.line(canvas, trail[i - 1], trail[i], (255, 230, 200), thickness + 4)
            cv2.line(canvas, trail[i - 1], trail[i], (255, 255, 255), thickness)
        if trail:
            cv2.circle(canvas, trail[-1], 8, (0, 255, 0), -1)

        if self.flash > 0:                        # red flash when a bomb is hit
            red = np.zeros_like(canvas)
            red[:] = (0, 0, 200)
            canvas = cv2.addWeighted(canvas, 0.7, red, 0.3, 0)

        if self.state == "ready":
            self.center_text(canvas, "SHOW YOUR HAND TO START", 0.95, (255, 255, 255))
        elif self.state == "over":
            self.center_text(canvas, "GAME OVER", 2.0, (0, 0, 255), 4)

        # in-canvas HUD
        cv2.putText(canvas, f"Score: {self.score}", (20, 40),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(canvas, f"Lives: {max(self.lives, 0)}", (WIDTH - 170, 40),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.9, (255, 255, 255), 2)
        return canvas

    @staticmethod
    def center_text(canvas, text, scale, color, thickness=2, dy=0):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.putText(canvas, text, ((WIDTH - tw) // 2, (HEIGHT + th) // 2 + dy),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# =========================================================
# MEDIAPIPE VIDEO PROCESSOR
# =========================================================

class FruitNinjaProcessor(VideoProcessorBase):

    def __init__(self):
        super().__init__()
        # Keep __init__ light: the WebRTC handshake must finish in 10 seconds.
        # The MediaPipe detector is created lazily on the first frame.
        self.detector = None
        self.game = FruitNinjaGame()
        self.start_time = time.monotonic()
        self.last_timestamp = 0
        self.last_frame_time = time.monotonic()
        self.was_over = False

    def _get_detector(self):
        if self.detector is None:
            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.4,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
        return self.detector

    def recv(self, frame):
        try:
            result = self._process(frame)

            with shared["lock"]:
                shared["processor_running"] = True
                shared["processor_error"] = ""

            return result

        except Exception as exc:
            traceback.print_exc()

            with shared["lock"]:
                shared["processor_error"] = str(exc)
                shared["processor_running"] = False

            canvas = BACKGROUND.copy()
            cv2.putText(
                canvas,
                "PROCESSOR ERROR",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )
            return av.VideoFrame.from_ndarray(canvas, format="bgr24")

    def _process(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)                       # mirror like a selfie
        image = cv2.resize(image, (WIDTH, HEIGHT))

        # restart requested from the Streamlit button
        with shared["lock"]:
            restart = shared["restart"]
            shared["restart"] = False
            difficulty = shared["difficulty"]
            camera_opacity = shared["camera_opacity"]
        if restart:
            self.game.reset()
            self.was_over = False

        # ----- hand detection -----
        timestamp = int((time.monotonic() - self.start_time) * 1000)
        timestamp = max(timestamp, self.last_timestamp + 1)
        self.last_timestamp = timestamp

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._get_detector().detect_for_video(mp_image, timestamp)

        finger = None
        if result.hand_landmarks:
            tip = result.hand_landmarks[0][8]            # index finger tip
            finger = (int(tip.x * WIDTH), int(tip.y * HEIGHT))

        # Diagnostic message: confirms whether MediaPipe detects your hand.
        if finger is None:
            status_text = "NO HAND DETECTED"
            status_color = (0, 0, 255)       # red
        else:
            status_text = "HAND DETECTED"
            status_color = (0, 255, 0)       # green

        # ----- game update -----
        now = time.monotonic()
        dt_scale = min((now - self.last_frame_time) * 60.0, 3.0)   # 1.0 == 60 fps
        self.last_frame_time = now

        self.game.step(finger, dt_scale, difficulty)
        canvas = self.game.render(image, camera_opacity)

        # Show hand-detection status on the game screen while testing.
        cv2.putText(
            canvas,
            status_text,
            (20, HEIGHT - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )

        # ----- publish to the dashboard -----
        with shared["lock"]:
            shared["score"] = self.game.score
            shared["lives"] = max(self.game.lives, 0)
            shared["combo"] = self.game.combo_display
            shared["state"] = self.game.state
            shared["hand_detected"] = finger is not None
            if self.game.score > shared["best_score"]:
                shared["best_score"] = self.game.score

        if self.game.state == "over" and not self.was_over:
            save_best_score(shared["best_score"])
        self.was_over = self.game.state == "over"

        return av.VideoFrame.from_ndarray(canvas, format="bgr24")


# =========================================================
# HEADER (live status badge)
# =========================================================

@st.fragment(run_every="500ms")
def header():
    with shared["lock"]:
        state = shared["state"]

    badge = {
        "ready": ('badge-ready', "READY"),
        "playing": ('badge-playing', "PLAYING"),
        "over": ('badge-over', "GAME OVER"),
    }[state]

    st.markdown(f"""
    <div class="topbar">
        <div class="topbar-row">
            <div class="brand">🍉 FRUIT NINJA</div>
            <span class="badge {badge[0]}">{badge[1]}</span>
        </div>
        <div class="tagline">SLICE THE FRUITS • AVOID THE BOMBS</div>
    </div>
    """, unsafe_allow_html=True)


header()


# =========================================================
# GAME AREA
# =========================================================

st.markdown('<div class="panel"><div class="panel-title">GAME AREA</div>', unsafe_allow_html=True)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}\n\nPut 'hand_landmarker.task' in the same folder as app.py.")
    st.stop()

camera_context = webrtc_streamer(
    key="fruit-ninja-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=FruitNinjaProcessor,
    media_stream_constraints={
        "video": {
            "facingMode": "user",
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 15, "max": 15},
        },
        "audio": False,
    },
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
            {"urls": ["stun:stun.stunprotocol.org:3478"]},
        ]
    },
    async_processing=True,
    video_html_attrs={
        "autoPlay": True,
        "controls": False,
        "style": {"width": "100%", "height": "auto", "objectFit": "cover"},
    },
)
@st.fragment(run_every="1s")
def processor_status():
    with shared["lock"]:
        running = shared["processor_running"]
        error = shared["processor_error"]
        hand = shared["hand_detected"]

    if error:
        st.error("Processor Error: " + error)
    elif running and hand:
        st.success("Hand Detected")
    elif running:
        st.warning("Processor Running – No Hand Detected")
    else:
        st.error("Video Processor Not Running")

processor_status()

st.markdown(
    '<div class="small-note">Click START, allow the camera, then swipe your index finger '
    'in front of the camera to slice.</div></div>',
    unsafe_allow_html=True,
)


# =========================================================
# SCORE + LIVES (live)
# =========================================================

@st.fragment(run_every="300ms")
def score_and_lives():
    with shared["lock"]:
        score = shared["score"]
        lives = shared["lives"]

    hearts = "💗" * lives + "🖤" * (START_LIVES - lives)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="panel">
            <div class="stat-label">SCORE</div>
            <div class="stat-score">{score:03d}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="panel">
            <div class="stat-label">LIVES</div>
            <div class="stat-hearts">{hearts}</div>
        </div>
        """, unsafe_allow_html=True)


score_and_lives()


# =========================================================
# GAME CONTROLS
# =========================================================

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown('<div style="font-weight:800;font-size:13px;margin-bottom:4px;">GAME CONTROLS</div>',
            unsafe_allow_html=True)


@st.fragment(run_every="500ms")
def combo_and_best():
    with shared["lock"]:
        combo = shared["combo"]
        best = shared["best_score"]
    st.markdown(f"""
    <div class="ctrl-row"><span>Fruit Combo</span><b>{combo}</b></div>
    <div class="ctrl-row"><span>Best Score</span><b>{best}</b></div>
    """, unsafe_allow_html=True)


combo_and_best()

difficulty = st.selectbox("Difficulty", list(DIFFICULTY), index=1)

shared["difficulty"] = difficulty
shared["camera_opacity"] = 0.0

if st.button("🔄 Restart Game", use_container_width=True):
    with shared["lock"]:
        shared["restart"] = True
        shared["score"] = 0
        shared["lives"] = START_LIVES
        shared["combo"] = 0
        shared["state"] = "ready"

st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div style="text-align:center;color:#f5d9a8;font-size:12px;padding:12px;">
    Fruit Ninja | OpenCV + Streamlit
</div>
""", unsafe_allow_html=True)
