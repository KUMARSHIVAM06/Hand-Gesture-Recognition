"""
Hand Gesture Recognition Demo
==============================
Real-time hand gesture detection using MediaPipe + OpenCV.
Detects: Thumbs Up, Thumbs Down, Fist, Open Palm, Peace/V-Sign, Pointing Up, OK Sign
Maps gestures to media control actions for demonstration.

Requirements:
    pip install mediapipe opencv-python

Usage:
    python gesture_recognition.py
    python gesture_recognition.py --camera 0
    python gesture_recognition.py --no-display  (headless / CI mode)

Controls (while window is open):
    Q / ESC  — quit
    S        — save screenshot
    R        — reset action log
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────

@dataclass
class GestureAction:
    name: str
    emoji: str
    action: str
    color: tuple  # BGR


GESTURE_MAP: dict[str, GestureAction] = {
    "Thumbs Up":    GestureAction("Thumbs Up",    "👍", "▶  Play",            (50, 205, 50)),
    "Thumbs Down":  GestureAction("Thumbs Down",  "👎", "⏸  Pause",           (0, 100, 255)),
    "Fist":         GestureAction("Fist",          "✊", "⏹  Stop",            (0, 0, 220)),
    "Open Palm":    GestureAction("Open Palm",     "🖐", "🔊 Volume Up",       (0, 220, 220)),
    "Peace":        GestureAction("Peace / V",     "✌", "⏭  Next Track",      (180, 100, 255)),
    "Pointing Up":  GestureAction("Pointing Up",   "☝", "🔇 Mute / Unmute",   (255, 180, 0)),
    "OK Sign":      GestureAction("OK Sign",       "👌", "🔉 Volume Down",     (0, 180, 130)),
    "Unknown":      GestureAction("Unknown",       "❓", "—  No action",       (100, 100, 100)),
}


# ──────────────────────────────────────────────
# Landmark indices (MediaPipe Hand)
# ──────────────────────────────────────────────
WRIST       = 0
THUMB_CMC   = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP   = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP  = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP    = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP   = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20


# ──────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────

def lm(landmarks, idx):
    """Return (x, y, z) of a landmark as a numpy array."""
    p = landmarks[idx]
    return np.array([p.x, p.y, p.z])


def dist(a, b):
    return float(np.linalg.norm(a - b))


def finger_extended(landmarks, tip, pip, mcp):
    """True when fingertip is above its PIP joint (lower y = higher on screen)."""
    return landmarks[tip].y < landmarks[pip].y


def thumb_extended(landmarks, handedness: str):
    """
    Thumb extension: tip is to the LEFT of IP joint for right hand,
    to the RIGHT for left hand.
    """
    tip_x = landmarks[THUMB_TIP].x
    ip_x  = landmarks[THUMB_IP].x
    if handedness == "Right":
        return tip_x < ip_x   # tip moved toward ulnar side
    else:
        return tip_x > ip_x


# ──────────────────────────────────────────────
# Gesture classifier
# ──────────────────────────────────────────────

def classify_gesture(landmarks, handedness: str) -> str:
    idx = GestureIndex(landmarks)

    ext_index  = finger_extended(landmarks, INDEX_TIP,  INDEX_PIP,  INDEX_MCP)
    ext_middle = finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
    ext_ring   = finger_extended(landmarks, RING_TIP,   RING_PIP,   RING_MCP)
    ext_pinky  = finger_extended(landmarks, PINKY_TIP,  PINKY_PIP,  PINKY_MCP)
    ext_thumb  = thumb_extended(landmarks, handedness)

    fingers_up = sum([ext_index, ext_middle, ext_ring, ext_pinky])

    # ── Open Palm ─────────────────────────────
    if fingers_up == 4 and ext_thumb:
        return "Open Palm"

    # ── Peace / V ─────────────────────────────
    if ext_index and ext_middle and not ext_ring and not ext_pinky:
        return "Peace"

    # ── Pointing Up ───────────────────────────
    if ext_index and not ext_middle and not ext_ring and not ext_pinky:
        return "Pointing Up"

    # ── OK Sign ───────────────────────────────
    tip_t = lm(landmarks, THUMB_TIP)
    tip_i = lm(landmarks, INDEX_TIP)
    if dist(tip_t, tip_i) < 0.07 and ext_middle and ext_ring and ext_pinky:
        return "OK Sign"

    # ── Thumbs Up ─────────────────────────────
    if ext_thumb and fingers_up == 0:
        # Thumb pointing upward: tip y < wrist y
        if landmarks[THUMB_TIP].y < landmarks[WRIST].y:
            return "Thumbs Up"

    # ── Thumbs Down ───────────────────────────
    if ext_thumb and fingers_up == 0:
        if landmarks[THUMB_TIP].y > landmarks[WRIST].y:
            return "Thumbs Down"

    # ── Fist ──────────────────────────────────
    if fingers_up == 0 and not ext_thumb:
        return "Fist"

    return "Unknown"


class GestureIndex:
    """Dummy wrapper so the classifier compiles — landmarks are passed directly."""
    def __init__(self, _):
        pass


# ──────────────────────────────────────────────
# Smoothing: majority-vote over a rolling window
# ──────────────────────────────────────────────

class GestureSmoother:
    def __init__(self, window: int = 8):
        self._buf: deque[str] = deque(maxlen=window)

    def update(self, gesture: str) -> str:
        self._buf.append(gesture)
        counts: dict[str, int] = {}
        for g in self._buf:
            counts[g] = counts.get(g, 0) + 1
        return max(counts, key=counts.get)


# ──────────────────────────────────────────────
# Action dispatcher
# ──────────────────────────────────────────────

@dataclass
class ActionLog:
    entries: list = field(default_factory=list)
    max_entries: int = 5
    _last_gesture: str = field(default="", init=False)
    _last_time: float = field(default=0.0, init=False)

    def trigger(self, gesture: str):
        now = time.time()
        if gesture == self._last_gesture and now - self._last_time < 2.0:
            return  # debounce: same gesture within 2 s
        if gesture == "Unknown":
            return
        self._last_gesture = gesture
        self._last_time = now
        action = GESTURE_MAP[gesture].action
        ts = time.strftime("%H:%M:%S")
        entry = f"[{ts}]  {GESTURE_MAP[gesture].emoji}  {action}"
        self.entries.insert(0, entry)
        self.entries = self.entries[:self.max_entries]
        print(f"ACTION  {entry}")


# ──────────────────────────────────────────────
# Overlay / HUD drawing
# ──────────────────────────────────────────────

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud(frame: np.ndarray, gesture: str, action_log: ActionLog, fps: float):
    h, w = frame.shape[:2]
    ga = GESTURE_MAP.get(gesture, GESTURE_MAP["Unknown"])
    color = ga.color

    # ── Top bar ──────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 70), (15, 15, 15), -1)
    cv2.putText(frame, "HAND GESTURE RECOGNITION", (14, 28),
                FONT_SMALL, 0.65, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 110, 28),
                FONT_SMALL, 0.6, (100, 220, 100), 1, cv2.LINE_AA)

    # Gesture label
    label = f"{gesture}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.9, 2)
    cv2.putText(frame, label, (14, 62), FONT, 0.9, color, 2, cv2.LINE_AA)

    # Action label
    action_text = ga.action
    cv2.putText(frame, action_text, (14 + tw + 16, 62),
                FONT_SMALL, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Coloured indicator bar ────────────────────────────────────────────
    cv2.rectangle(frame, (0, 68), (w, 72), color, -1)

    # ── Action log panel ─────────────────────────────────────────────────
    if action_log.entries:
        panel_h = 28 + len(action_log.entries) * 24
        panel_w = 310
        panel_x = w - panel_w - 10
        panel_y = h - panel_h - 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x - 8, panel_y - 8),
                      (panel_x + panel_w, panel_y + panel_h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, "Action Log", (panel_x, panel_y + 14),
                    FONT_SMALL, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        for i, entry in enumerate(action_log.entries):
            alpha = 1.0 - i * 0.18
            clr = tuple(int(c * alpha) for c in (200, 220, 255))
            cv2.putText(frame, entry, (panel_x, panel_y + 36 + i * 24),
                        FONT_SMALL, 0.48, clr, 1, cv2.LINE_AA)

    # ── Legend ───────────────────────────────────────────────────────────
    legend_items = [
        ("👍 Thumbs Up",   "▶  Play"),
        ("👎 Thumbs Down", "⏸  Pause"),
        ("✊ Fist",        "⏹  Stop"),
        ("🖐 Open Palm",   "🔊 Vol Up"),
        ("✌ Peace",       "⏭  Next"),
        ("☝ Point Up",    "🔇 Mute"),
        ("👌 OK",          "🔉 Vol Dn"),
    ]
    lx, ly = 10, h - 10 - len(legend_items) * 22
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (lx - 6, ly - 18), (lx + 200, ly + len(legend_items) * 22 + 4),
                  (10, 10, 10), -1)
    cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)
    for i, (g_label, a_label) in enumerate(legend_items):
        ga_key = g_label.split(" ", 1)[1].strip().split("/")[0].strip()
        clr = GESTURE_MAP.get(ga_key, GESTURE_MAP["Unknown"]).color
        if gesture.startswith(ga_key.split()[0]):
            clr = tuple(min(255, c + 80) for c in clr)
        cv2.putText(frame, f"{g_label:<14} {a_label}", (lx, ly + i * 22),
                    FONT_SMALL, 0.42, clr, 1, cv2.LINE_AA)

    # Controls hint
    cv2.putText(frame, "Q/ESC: Quit   S: Screenshot   R: Reset log",
                (10, h - 8), FONT_SMALL, 0.38, (80, 80, 80), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

class MockLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


def get_mock_landmarks(gesture: str, handedness: str = "Right") -> list[MockLandmark]:
    lms = [MockLandmark(0.5, 0.9) for _ in range(21)]

    def set_finger(tip, pip, mcp, extended: bool):
        if extended:
            lms[tip] = MockLandmark(0.5, 0.1)
            lms[pip] = MockLandmark(0.5, 0.4)
            lms[mcp] = MockLandmark(0.5, 0.6)
        else:
            lms[tip] = MockLandmark(0.5, 0.8)
            lms[pip] = MockLandmark(0.5, 0.7)
            lms[mcp] = MockLandmark(0.5, 0.6)

    for tip, pip, mcp in [
        (INDEX_TIP, INDEX_PIP, INDEX_MCP),
        (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        (RING_TIP, RING_PIP, RING_MCP),
        (PINKY_TIP, PINKY_PIP, PINKY_MCP),
    ]:
        set_finger(tip, pip, mcp, extended=False)

    lms[THUMB_TIP] = MockLandmark(0.6 if handedness == "Right" else 0.4, 0.7)
    lms[THUMB_IP]  = MockLandmark(0.5 if handedness == "Right" else 0.5, 0.7)
    lms[WRIST]     = MockLandmark(0.5, 0.9)

    if gesture == "Open Palm":
        for tip, pip, mcp in [
            (INDEX_TIP, INDEX_PIP, INDEX_MCP),
            (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
            (RING_TIP, RING_PIP, RING_MCP),
            (PINKY_TIP, PINKY_PIP, PINKY_MCP),
        ]:
            set_finger(tip, pip, mcp, extended=True)
        lms[THUMB_TIP] = MockLandmark(0.1 if handedness == "Right" else 0.9, 0.5)
        lms[THUMB_IP]  = MockLandmark(0.3 if handedness == "Right" else 0.7, 0.5)

    elif gesture == "Peace":
        set_finger(INDEX_TIP, INDEX_PIP, INDEX_MCP, extended=True)
        set_finger(MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP, extended=True)

    elif gesture == "Pointing Up":
        set_finger(INDEX_TIP, INDEX_PIP, INDEX_MCP, extended=True)

    elif gesture == "OK Sign":
        for tip, pip, mcp in [
            (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
            (RING_TIP, RING_PIP, RING_MCP),
            (PINKY_TIP, PINKY_PIP, PINKY_MCP),
        ]:
            set_finger(tip, pip, mcp, extended=True)
        lms[THUMB_TIP] = MockLandmark(0.50, 0.7)
        lms[INDEX_TIP] = MockLandmark(0.52, 0.7)
        lms[INDEX_PIP] = MockLandmark(0.50, 0.75)
        lms[THUMB_IP]  = MockLandmark(0.45, 0.6)

    elif gesture == "Thumbs Up":
        lms[WRIST]     = MockLandmark(0.5, 0.9)
        lms[THUMB_TIP] = MockLandmark(0.3 if handedness == "Right" else 0.7, 0.3)
        lms[THUMB_IP]  = MockLandmark(0.45 if handedness == "Right" else 0.55, 0.5)

    elif gesture == "Thumbs Down":
        lms[WRIST]     = MockLandmark(0.5, 0.1)
        lms[THUMB_TIP] = MockLandmark(0.3 if handedness == "Right" else 0.7, 0.8)
        lms[THUMB_IP]  = MockLandmark(0.45 if handedness == "Right" else 0.55, 0.6)

    elif gesture == "Fist":
        pass

    return lms


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

def run(camera_index: int = 0, display: bool = True, demo: bool = False):
    if not demo:
        mp_hands   = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
        mp_styles  = mp.solutions.drawing_styles

        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        hands = None
        cap = None

    smoother   = GestureSmoother(window=8)
    action_log = ActionLog()
    screenshot_dir = "screenshots"
    os.makedirs(screenshot_dir, exist_ok=True)

    prev_time = time.time()
    fps       = 0.0

    print("=" * 55)
    if demo:
        print("  Hand Gesture Recognition — RUNNING IN DEMO MODE…")
    else:
        print("  Hand Gesture Recognition — starting…")
    print("  Supported gestures:")
    for name, ga in GESTURE_MAP.items():
        if name != "Unknown":
            print(f"    {ga.emoji}  {name:<14}  →  {ga.action}")
    print("=" * 55)
    print("  Press  Q / ESC   to quit")
    print("         S         to save screenshot")
    print("         R         to reset action log")
    print("=" * 55)

    start_demo_time = time.time()
    demo_duration = 24.0  # seconds to run in headless demo mode before exiting

    if demo:
        demo_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(demo_frame, "DEMO MODE (SIMULATING HAND)", (400, 360), FONT, 1.2, (0, 165, 255), 2, cv2.LINE_AA)

    while True:
        if demo:
            now = time.time()
            elapsed = now - start_demo_time
            cycle_idx = int(elapsed / 3.0)
            gestures_to_cycle = [
                "Thumbs Up",
                "Thumbs Down",
                "Fist",
                "Open Palm",
                "Peace",
                "Pointing Up",
                "OK Sign",
                "Unknown"
            ]
            if not display and elapsed >= demo_duration:
                print("Demo duration finished. Exiting.")
                break

            current_sim_gesture = gestures_to_cycle[cycle_idx % len(gestures_to_cycle)]
            frame = demo_frame.copy()

            mock_lms = get_mock_landmarks(current_sim_gesture, "Right")
            gesture = classify_gesture(mock_lms, "Right")

            wrist_px = (int(mock_lms[WRIST].x * 1280), int(mock_lms[WRIST].y * 720))
            cv2.circle(frame, wrist_px, 8, (255, 0, 0), -1)
            for lm_pt in mock_lms:
                px = (int(lm_pt.x * 1280), int(lm_pt.y * 720))
                cv2.circle(frame, px, 5, (0, 255, 0), -1)

            time.sleep(0.1)
        else:
            ret, frame = cap.read()
            if not ret:
                print("Warning: empty frame received.")
                continue

            frame = cv2.flip(frame, 1)  # mirror view
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            gesture = "Unknown"

            if results.multi_hand_landmarks:
                # Use first detected hand
                hand_lms  = results.multi_hand_landmarks[0]
                handedness = (results.multi_handedness[0]
                              .classification[0].label)  # "Left" or "Right"

                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame, hand_lms,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                gesture = classify_gesture(hand_lms.landmark, handedness)

        smooth_gesture = smoother.update(gesture)
        action_log.trigger(smooth_gesture)

        # FPS
        now  = time.time()
        fps  = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now

        if display:
            draw_hud(frame, smooth_gesture, action_log, fps)
            cv2.imshow("Hand Gesture Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # Q or ESC
                break
            elif key == ord("s"):
                ts   = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join(screenshot_dir, f"gesture_{ts}.jpg")
                cv2.imwrite(path, frame)
                print(f"Screenshot saved → {path}")
            elif key == ord("r"):
                action_log.entries.clear()
                print("Action log reset.")
        else:
            # Headless: just print detected gestures to stdout
            if smooth_gesture != "Unknown":
                print(f"Gesture: {smooth_gesture:<14}  Action: {GESTURE_MAP[smooth_gesture].action}")
            # In headless demo mode, if we can read key, allow exit
            # cv2.waitKey is no-op if no window, but doesn't hurt

    if not demo:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
    else:
        cv2.destroyAllWindows()
    print("Session ended.")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time Hand Gesture Recognition using MediaPipe + OpenCV"
    )
    parser.add_argument("--camera",     type=int,  default=0,
                        help="Camera device index (default: 0)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run without GUI (headless / CI mode)")
    parser.add_argument("--demo",       action="store_true",
                        help="Run in demo/simulation mode without camera")
    args = parser.parse_args()

    run(camera_index=args.camera, display=not args.no_display, demo=args.demo)
