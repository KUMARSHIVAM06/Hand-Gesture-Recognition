# Hand Gesture Recognition 🖐

Real-time hand gesture detection and media-control mapping using **MediaPipe** and **OpenCV**.

---

## Features

| Gesture | Symbol | Mapped Action |
|---|---|---|
| Thumbs Up | 👍 | ▶ Play |
| Thumbs Down | 👎 | ⏸ Pause |
| Fist | ✊ | ⏹ Stop |
| Open Palm | 🖐 | 🔊 Volume Up |
| Peace / V-Sign | ✌ | ⏭ Next Track |
| Pointing Up | ☝ | 🔇 Mute / Unmute |
| OK Sign | 👌 | 🔉 Volume Down |

- **Temporal smoothing** — majority-vote over a rolling 8-frame window eliminates flicker
- **Debounced action log** — same gesture won't re-fire within 2 seconds
- **On-screen HUD** — gesture name, action, FPS counter, action log, gesture legend
- **Screenshot support** — press `S` to capture the current frame
- Supports up to **2 hands** detected simultaneously (primary hand drives actions)

---

## Project Structure

```
hand_gesture_recognition/
├── gesture_recognition.py   # Main script — run this
├── test_gestures.py         # pytest unit tests
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Installation

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

> **Python 3.9 – 3.11** recommended for best MediaPipe compatibility.

---

## Usage

```bash
# Default (camera 0, GUI window)
python gesture_recognition.py

# Specific camera index
python gesture_recognition.py --camera 1

# Headless / CI mode (no GUI)
python gesture_recognition.py --no-display
```

### Keyboard shortcuts (GUI window)

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `S` | Save screenshot to `screenshots/` |
| `R` | Reset action log |

---

## Running Tests

```bash
pip install pytest
pytest test_gestures.py -v
```

All 11 tests cover:
- Each individual gesture classifier
- GESTURE_MAP completeness and field validation
- GestureSmoother rolling-window majority vote
- ActionLog debouncing and Unknown-gesture filtering

---

## How It Works

### 1. Hand Landmark Detection (MediaPipe)
MediaPipe Hands produces 21 3-D landmarks per hand at ~30 fps on CPU.

```
               8   12  16  20
               |   |   |   |
               7   11  15  19
           4   |   |   |   |
           |   6   10  14  18
           3   |   |   |   |
           |   5---9--13--17
           2  /
      0----1
```

### 2. Rule-Based Gesture Classifier
Each gesture is detected by checking geometric relationships between landmarks:

- **Finger extended** — `tip.y < pip.y` (screen coordinates: smaller y = higher)
- **Thumb extended** — `tip.x` position relative to `ip.x`, mirrored for left/right hand
- **OK sign** — Euclidean distance between thumb tip and index tip < threshold

### 3. Temporal Smoothing
A `deque` of length 8 accumulates recent raw predictions.
The gesture with the highest count wins (majority vote), eliminating single-frame noise.

### 4. Action Dispatching
`ActionLog.trigger()` fires only when:
- The gesture is not `"Unknown"`
- At least 2 seconds have elapsed since the same gesture last fired

---

## Extending the Project

### Add a new gesture
1. Write a detection function in `gesture_recognition.py`
2. Add it to the `classify_gesture()` function
3. Add an entry to `GESTURE_MAP`
4. Write a corresponding test in `test_gestures.py`

### Connect to real media controls
Replace the print statement in `ActionLog.trigger()` with OS-level calls:

```python
import subprocess

ACTION_COMMANDS = {
    "▶  Play":          ["playerctl", "play"],
    "⏸  Pause":         ["playerctl", "pause"],
    "⏭  Next Track":    ["playerctl", "next"],
    "🔊 Volume Up":     ["amixer", "-D", "pulse", "sset", "Master", "10%+"],
    "🔉 Volume Down":   ["amixer", "-D", "pulse", "sset", "Master", "10%-"],
    "🔇 Mute / Unmute": ["amixer", "-D", "pulse", "sset", "Master", "toggle"],
}

# Inside trigger():
cmd = ACTION_COMMANDS.get(action)
if cmd:
    subprocess.Popen(cmd)
```

### Use a pre-trained ML classifier instead of rules
Collect landmark data with `collect_dataset.py` (not included), train a small MLP or SVM,
and swap `classify_gesture()` with `model.predict(landmark_vector)`.

---

## Requirements

```
mediapipe>=0.10.0
opencv-python>=4.8.0
numpy>=1.24.0
```

---

## License
MIT — free to use, modify, and distribute.
