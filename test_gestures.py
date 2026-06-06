"""
Unit tests for the gesture classifier logic.
Run with:  python -m pytest test_gestures.py -v
"""

import pytest
from types import SimpleNamespace
from gesture_recognition import classify_gesture, GESTURE_MAP


# ──────────────────────────────────────────────
# Helpers to build fake landmark lists
# ──────────────────────────────────────────────

def lm(x, y, z=0.0):
    return SimpleNamespace(x=float(x), y=float(y), z=float(z))


def base_landmarks():
    """21 landmarks all at origin — everything closed / neutral."""
    return [lm(0.5, 0.9) for _ in range(21)]


# ──────────────────────────────────────────────
# Thumb helpers (indices 1-4 along x axis)
# ──────────────────────────────────────────────

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def make_open_palm():
    lms = base_landmarks()
    # All 4 fingers extended (tip.y < pip.y)
    for tip, pip, mcp in [
        (INDEX_TIP, INDEX_PIP, INDEX_MCP),
        (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        (RING_TIP, RING_PIP, RING_MCP),
        (PINKY_TIP, PINKY_PIP, PINKY_MCP),
    ]:
        lms[tip] = lm(0.5, 0.1)
        lms[pip] = lm(0.5, 0.4)
        lms[mcp] = lm(0.5, 0.6)
    # Thumb extended for right hand: tip.x < ip.x
    lms[THUMB_TIP] = lm(0.1, 0.5)
    lms[THUMB_IP]  = lm(0.2, 0.5)
    return lms


def make_fist():
    lms = base_landmarks()
    # All fingers folded: tip.y > pip.y
    for tip, pip in [
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ]:
        lms[tip] = lm(0.5, 0.85)
        lms[pip] = lm(0.5, 0.7)
    # Thumb folded: tip.x > ip.x (for right hand means not extended)
    lms[THUMB_TIP] = lm(0.6, 0.7)
    lms[THUMB_IP]  = lm(0.5, 0.7)
    return lms


def make_thumbs_up():
    lms = make_fist()
    # Thumb extended upward: tip.y < wrist.y, tip.x < ip.x
    lms[WRIST]     = lm(0.5, 0.9)
    lms[THUMB_TIP] = lm(0.35, 0.3)   # above wrist
    lms[THUMB_IP]  = lm(0.45, 0.5)
    return lms


def make_thumbs_down():
    lms = make_fist()
    lms[WRIST]     = lm(0.5, 0.1)    # wrist near top
    lms[THUMB_TIP] = lm(0.35, 0.8)   # tip below wrist
    lms[THUMB_IP]  = lm(0.45, 0.6)
    return lms


def make_peace():
    lms = make_fist()
    # Index and middle extended, others closed
    lms[INDEX_TIP] = lm(0.4, 0.1)
    lms[INDEX_PIP] = lm(0.4, 0.4)
    lms[MIDDLE_TIP] = lm(0.6, 0.1)
    lms[MIDDLE_PIP] = lm(0.6, 0.4)
    return lms


def make_pointing():
    lms = make_fist()
    lms[INDEX_TIP] = lm(0.5, 0.1)
    lms[INDEX_PIP] = lm(0.5, 0.4)
    return lms


def make_ok():
    lms = base_landmarks()
    # Middle, ring, pinky extended
    for tip, pip in [(MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]:
        lms[tip] = lm(0.5, 0.1)
        lms[pip] = lm(0.5, 0.4)
    # Thumb and index close together (OK circle)
    lms[THUMB_TIP] = lm(0.50, 0.7)
    lms[INDEX_TIP] = lm(0.52, 0.7)
    lms[INDEX_PIP] = lm(0.50, 0.75)
    lms[THUMB_IP]  = lm(0.45, 0.6)
    return lms


# ──────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────

def test_open_palm():
    assert classify_gesture(make_open_palm(), "Right") == "Open Palm"


def test_fist():
    assert classify_gesture(make_fist(), "Right") == "Fist"


def test_thumbs_up():
    assert classify_gesture(make_thumbs_up(), "Right") == "Thumbs Up"


def test_thumbs_down():
    assert classify_gesture(make_thumbs_down(), "Right") == "Thumbs Down"


def test_peace():
    assert classify_gesture(make_peace(), "Right") == "Peace"


def test_pointing():
    assert classify_gesture(make_pointing(), "Right") == "Pointing Up"


def test_ok():
    assert classify_gesture(make_ok(), "Right") == "OK Sign"


def test_all_gestures_in_map():
    for name in ["Thumbs Up", "Thumbs Down", "Fist", "Open Palm",
                 "Peace", "Pointing Up", "OK Sign", "Unknown"]:
        assert name in GESTURE_MAP, f"{name} missing from GESTURE_MAP"


def test_gesture_map_fields():
    for name, ga in GESTURE_MAP.items():
        assert ga.name, f"{name}: missing name"
        assert ga.action, f"{name}: missing action"
        assert len(ga.color) == 3, f"{name}: color must be 3-tuple"


def test_gesture_smoother():
    from gesture_recognition import GestureSmoother
    s = GestureSmoother(window=5)
    for _ in range(4):
        s.update("Fist")
    result = s.update("Fist")
    assert result == "Fist"


def test_action_log_debounce():
    from gesture_recognition import ActionLog
    log = ActionLog()
    log.trigger("Thumbs Up")
    log.trigger("Thumbs Up")   # same gesture within 2s — should be ignored
    assert len(log.entries) == 1


def test_action_log_unknown_ignored():
    from gesture_recognition import ActionLog
    log = ActionLog()
    log.trigger("Unknown")
    assert len(log.entries) == 0
