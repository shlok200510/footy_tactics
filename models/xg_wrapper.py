# models/xg_wrapper.py
"""
xG wrapper: loads xG model (joblib) and computes xG from a simulator state.
"""

import os
import numpy as np
import joblib

MODEL_PATH = "models/xg_model.pkl"
_xg_model = None


def load_xg_model(path=None):
    """Load the saved xG model from disk."""
    global _xg_model
    p = path or MODEL_PATH
    if _xg_model is None:
        if not os.path.exists(p):
            raise FileNotFoundError(f"xG model not found at {p}. Train it using train/train_xg.py")
        _xg_model = joblib.load(p)
    return _xg_model


def features_from_state(state_np):
    """
    Extract shot-related features from the environment state.
    state_np: [ball_x, ball_y, p0x, p0y, p1x, p1y, to_play]
    """
    bx = float(state_np[0])
    by = float(state_np[1])
    # Distance and angle to goal (assume goal at x=100, y=25)
    dx = 100.0 - bx
    dy = 25.0 - by
    distance = (dx**2 + dy**2) ** 0.5
    angle = abs(by - 25.0) / 25.0
    pressure = 0.0
    body = 0.0
    return np.array([bx, by, distance, angle, pressure, body], dtype=float).reshape(1, -1)


def compute_xg_from_state(state_np, path=None):
    """
    Compute expected-goal probability (xG) from a simulator state.
    Returns a float value in [0, 1].
    """
    model = load_xg_model(path)
    feat = features_from_state(state_np)
    prob = model.predict_proba(feat)[:, 1][0]
    return float(prob)
