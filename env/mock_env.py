# env/mock_env.py
"""
Enhanced Mock Football Environment
Used for adversarial + heuristic + xG tactical evaluation.
"""

import numpy as np
from models.xg_wrapper import compute_xg_from_state

# Define possible actions
ACTIONS = ["HOLD", "PASS_LEFT", "PASS_RIGHT", "DRIBBLE", "SHOOT"]

class MockFootballEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        # Ball and player positions (x in [0, 100], y in [0, 50])
        self.ball_x = np.random.uniform(40, 60)
        self.ball_y = np.random.uniform(20, 30)
        self.p0x, self.p0y = self.ball_x - 5, self.ball_y
        self.p1x, self.p1y = self.ball_x + 5, self.ball_y
        self.to_play = 0  # 0: attacking team, 1: defending
        self.t = 0
        self.max_t = 30
        self.state = np.array([self.ball_x, self.ball_y, self.p0x, self.p0y, self.p1x, self.p1y, self.to_play])
        return self.state

    def step(self, action):
        bx, by, p0x, p0y, p1x, p1y, to_play = self.state

        # --- Define action effects ---
        if action == "PASS_LEFT":
            bx -= 8
            by += np.random.choice([-2, 0, 2])
        elif action == "PASS_RIGHT":
            bx += 8
            by += np.random.choice([-2, 0, 2])
        elif action == "DRIBBLE":
            bx += np.random.uniform(3, 6)
            by += np.random.choice([-2, 0, 2])
        elif action == "SHOOT":
            bx += np.random.uniform(10, 20)
        elif action == "HOLD":
            bx += np.random.uniform(-1, 1)

        # Clamp to pitch
        bx = float(np.clip(bx, 0, 100))
        by = float(np.clip(by, 0, 50))

        # --- Reward Shaping ---
        reward = 0.0
        done = False

        # Distance-based reward (encourages forward progress)
        progress = (bx - self.ball_x) / 100.0
        reward += progress

        # Compute xG (expected goal probability)
        state_now = np.array([bx, by, p0x, p0y, p1x, p1y, to_play])
        try:
            xg_val = compute_xg_from_state(state_now)
        except Exception:
            xg_val = 0.0

        # Reward for good goal probability
        reward += 0.3 * xg_val

        # Terminal conditions: goals and defenses
        if bx >= 100:
            reward += 1.0  # goal scored
            done = True
        elif bx <= 0:
            reward -= 1.0  # conceded
            done = True

        # Update time and state
        self.t += 1
        if self.t >= self.max_t:
            done = True

        # Update internal state
        self.ball_x, self.ball_y = bx, by
        self.state = np.array([bx, by, p0x, p0y, p1x, p1y, to_play])
        return self.state, float(reward), done

    def render(self, action=None):
        
        try:
            # Ensure state exists and is iterable
            state = np.array(self.state, dtype=float).ravel()
            if state.size < 2:
                print("⚠️ [Render] Invalid state:", state)
                return

            bx, by = float(state[0]), float(state[1])
            print(f"Ball: ({bx:.1f}, {by:.1f}) | Last Action: {action}")
        except Exception as e:
            print(f"⚠️ [Render Error] {type(e).__name__}: {e}")
            print("State was:", getattr(self, 'state', None))


def heuristic_evaluation(state_np):
    """
    Robust heuristic evaluator.

    Accepts: numpy array, python list/tuple, or torch tensor representing state:
      [ball_x, ball_y, player0_x, player0_y, player1_x, player1_y, to_play]

    Returns a float roughly in [-1, 1] where larger = better (closer to opponent goal & centered).
    """
    # local imports to avoid top-level dependency if torch isn't present
    try:
        import torch
    except Exception:
        torch = None

    import numpy as _np

    # Convert torch.Tensor -> numpy
    if torch is not None and isinstance(state_np, torch.Tensor):
        arr = state_np.detach().cpu().numpy()
    else:
        arr = _np.array(state_np, dtype=float)

    # Flatten in case shape is (1,7) etc.
    arr = arr.ravel()

    # Defensive checks
    if arr.size < 2:
        raise ValueError(f"heuristic_evaluation: expected state with at least 2 elements (ball_x, ball_y). Got shape {arr.shape} and value: {arr}")

    bx = float(arr[0])
    by = float(arr[1])

    # Normalize to [0,1] ranges (pitch assumed 0..100 x and 0..50 y)
    norm_x = bx / 100.0
    # center advantage: 1 when y==25, 0 when at edge
    norm_y = 1.0 - abs(by - 25.0) / 25.0
    norm_y = max(0.0, min(1.0, norm_y))

    # Weighted combination (tunable)
    score = 0.7 * norm_x + 0.3 * norm_y

    # Scale to roughly [-1,1]
    return float(2.0 * score - 1.0)
