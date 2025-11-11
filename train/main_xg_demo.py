# train/main_xg_demo.py
"""
Demo runner for the adversarial xG+MCTS pipeline.
Compares NN-only vs NN + xG integration in MCTS leaf evaluation.
"""
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from env.mock_env import MockFootballEnv, ACTIONS
from models.policy_value_net import PolicyValueNet
from mcts.mcts import MCTS
import torch

def load_pvnet(path="models/policy_value_trained.pth"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyValueNet(state_dim=7, action_dim=len(ACTIONS)).to(device)
    if os.path.exists(path):
        try:
            model.load_state_dict(torch.load(path, map_location=device))
            print("Loaded PVNet from", path)
        except Exception:
            print("Warning: failed to load PVNet checkpoint, using random weights.")
    else:
        print("No PVNet checkpoint found — using random weights.")
    model.eval()
    return model

def ensure_xg_model():
    from models.xg_wrapper import MODEL_PATH
    if not os.path.exists(MODEL_PATH):
        print("xG model missing -- training quick synthetic xG model now.")
        os.system('python train\\train_xg.py')

def run_demo():
    ensure_xg_model()
    model = load_pvnet()

    # NN-only MCTS
    mcts_nn = MCTS(model=model, sims=40, heuristic_weight=0.4, xg_weight=0.0)
    # NN + xG MCTS
    mcts_xg = MCTS(model=model, sims=40, heuristic_weight=0.3, xg_weight=0.3)

    def play(mcts):
        env = MockFootballEnv()
        state = env.reset()
        done = False
        reward = 0.0
        while not done and env.t < 30:
            pi = mcts.run(state)
            action = max(pi.items(), key=lambda x: x[1])[0]
            state, reward, done = env.step(action)
        return reward

    n = 10
    r_nn = [play(mcts_nn) for _ in range(n)]
    r_xg = [play(mcts_xg) for _ in range(n)]
    print(f"\nNN-only avg reward over {n} games: {np.mean(r_nn):.3f}")
    print(f"NN+xG avg reward over {n} games: {np.mean(r_xg):.3f}\n")

if __name__ == "__main__":
    run_demo()
