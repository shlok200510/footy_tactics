"""
Football Tactics Evaluator
---------------------------
This version allows:
✅ Training from dataset
✅ Adversarial + heuristic tactical simulation
✅ Evaluation of a given tactic sequence as user input
"""

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from tqdm import trange
from env.mock_env import MockFootballEnv, ACTIONS
from models.policy_value_net import PolicyValueNet
from mcts.mcts import MCTS
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# DATASET TRAINING
# ============================================================

def load_dataset(path="data/sample_data.csv"):
    if not os.path.exists(path):
        print("⚠️ Dataset missing — creating synthetic data.")
        os.makedirs("data", exist_ok=True)
        with open(path, "w") as f:
            f.write("ball_x,ball_y,player0_x,player0_y,player1_x,player1_y,to_play,action,reward\n")
            f.write("45,25,40,25,60,25,0,PASS_RIGHT,0.2\n")
            f.write("60,25,55,25,40,25,1,PASS_LEFT,-0.1\n")
            f.write("48,26,45,25,52,25,0,DRIBBLE,0.3\n")
            f.write("95,25,90,25,80,25,0,SHOOT,1.0\n")
            f.write("10,25,15,25,30,25,1,SHOOT,-1.0\n")
            f.write("55,25,50,25,45,25,0,HOLD,0.0\n")

    df = pd.read_csv(path)
    X = df[["ball_x","ball_y","player0_x","player0_y","player1_x","player1_y","to_play"]].values.astype(np.float32)
    y_action = df["action"].apply(lambda a: ACTIONS.index(a)).values
    y_reward = df["reward"].values.astype(np.float32)
    return X, y_action, y_reward


def train_model(epochs=200, lr=1e-3, path="models/policy_value_trained.pth"):
    print("🎓 Training policy-value network...")
    X, y_action, y_value = load_dataset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyValueNet(state_dim=7, action_dim=len(ACTIONS)).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_policy = nn.NLLLoss()
    loss_value = nn.MSELoss()

    X = torch.tensor(X, dtype=torch.float32, device=device)
    y_action = torch.tensor(y_action, dtype=torch.long, device=device)
    y_value = torch.tensor(y_value, dtype=torch.float32, device=device)

    for epoch in trange(epochs):
        opt.zero_grad()
        logp, v = model(X)
        lp = loss_policy(logp, y_action)
        lv = loss_value(v, y_value)
        loss = lp + 0.5 * lv
        loss.backward()
        opt.step()
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"✅ Model trained and saved to {path}")
    return model


def load_trained_model(path="models/policy_value_trained.pth"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyValueNet(state_dim=7, action_dim=len(ACTIONS)).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        print(f"✅ Loaded trained model: {path}")
    else:
        print("⚠️ No trained model found — training new one.")
        model = train_model()
    model.eval()
    return model


# ============================================================
# TACTIC EVALUATION ENGINE
# ============================================================

def evaluate_tactic(model, tactic_sequence, heuristic_weight=0.7):
    """
    tactic_sequence: list of actions, e.g. ["DRIBBLE","PASS_RIGHT","SHOOT"]
    Returns: evaluation score (float) and qualitative verdict
    """
    env = MockFootballEnv()
    state = env.reset()
    total_value = 0.0
    step_count = 0
    print(f"\n🎯 Evaluating tactic: {' → '.join(tactic_sequence)}\n")

    for action in tactic_sequence:
        if action not in ACTIONS:
            print(f"❌ Invalid action: {action}")
            return None, "Invalid tactic"

        # Predict state value
        x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            _, v = model(x)
        total_value += float(v.item())
        state, reward, done = env.step(action)
        step_count += 1
        env.render(action)
        if done:
            break

    avg_value = total_value / max(step_count, 1)
    score = avg_value * 0.7 + reward * 0.3  # mix NN eval + terminal outcome

    # Qualitative verdict
    if score > 0.5:
        verdict = "Excellent Attacking Tactic ⚽"
    elif score > 0.2:
        verdict = "Good Offensive Opportunity ✅"
    elif score > -0.1:
        verdict = "Neutral Tactical Choice ⚖️"
    else:
        verdict = "Risky / Defensive Tactic 🚫"

    print(f"\nTactic Evaluation Score: {score:.3f}")
    print(f"Verdict: {verdict}\n")
    return score, verdict


def compare_modes(model):
    from mcts.mcts import MCTS
    from tqdm import trange

    print("\nComparing MCTS modes (NN-only vs NN+Heuristic)...\n")
    def simulate(weight):
        env = MockFootballEnv()
        mcts = MCTS(model=model, sims=30, heuristic_weight=weight)
        state = env.reset()
        done = False
        total = 0
        while not done and env.t < 40:
            pi = mcts.run(state)
            action = max(pi, key=pi.get)
            state, reward, done = env.step(action)
            total += reward
        return total

    res_nn = [simulate(0.0) for _ in trange(10, desc="NN-only")]
    res_h = [simulate(0.7) for _ in trange(10, desc="NN+Heuristic")]
    print(f"\nAvg Score NN-only: {np.mean(res_nn):.2f}")
    print(f"Avg Score NN+Heuristic: {np.mean(res_h):.2f}\n")


def main():
    print("\n🏟️ FOOTBALL TACTICS EVALUATOR — AI + Heuristic + MCTS\n")
    model = load_trained_model()

    # Ask for user tactic input
    tactic_input = input("Enter a tactic (e.g., DRIBBLE PASS_RIGHT SHOOT): ").strip().upper()
    tactic_sequence = tactic_input.split()

    # Evaluate the user tactic
    evaluate_tactic(model, tactic_sequence)

    # Optionally, show comparison with normal MCTS play
    run_compare = input("\nCompare with full MCTS simulation? (y/n): ").lower()
    if run_compare == "y":
        compare_modes(model)

    print("\n✅ Tactical evaluation complete.\n")


if __name__ == "__main__":
    main()
