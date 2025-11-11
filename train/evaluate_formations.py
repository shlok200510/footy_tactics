# train/evaluate_formations.py
"""
Formation Evaluation Simulation
--------------------------------
Compares tactical performance (average rewards) between different formations
using the trained Policy-Value Net (PVNet) + heuristic + xG integration.

Each formation defines player positioning; the model simulates multiple
possessions and computes the average tactical reward.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from env.mock_env import MockFootballEnv, ACTIONS
from models.policy_value_net import PolicyValueNet
from models.xg_wrapper import compute_xg_from_state

# -------------------------------------------------------------------------
# ⚽ FORMATION DEFINITIONS (simplified: x,y coordinates for field layout)
# -------------------------------------------------------------------------
FORMATIONS = {
    "4-3-3": [
        (10, 20), (10, 30), (15, 15), (15, 35),   # defenders
        (40, 15), (40, 25), (40, 35),             # midfielders
        (60, 15), (60, 25), (60, 35)              # forwards
    ],
    "3-5-2": [
        (10, 20), (10, 25), (10, 30),             # defenders
        (30, 10), (30, 20), (30, 25), (30, 30), (30, 40),  # midfielders
        (55, 20), (55, 30)                        # forwards
    ],
    "4-4-2": [
        (10, 15), (10, 25), (10, 35), (10, 45),   # defenders
        (30, 15), (30, 25), (30, 35), (30, 45),   # midfielders
        (55, 25), (55, 35)                        # forwards
    ]
}

# -------------------------------------------------------------------------
# ⚙️ LOAD TRAINED MODELS
# -------------------------------------------------------------------------
PV_MODEL_PATH = "models/policy_value_trained.pth"
device = "cuda" if torch.cuda.is_available() else "cpu"

policy_value_net = PolicyValueNet(state_dim=7, action_dim=len(ACTIONS)).to(device)
policy_value_net.load_state_dict(torch.load(PV_MODEL_PATH, map_location=device))
policy_value_net.eval()


# -------------------------------------------------------------------------
# 🧠 SIMULATION FUNCTION FOR ONE FORMATION
# -------------------------------------------------------------------------
def evaluate_formation(formation_name, n_matches=10):
    env = MockFootballEnv()
    rewards = []

    print(f"\n⚽ Evaluating Formation: {formation_name}")

    for match in range(n_matches):
        # Reset environment and apply random player positions from formation
        state = env.reset()
        formation = FORMATIONS[formation_name]

        # Choose random player from the formation as the ball carrier
        p0x, p0y = formation[np.random.randint(0, len(formation))]
        # Random opponent
        p1x, p1y = np.random.uniform(0, 100), np.random.uniform(0, 50)

        # Set state: [ball_x, ball_y, player0_x, player0_y, player1_x, player1_y, to_play]
        env.state = np.array([env.ball_x, env.ball_y, p0x, p0y, p1x, p1y, 0])

        done = False
        total_reward = 0.0

        while not done:
            # Get neural network output for current state
            state_tensor = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
            logp, v = policy_value_net(state_tensor)
            probs = torch.exp(logp).detach().cpu().numpy().flatten()
            action_idx = np.argmax(probs)
            action = ACTIONS[action_idx]

            # Step in environment
            next_state, reward, done = env.step(action)
            total_reward += reward
            env.state = next_state

        rewards.append(total_reward)
        print(f"  Match {match+1}: Reward = {total_reward:.3f}")

    avg_reward = np.mean(rewards)
    print(f"✅ Avg Reward for {formation_name}: {avg_reward:.3f}")
    return avg_reward


# -------------------------------------------------------------------------
# 🏆 FORMATION COMPARISON FUNCTION
# -------------------------------------------------------------------------
def compare_formations():
    results = {}
    for form in FORMATIONS.keys():
        results[form] = evaluate_formation(form)

    print("\n=== Formation Comparison Results ===")
    for f, r in results.items():
        print(f"{f:10s} | Avg Reward: {r:.3f}")

    best = max(results, key=results.get)
    print(f"\n🏆 Best Formation Based on Simulation: {best} (Avg Reward {results[best]:.3f})")

    # Plot bar chart for visualization
    plt.figure(figsize=(6, 4))
    plt.bar(results.keys(), results.values(), color=["skyblue", "lightcoral", "lightgreen"])
    plt.title("Formation Performance Comparison")
    plt.ylabel("Average Reward")
    plt.xlabel("Formation")
    plt.tight_layout()
    plt.savefig("formation_comparison.png")
    plt.show()


# -------------------------------------------------------------------------
# 🚀 MAIN EXECUTION
# -------------------------------------------------------------------------
if __name__ == "__main__":
    compare_formations()
