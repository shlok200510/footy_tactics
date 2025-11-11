# train/train_model.py
"""
Optimized PVNet Training Script
- Adds class balancing for actions
- Normalizes rewards
- Uses averaged loss per sample
- Tracks accuracy trends
- Saves training_curve.png
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
from models.policy_value_net import PolicyValueNet
from env.mock_env import ACTIONS

DATA_PATH = "data/statsbomb_train.csv"
SAVE_PATH = "models/policy_value_trained.pth"


# -----------------------------
# Load and preprocess dataset
# -----------------------------
def load_dataset(csv_path):
    df = pd.read_csv(csv_path)
    required = [
        "ball_x", "ball_y",
        "player0_x", "player0_y",
        "player1_x", "player1_y",
        "to_play", "action", "reward"
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in dataset")

    # Features
    X = df[[
        "ball_x", "ball_y",
        "player0_x", "player0_y",
        "player1_x", "player1_y",
        "to_play"
    ]].values.astype(np.float32)

    # Encode actions
    le = LabelEncoder()
    y_action = le.fit_transform(df["action"])
    if set(ACTIONS) - set(le.classes_):
        print("⚠️ Some actions missing in dataset; adding missing classes.")
        le.classes_ = np.array(sorted(list(set(ACTIONS) | set(le.classes_))))

    # Normalize reward values for stability
    y_reward = df["reward"].values.astype(np.float32)
    y_reward = (y_reward - np.mean(y_reward)) / (np.std(y_reward) + 1e-8)

    return X, y_action, y_reward, le


# -----------------------------
# Training function
# -----------------------------
def train_model(X, y_action, y_reward, le, epochs=30, batch_size=128, lr=0.005):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PolicyValueNet(state_dim=7, action_dim=len(ACTIONS)).to(device)

    # Compute class weights to balance action distribution
    cw = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_action),
        y=y_action
    )
    cw_tensor = torch.tensor(cw, dtype=torch.float32, device=device)

    loss_policy = nn.CrossEntropyLoss(weight=cw_tensor)
    loss_value = nn.MSELoss()

    opt = optim.Adam(model.parameters(), lr=lr)

    # Convert to tensors
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_action_tensor = torch.tensor(y_action, dtype=torch.long, device=device)
    y_value_tensor = torch.tensor(y_reward, dtype=torch.float32, device=device)

    losses = []
    accuracies = []

    print(f"Training on device: {device.upper()} | Samples: {len(X_tensor)}")

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tensor))
        total_loss = 0.0

        for i in range(0, len(X_tensor), batch_size):
            idx = perm[i:i + batch_size]
            xb = X_tensor[idx]
            ya = y_action_tensor[idx]
            yr = y_value_tensor[idx]

            logp, v = model(xb)
            lp_loss = loss_policy(logp, ya)
            v_loss = loss_value(v, yr)
            loss = lp_loss + 0.5 * v_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            # Average loss per sample
            total_loss += loss.item() * len(idx) / len(X_tensor)

        # Evaluate accuracy on a random sample (up to 20k)
        model.eval()
        with torch.no_grad():
            eval_idx = np.random.choice(len(X_tensor), size=min(20000, len(X_tensor)), replace=False)
            x_eval = X_tensor[eval_idx]
            y_eval = y_action_tensor[eval_idx]
            logp_eval, _ = model(x_eval)
            preds = logp_eval.argmax(dim=1)
            acc = (preds == y_eval).float().mean().item()

        losses.append(total_loss)
        accuracies.append(acc)

        print(f"Epoch {epoch:02d}/{epochs} | Loss: {total_loss:.4f} | Accuracy: {acc:.3f}")

    # Save model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\n✅ Model saved to {SAVE_PATH}")

    # Plot training curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), losses, label='Training Loss', linewidth=2)
    plt.plot(range(1, epochs + 1), accuracies, label='Accuracy', linewidth=2, color='orange')
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("PVNet Training Progress")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_curve.png")
    plt.close()
    print("📊 Saved training curve to training_curve.png")

    return model


# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    X, y_action, y_reward, le = load_dataset(DATA_PATH)
    print(f"Loaded dataset: {len(X)} samples")

    # Use random subset for faster training
    subset_size = 100_000
    if len(X) > subset_size:
        idx = np.random.choice(len(X), size=subset_size, replace=False)
        X, y_action, y_reward = X[idx], y_action[idx], y_reward[idx]
        print(f"Using random subset of {subset_size} samples for fast training")

    model = train_model(X, y_action, y_reward, le, epochs=20)

