import json, glob, pandas as pd, numpy as np, os
from tqdm import tqdm

# Paths
RAW_PATH = r"C:\Users\shlok\Downloads\open-data-master\open-data-master\data\events"  # <- update if needed
OUT_PATH = "data/statsbomb_train.csv"

# Define which event types we care about
ACTIONS_MAP = {
    "Pass": "PASS_RIGHT",
    "Dribble": "DRIBBLE",
    "Shot": "SHOOT",
    "Ball Recovery": "HOLD",
    "Clearance": "CLEAR"
}

def load_events():
    all_rows = []
    files = glob.glob(os.path.join(RAW_PATH, "*.json"))
    print(f"Found {len(files)} event files")
    for fpath in tqdm(files):
        with open(fpath, "r", encoding="utf-8") as f:
            events = json.load(f)
        for ev in events:
            typ = ev.get("type", {}).get("name", "")
            if typ not in ACTIONS_MAP: 
                continue
            loc = ev.get("location", [50, 25])
            if loc is None or len(loc) < 2: 
                continue
            # Basic reward logic: +1 for goals, +0.5 for completed passes near box
            reward = 0.0
            if typ == "Shot":
                if "shot" in ev and ev["shot"]["outcome"]["name"] == "Goal":
                    reward = 1.0
            elif typ == "Pass":
                if "pass" in ev and ev["pass"].get("outcome", {}).get("name", "") == "Complete":
                    reward = 0.3 if loc[0] > 70 else 0.1
            elif typ == "Dribble":
                reward = 0.2
            elif typ == "Clearance":
                reward = -0.1

            all_rows.append({
                "ball_x": loc[0],
                "ball_y": loc[1],
                "player0_x": loc[0] - np.random.uniform(2, 5),
                "player0_y": loc[1],
                "player1_x": loc[0] + np.random.uniform(2, 5),
                "player1_y": loc[1],
                "to_play": 0,
                "action": ACTIONS_MAP[typ],
                "reward": reward
            })
    return pd.DataFrame(all_rows)

if __name__ == "__main__":
    df = load_events()
    print(f"Collected {len(df)} tactical samples.")
    os.makedirs("data", exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"✅ Saved processed dataset to {OUT_PATH}")
    print(df.head())
