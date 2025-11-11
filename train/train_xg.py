# train/train_xg.py
"""
Train an xG model using a shots CSV (if present) or build synthetic shots.
Saves model to models/xg_model.pkl
Run:
  .venv\Scripts\activate
  python train\train_xg.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import joblib

OUT_DIR = "models"
MODEL_PATH = os.path.join(OUT_DIR, "xg_model.pkl")
DATA_PATH = "data/statsbomb_shots.csv"  # if you have shot-level CSV, put it here

def make_synthetic_shots(n=6000):
    rows = []
    for _ in range(n):
        x = np.random.uniform(0, 100)
        y = np.random.uniform(0, 50)
        distance = np.sqrt((100-x)**2 + (y-25)**2)
        angle = abs(y-25) / 25.0
        pressure = np.random.choice([0,1], p=[0.7,0.3])
        body = np.random.choice([0,1], p=[0.92,0.08])
        # simple rule-based probability
        prob = max(0.01, 0.7*(1 - distance/120.0)*(1 - 0.3*pressure)*(1 - 0.2*body))
        is_goal = float(np.random.rand() < prob)
        rows.append([x,y,distance,angle,pressure,body,is_goal])
    df = pd.DataFrame(rows, columns=["x","y","distance","angle","pressure","body","is_goal"])
    return df

def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        if "distance" not in df.columns:
            df["distance"] = ((100-df["x"])**2 + (df["y"]-25)**2)**0.5
        if "angle" not in df.columns:
            df["angle"] = abs(df["y"] - 25.0) / 25.0
        if "pressure" not in df.columns:
            df["pressure"] = 0
        if "body" not in df.columns:
            df["body"] = 0
        df = df[["x","y","distance","angle","pressure","body","is_goal"]]
        return df
    else:
        print("No shots CSV found at data/statsbomb_shots.csv — creating synthetic shots dataset.")
        return make_synthetic_shots()

def train_and_save():
    df = load_data()
    X = df[["x","y","distance","angle","pressure","body"]].values
    y = df["is_goal"].values
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_val)[:,1]
    auc = roc_auc_score(y_val, preds)
    print(f"xG training done. Validation AUC: {auc:.4f}")
    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved xG model to {MODEL_PATH}")
    return MODEL_PATH

if __name__ == "__main__":
    train_and_save()
