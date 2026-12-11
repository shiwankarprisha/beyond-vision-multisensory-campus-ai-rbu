"""
Occupancy model (UCI Room Occupancy Estimation).
Standalone:  python train_occupancy.py Occupancy_Estimation.csv
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

if len(sys.argv) > 1:
    CSV = Path(sys.argv[1]).resolve()
    MODEL_DIR = CSV.parent / "models"
else:
    ROOT = Path(__file__).resolve().parent.parent
    CSV = ROOT / "data" / "iot" / "raw" / "occupancy" / "Occupancy_Estimation.csv"
    MODEL_DIR = ROOT / "iot" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load():
    df = pd.read_csv(CSV)
    df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.drop_duplicates()
    df["temp_avg"] = df[[f"S{i}_Temp" for i in range(1, 5)]].mean(axis=1)
    df["light_avg"] = df[[f"S{i}_Light" for i in range(1, 5)]].mean(axis=1)
    df["sound_avg"] = df[[f"S{i}_Sound" for i in range(1, 5)]].mean(axis=1)
    df["pir_any"] = ((df["S6_PIR"] + df["S7_PIR"]) > 0).astype(int)
    df["hour"] = df["timestamp"].dt.hour
    df["occupied"] = (df["Room_Occupancy_Count"] > 0).astype(int)
    return df


FEATURES = ["temp_avg", "light_avg", "sound_avg", "S5_CO2", "S5_CO2_Slope", "pir_any", "hour"]


def main():
    df = load()
    split = int(len(df) * 0.8)  # time-based split, random nahi
    train, test = df.iloc[:split], df.iloc[split:]
    print(f"Rows: {len(df):,} | train {len(train):,} | test {len(test):,}")
    print(f"Train: {train.timestamp.min()} -> {train.timestamp.max()}")
    print(f"Test : {test.timestamp.min()} -> {test.timestamp.max()}")
    print("Test mein occupied %:", round(test["occupied"].mean() * 100, 1))

    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    clf.fit(train[FEATURES], train["occupied"])
    pred = clf.predict(test[FEATURES])
    print("\n=== Occupied / Empty ===")
    print(classification_report(test["occupied"], pred,
                                target_names=["empty", "occupied"], digits=3))
    print("Confusion matrix:\n", confusion_matrix(test["occupied"], pred))

    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\nKaunsa sensor sabse important:\n", imp.round(3))

    cnt = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    cnt.fit(train[FEATURES], train["Room_Occupancy_Count"])
    pc = cnt.predict(test[FEATURES])
    print("\n=== People count (0-3) ===")
    print(classification_report(test["Room_Occupancy_Count"], pc, digits=3, zero_division=0))

    joblib.dump({"occupied": clf, "count": cnt, "features": FEATURES},
                MODEL_DIR / "occupancy_rf.pkl")
    print("Saved:", MODEL_DIR / "occupancy_rf.pkl")


if __name__ == "__main__":
    main()