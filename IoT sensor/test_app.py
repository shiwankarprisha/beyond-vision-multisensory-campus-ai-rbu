"""Manual + CSV tester for occupancy_rf.pkl. Does not retrain."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "occupancy_rf.pkl"
LOCAL_CSV = ROOT / "Occupancy_Estimation.csv"

REQUIRED_CSV_COLS = [
    "Date",
    "Time",
    "S1_Temp",
    "S2_Temp",
    "S3_Temp",
    "S4_Temp",
    "S1_Light",
    "S2_Light",
    "S3_Light",
    "S4_Light",
    "S1_Sound",
    "S2_Sound",
    "S3_Sound",
    "S4_Sound",
    "S5_CO2",
    "S5_CO2_Slope",
    "S6_PIR",
    "S7_PIR",
    "Room_Occupancy_Count",
]

DEFAULTS = {
    "temp_avg": 25.5,
    "light_avg": 20.0,
    "sound_avg": 0.1,
    "S5_CO2": 450.0,
    "S5_CO2_Slope": 0.0,
    "pir_any": False,
    "hour": 12,
}

PRESETS = {
    "Empty room (night)": {
        "temp_avg": 24.6,
        "light_avg": 0.0,
        "sound_avg": 0.04,
        "S5_CO2": 390.0,
        "S5_CO2_Slope": 0.0,
        "pir_any": False,
        "hour": 2,
    },
    "Lecture in progress": {
        "temp_avg": 26.8,
        "light_avg": 180.0,
        "sound_avg": 1.8,
        "S5_CO2": 950.0,
        "S5_CO2_Slope": 2.5,
        "pir_any": True,
        "hour": 11,
    },
    "Just left": {
        "temp_avg": 26.2,
        "light_avg": 8.0,
        "sound_avg": 0.12,
        "S5_CO2": 820.0,
        "S5_CO2_Slope": -3.5,
        "pir_any": False,
        "hour": 17,
    },
}


st.set_page_config(page_title="Occupancy model tester", layout="wide")
st.title("Occupancy model tester")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "Model not found at models/occupancy_rf.pkl. "
        "Run `python train_occupancy.py Occupancy_Estimation.csv` first."
    )
    st.stop()

bundle = load_bundle()
clf_occ = bundle["occupied"]
clf_cnt = bundle["count"]
FEATURES = list(bundle["features"])


def apply_preset(name: str):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def init_inputs():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def make_feature_row() -> pd.DataFrame:
    row = {
        "temp_avg": float(st.session_state.temp_avg),
        "light_avg": float(st.session_state.light_avg),
        "sound_avg": float(st.session_state.sound_avg),
        "S5_CO2": float(st.session_state.S5_CO2),
        "S5_CO2_Slope": float(st.session_state.S5_CO2_Slope),
        "pir_any": int(bool(st.session_state.pir_any)),
        "hour": int(st.session_state.hour),
    }
    return pd.DataFrame([row], columns=FEATURES)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_CSV_COLS if c not in df.columns]
    if missing:
        st.error(f"CSV is missing required columns: {missing}")
        st.stop()
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["Date"] + " " + out["Time"])
    out = out.sort_values("timestamp").reset_index(drop=True)
    out = out.drop_duplicates()
    out["temp_avg"] = out[[f"S{i}_Temp" for i in range(1, 5)]].mean(axis=1)
    out["light_avg"] = out[[f"S{i}_Light" for i in range(1, 5)]].mean(axis=1)
    out["sound_avg"] = out[[f"S{i}_Sound" for i in range(1, 5)]].mean(axis=1)
    out["pir_any"] = ((out["S6_PIR"] + out["S7_PIR"]) > 0).astype(int)
    out["hour"] = out["timestamp"].dt.hour
    out["occupied"] = (out["Room_Occupancy_Count"] > 0).astype(int)
    return out


init_inputs()
tab_manual, tab_csv = st.tabs(["Manual test", "Test on CSV"])

with tab_manual:
    st.subheader("Feature inputs")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.button(
            "Empty room (night)",
            on_click=apply_preset,
            args=("Empty room (night)",),
            use_container_width=True,
        )
    with p2:
        st.button(
            "Lecture in progress",
            on_click=apply_preset,
            args=("Lecture in progress",),
            use_container_width=True,
        )
    with p3:
        st.button(
            "Just left",
            on_click=apply_preset,
            args=("Just left",),
            use_container_width=True,
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.slider("temp_avg (°C)", 24.0, 30.0, key="temp_avg")
        st.slider("light_avg", 0.0, 300.0, key="light_avg")
        st.slider("sound_avg", 0.0, 4.0, key="sound_avg")
    with c2:
        st.slider("S5_CO2 (ppm)", 300.0, 1300.0, key="S5_CO2")
        st.slider("S5_CO2_Slope", -7.0, 9.0, key="S5_CO2_Slope")
    with c3:
        st.checkbox("Motion detected", key="pir_any")
        st.slider("hour", 0, 23, key="hour")

    if st.button("Predict", type="primary"):
        X = make_feature_row()
        occ_pred = int(clf_occ.predict(X)[0])
        occ_proba = clf_occ.predict_proba(X)[0]
        occ_classes = list(clf_occ.classes_)
        p_occ = float(occ_proba[occ_classes.index(1)]) if 1 in occ_classes else 0.0
        p_empty = float(occ_proba[occ_classes.index(0)]) if 0 in occ_classes else 0.0

        label = "Occupied" if occ_pred == 1 else "Empty"
        conf = p_occ if occ_pred == 1 else p_empty
        st.markdown(f"## {label}")
        st.caption(f"Probability of this class: **{conf:.1%}**  ·  P(occupied) = {p_occ:.1%}")

        cnt_pred = int(clf_cnt.predict(X)[0])
        st.metric("Predicted people count", cnt_pred)

        cnt_proba = clf_cnt.predict_proba(X)[0]
        prob_df = pd.DataFrame(
            {"people": [str(c) for c in clf_cnt.classes_], "probability": cnt_proba}
        )
        fig = px.bar(prob_df, x="people", y="probability", title="Count model class probabilities")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

with tab_csv:
    st.subheader("Evaluate on a CSV")
    uploaded = st.file_uploader("Upload Occupancy_Estimation.csv", type=["csv"])
    use_local = False
    if LOCAL_CSV.exists() or Path("Occupancy_Estimation.csv").exists():
        use_local = st.checkbox("Use the local file", value=uploaded is None)

    pct = st.slider("Test on the last X% of the data", 5, 50, 20)

    src = None
    if uploaded is not None and not use_local:
        src = uploaded
    elif use_local:
        src = LOCAL_CSV if LOCAL_CSV.exists() else Path("Occupancy_Estimation.csv")

    if src is None:
        st.info("Upload a CSV or check “Use the local file” if Occupancy_Estimation.csv is present.")
    else:
        raw = pd.read_csv(src)
        df = preprocess(raw)
        n = len(df)
        take = max(1, int(round(n * pct / 100.0)))
        test = df.iloc[-take:].copy()  # time-based tail; never shuffle
        st.caption(f"Using last {pct}% → {len(test):,} / {n:,} rows  ({test['timestamp'].min()} → {test['timestamp'].max()})")

        X = test[FEATURES]
        y = test["occupied"].astype(int)
        pred = clf_occ.predict(X)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy_score(y, pred):.3f}")
        m2.metric("Precision (occupied)", f"{precision_score(y, pred, pos_label=1, zero_division=0):.3f}")
        m3.metric("Recall (occupied)", f"{recall_score(y, pred, pos_label=1, zero_division=0):.3f}")
        m4.metric("F1 (occupied)", f"{f1_score(y, pred, pos_label=1, zero_division=0):.3f}")

        cm = confusion_matrix(y, pred, labels=[0, 1])
        fig_cm = px.imshow(
            cm,
            x=["Empty", "Occupied"],
            y=["Empty", "Occupied"],
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion matrix",
            labels={"x": "Predicted", "y": "Actual"},
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        fig_line = go.Figure()
        fig_line.add_trace(
            go.Scatter(x=test["timestamp"], y=y, name="Actual occupied", mode="lines")
        )
        fig_line.add_trace(
            go.Scatter(x=test["timestamp"], y=pred, name="Predicted occupied", mode="lines")
        )
        fig_line.update_layout(
            title="Actual vs predicted occupied over time",
            yaxis_title="occupied (0/1)",
            xaxis_title="timestamp",
        )
        st.plotly_chart(fig_line, use_container_width=True)

        miss = test.loc[y.values != pred, ["timestamp", "light_avg", "sound_avg", "S5_CO2"]].copy()
        miss["actual"] = y.values[y.values != pred]
        miss["predicted"] = pred[y.values != pred]
        st.write(f"Misclassified rows: {len(miss):,} (showing up to 50)")
        st.dataframe(miss.head(50), use_container_width=True)

        imp = pd.DataFrame(
            {
                "feature": FEATURES,
                "importance": clf_occ.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        fig_imp = px.bar(imp, x="feature", y="importance", title="Occupied model feature importances")
        st.plotly_chart(fig_imp, use_container_width=True)
