import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

st.set_page_config(page_title="UNSW-NB15 Intrusion Detection")
st.title("UNSW-NB15 Intrusion Detection")
st.caption("Regularized MLP, binary classification: Normal vs Attack.")


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    from tensorflow.keras.models import load_model
    model = load_model("artifacts/paper_mlp.keras")
    preprocessor = joblib.load("artifacts/preprocessor.joblib")
    return model, preprocessor


@st.cache_data(show_spinner="Scoring...")
def score(raw: bytes):
    model, preprocessor = load_artifacts()
    frame = pd.read_csv(io.BytesIO(raw))
    features = frame.drop(columns=["id", "attack_cat", "label"], errors="ignore")
    columns = list(preprocessor.feature_names_in_)
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    X = preprocessor.transform(features[columns]).astype("float32")
    return frame, model.predict(X, batch_size=2048, verbose=0).ravel()


try:
    load_artifacts()
except (FileNotFoundError, OSError, ValueError):
    st.error("Model files not found in artifacts/. Run nids_mlp.py first.")
    st.stop()

uploaded = st.file_uploader("Upload a UNSW-NB15 CSV", type="csv")
if uploaded is None:
    st.stop()

try:
    frame, probability = score(uploaded.getvalue())
except Exception as exc:
    st.error(str(exc))
    st.stop()

threshold = st.slider("Attack threshold", 0.0, 1.0, 0.5, 0.01)
predicted = (probability >= threshold).astype(int)

result = frame.copy()
result.insert(0, "attack_probability", probability)
result.insert(0, "prediction", np.where(predicted == 1, "Attack", "Normal"))

col1, col2 = st.columns(2)
col1.metric("Flows", f"{len(result):,}")
col2.metric("Flagged as attack", f"{predicted.sum():,}")

st.dataframe(
    result.sort_values("attack_probability", ascending=False).head(500),
    hide_index=True,
    use_container_width=True,
)
st.download_button("Download results", result.to_csv(index=False).encode("utf-8"),
                   "predictions.csv", "text/csv")

if "label" in frame and set(frame["label"].dropna().unique()) <= {0, 1}:
    y = frame["label"].astype(int)
    st.subheader("Evaluation")
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{accuracy_score(y, predicted):.4f}")
    cols[1].metric("Precision", f"{precision_score(y, predicted, zero_division=0):.4f}")
    cols[2].metric("Recall", f"{recall_score(y, predicted, zero_division=0):.4f}")
    cols[3].metric("F1", f"{f1_score(y, predicted, zero_division=0):.4f}")
    st.dataframe(
        pd.DataFrame(confusion_matrix(y, predicted, labels=[0, 1]),
                     index=["Actual Normal", "Actual Attack"],
                     columns=["Predicted Normal", "Predicted Attack"]),
        use_container_width=True,
    )