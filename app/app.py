from pathlib import Path
import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.joblib"

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered",
)

st.title("📩 SMS Spam Detector")
st.write(
    "Enter an SMS message and the trained Machine Learning model "
    "will classify it as Spam or Ham."
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.warning(
        "Model file not found. Run `python -m src.train` from the "
        "project root before launching this app."
    )
else:
    message = st.text_area(
        "SMS message",
        placeholder="Example: Congratulations! You have won a prize...",
        height=140,
    )

    if st.button("Classify message", type="primary", use_container_width=True):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            prediction = int(model.predict([message])[0])
            if prediction == 1:
                st.error("Prediction: SPAM")
            else:
                st.success("Prediction: HAM (Normal message)")

            # Only some classifiers (e.g. Logistic Regression) give probabilities.
            if hasattr(model, "predict_proba"):
                spam_probability = float(model.predict_proba([message])[0][1])
                st.progress(spam_probability, text=f"Spam probability: {spam_probability:.1%}")

            st.caption(
                "This is an automated model prediction, not a guarantee "
                "that a message or link is safe."
            )

st.divider()
st.caption("Course project • NLP + TF-IDF + Machine Learning")
