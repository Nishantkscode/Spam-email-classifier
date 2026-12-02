"""Streamlit web app for the Spam Email Classifier."""
import streamlit as st

from src.predict import classify
from src.train import MODEL_PATH, main as train_model

st.set_page_config(page_title="Spam Email Classifier", page_icon="📧")

if not MODEL_PATH.exists():  # first run on a fresh deployment
    with st.spinner("Training model for the first time..."):
        train_model()

st.title("📧 Spam Email Classifier")
st.write("Paste an email or SMS message and the model will tell you if it looks like spam. "
         "Built with TF-IDF + Naive Bayes (scikit-learn).")

examples = {
    "Spam example": "WINNER!! You have been selected for a free $1000 prize. Reply now to claim!",
    "Normal example": "Hey, are we still meeting for lunch tomorrow at 1pm?",
}
choice = st.selectbox("Load an example (optional)", ["—"] + list(examples))
default = examples.get(choice, "")
text = st.text_area("Message", value=default, height=150)

if st.button("Check message", type="primary"):
    if not text.strip():
        st.warning("Please enter a message first.")
    else:
        result = classify(text)
        prob = result["spam_probability"]
        if result["label"] == "spam":
            st.error(f"🚨 SPAM  (confidence {prob:.1%})")
        else:
            st.success(f"✅ NOT SPAM  (spam probability {prob:.1%})")
        st.progress(prob, text=f"Spam probability: {prob:.1%}")
