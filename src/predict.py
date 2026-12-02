"""Load the trained model and classify messages."""
import sys
from functools import lru_cache

import joblib

from src.train import MODEL_PATH


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_PATH)


def classify(text: str) -> dict:
    """Return label ('spam'/'ham') and spam probability for one message."""
    model = load_model()
    spam_prob = float(model.predict_proba([text])[0][1])
    return {"label": "spam" if spam_prob >= 0.5 else "ham", "spam_probability": spam_prob}


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) or "Congratulations! You won a free prize. Click now!"
    print(classify(msg))
