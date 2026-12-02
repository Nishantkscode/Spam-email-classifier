from src.predict import classify
from src.train import MODEL_PATH, load_data, main


def setup_module(module):
    if not MODEL_PATH.exists():
        main()


def test_dataset_loads():
    df = load_data()
    assert len(df) > 4000
    assert set(df["target"].unique()) == {0, 1}


def test_spam_detected():
    assert classify("WINNER!! Claim your free prize now, call 09061701461 to collect")["label"] == "spam"


def test_ham_detected():
    assert classify("Ok, I will call you after the class. See you at home.")["label"] == "ham"


def test_probability_range():
    p = classify("hello")["spam_probability"]
    assert 0.0 <= p <= 1.0
