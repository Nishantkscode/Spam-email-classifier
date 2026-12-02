# 📧 Spam Email Classifier

A beginner-friendly **Artificial Intelligence / Machine Learning** project that detects spam messages
using **Natural Language Processing (NLP)**. It includes training code, a prediction CLI, a web app,
automated tests and GitHub Actions CI.

- **Model:** TF-IDF (unigrams + bigrams) → Multinomial Naive Bayes
- **Dataset:** SMS Spam Collection (5,572 labelled messages, in `data/sms.tsv`)
- **Accuracy:** ~98% on a held-out test set
- **Web app:** Streamlit

## Project structure

```
spam-email-classifier/
├── app.py                   # Streamlit web app
├── data/sms.tsv             # dataset (label <TAB> text)
├── models/spam_model.joblib # trained model (auto-created if missing)
├── src/
│   ├── train.py             # training + evaluation
│   └── predict.py           # classify() function + CLI
├── tests/test_model.py      # pytest tests
├── .github/workflows/ci.yml # runs tests on every push
├── requirements.txt
└── LICENSE
```

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m src.train             # train and evaluate
python -m src.predict "You won a free prize, click now!"   # CLI
streamlit run app.py            # web app at http://localhost:8501
python -m pytest                # run tests
```

## Push to GitHub

1. Create a new empty repository on GitHub (e.g. `spam-email-classifier`).
2. In this folder run:

```bash
git init
git add .
git commit -m "Initial commit: spam email classifier"
git branch -M main
git remote add origin https://github.com/<your-username>/spam-email-classifier.git
git push -u origin main
```

The **CI** workflow runs automatically under the repository's *Actions* tab.

## Deploy live (free)

GitHub Pages only hosts static sites, so a Python app needs a host. Streamlit Community Cloud is free and connects directly to GitHub:

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → choose your repository, branch `main`, main file `app.py`.
3. Click **Deploy**. You get a public URL like `https://<your-app>.streamlit.app`.
4. Add that link to your repo's README and About section.

## How it works

1. **Vectorize:** TF-IDF turns each message into numeric word-importance features (stop words removed).
2. **Classify:** Naive Bayes estimates the probability that the message is spam from those features.
3. **Evaluate:** accuracy, confusion matrix, precision and recall on 20% held-out data.

## Ideas to improve

- Try Logistic Regression or Linear SVM and compare scores
- Add a confusion-matrix chart to the app
- Train on a real email dataset (e.g. Enron or SpamAssassin)

## License

MIT
