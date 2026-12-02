# 📧 Spam Email Classifier

An AI-powered Spam Message Classification system built using Python, Machine Learning, and Natural Language Processing (NLP). It identifies whether a message is **Spam** or **Ham (Not Spam)** using TF-IDF vectorization and the Multinomial Naive Bayes algorithm.

## 🚀 Project Overview

This project demonstrates how machine learning and NLP techniques can be used to classify text messages automatically. It includes model training, prediction functionality, a Streamlit web interface, automated testing, and GitHub Actions integration.

## ✨ Features

- Spam and Ham message classification
- Natural Language Processing (NLP)
- TF-IDF text vectorization
- Multinomial Naive Bayes classification
- Model training and evaluation
- Command-line prediction support
- Interactive Streamlit web interface
- Automated testing using Pytest
- GitHub Actions continuous integration

## 🛠️ Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
- Joblib
- Pytest
- Git & GitHub

## 🧠 Machine Learning Model

The classifier follows this workflow:

1. Text preprocessing
2. TF-IDF feature extraction
3. Multinomial Naive Bayes classification
4. Spam or Ham prediction

**Model:** TF-IDF (Unigrams + Bigrams) → Multinomial Naive Bayes

**Dataset:** SMS Spam Collection (5,572 labelled messages)

**Reported accuracy:** Approximately 98% on a held-out test set.

## 📂 Project Structure

```text
Spam-email-classifier/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   └── sms.tsv
│
├── models/
│   └── spam_model.joblib
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── tests/
│   └── test_model.py
│
├── app.py
├── requirements.txt
├── README.md
└── LICENSE
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nishantkscode/Spam-email-classifier.git
```

### 2. Navigate to the project folder

```bash
cd Spam-email-classifier
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

### Train the model

```bash
python -m src.train
```

### Run prediction from the command line

```bash
python -m src.predict "You won a free prize, click now!"
```

### Launch the Streamlit application locally

```bash
streamlit run app.py
```

### Run automated tests

```bash
python -m pytest
```

## 📊 Model Evaluation

The model evaluation includes:

- Accuracy
- Precision
- Recall
- Confusion Matrix

## 🔮 Future Improvements

- Experiment with Logistic Regression and Linear SVM.
- Improve text preprocessing.
- Add confusion matrix visualizations.
- Explore larger email spam datasets.
- Improve model performance and generalization.

## 👨‍💻 Developer

**Nishant Kumar Sharma**

GitHub: [Nishantkscode](https://github.com/Nishantkscode)

## 📜 License

This project is licensed under the MIT License.

---

⭐ If you find this project useful, consider giving it a star!
