# 📧 Spam Email Classifier

🚀 **Live Demo:** [Try Spam Email Classifier](https://spam-email-classifier-nks.streamlit.app/)

💻 **GitHub Repository:** [View Source Code](https://github.com/Nishantkscode/Spam-email-classifier)

An AI-powered Spam Message Classification system built using **Python, Machine Learning, and Natural Language Processing (NLP)**. It identifies whether a message is **Spam** or **Ham (Not Spam)** using TF-IDF vectorization and the Multinomial Naive Bayes algorithm.

---

## 🚀 Project Overview

The Spam Email Classifier is a machine learning project designed to automatically identify unwanted or spam messages.

It uses Natural Language Processing (NLP) techniques to process text messages, extract meaningful features, and classify them into two categories:

- **Spam:** Unwanted or suspicious messages.
- **Ham:** Genuine or legitimate messages.

The project includes model training, prediction functionality, an interactive Streamlit web interface, automated testing, and GitHub Actions integration.

## ✨ Features

- 📧 Spam and Ham message classification.
- 🧠 Machine Learning-based text classification.
- 🔤 Natural Language Processing (NLP).
- 📊 TF-IDF text vectorization.
- 🤖 Multinomial Naive Bayes classification.
- ⚙️ Model training and evaluation.
- 💻 Command-line prediction support.
- 🌐 Interactive Streamlit web application.
- 🧪 Automated testing using Pytest.
- 🔄 GitHub Actions continuous integration.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Natural Language Processing:** NLP
- **Feature Extraction:** TF-IDF Vectorization
- **Classification Algorithm:** Multinomial Naive Bayes
- **Web Framework:** Streamlit
- **Model Serialization:** Joblib
- **Testing:** Pytest
- **Version Control:** Git and GitHub

## 🧠 Machine Learning Model

The classifier follows this workflow:

1. Text preprocessing.
2. TF-IDF feature extraction.
3. Multinomial Naive Bayes classification.
4. Spam or Ham prediction.

**Model Pipeline:**

TF-IDF (Unigrams + Bigrams) → Multinomial Naive Bayes

### Dataset

The project uses the **SMS Spam Collection Dataset**, containing 5,572 labelled messages.

The dataset includes two categories:

- Spam messages
- Ham (legitimate) messages

### Model Performance

- **Reported Accuracy:** Approximately 98%.
- **Feature Extraction:** TF-IDF.
- **Classification Algorithm:** Multinomial Naive Bayes.
- **Evaluation:** Held-out test set.

*Note: The reported accuracy is based on the project's existing evaluation results. Actual performance may vary depending on the data and evaluation conditions.*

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
├── LICENSE
└── .gitignore
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone https://github.com/Nishantkscode/Spam-email-classifier.git
```

### 2. Navigate to the project directory

```bash
cd Spam-email-classifier
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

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

### Train the Machine Learning Model

```bash
python -m src.train
```

### Run Prediction from the Command Line

```bash
python -m src.predict "You won a free prize, click now!"
```

### Launch the Streamlit Application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

## 🧪 Testing

Run the automated test suite using:

```bash
python -m pytest
```

The project also includes GitHub Actions for automated testing whenever changes are pushed to the repository.

## 📊 Model Evaluation

The model evaluation includes:

- Accuracy
- Precision
- Recall
- Confusion Matrix

These metrics help evaluate how effectively the classifier identifies spam and legitimate messages.

## ⚙️ How It Works

1. **Input:** The user enters a text message into the application.
2. **Preprocessing:** The message is prepared for machine learning classification.
3. **Feature Extraction:** TF-IDF converts the text into numerical features.
4. **Classification:** Multinomial Naive Bayes predicts the message category.
5. **Output:** The application displays whether the message is Spam or Ham.

## ⚠️ Limitations

- The model is trained using the SMS Spam Collection dataset rather than an email-specific dataset.
- Classification accuracy may vary with new or unfamiliar messages.
- Some legitimate messages may be classified as spam and vice versa.
- The model may not recognize every type of modern spam message.

## 🔮 Future Improvements

- Experiment with Logistic Regression and Linear SVM.
- Improve text preprocessing techniques.
- Add confusion matrix visualizations.
- Explore larger email spam datasets.
- Improve model performance and generalization.
- Explore additional NLP techniques.

## 👨‍💻 Developer

**Nishant Kumar Sharma**

GitHub: [Nishantkscode](https://github.com/Nishantkscode)

## 📜 License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

---

⭐ If you find this project useful, consider giving it a star!
