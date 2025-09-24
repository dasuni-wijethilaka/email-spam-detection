# 📧 Email Spam Detection – Machine Learning Project

A **beginner-friendly machine learning project** that demonstrates how to build a complete **email spam detection system** from scratch using Python. This project walks through the entire ML pipeline, from **data preparation** to **training models**, **evaluating performance**, and **making predictions** on new emails.

---

## 🚀 Project Overview

This project aims to classify emails as **Spam** or **Ham (Legitimate)** using natural language processing (NLP) techniques and machine learning algorithms.
We use a **sample dataset** of spam and ham emails, transform the text into numerical features with **TF-IDF Vectorization**, and train multiple ML models to compare performance.

The project is implemented in **9 simple steps**:

1. **Data Preparation** – Create and explore a dataset of spam/ham emails
2. **Data Preprocessing** – Clean and normalize the text
3. **Feature Extraction** – Convert text to numbers with TF-IDF
4. **Train/Test Split** – Split dataset into training and testing sets
5. **Model Training** – Train Naive Bayes, Logistic Regression, and Random Forest
6. **Model Evaluation** – Compare accuracy and detailed classification reports
7. **Predictions** – Classify new unseen emails
8. **Model Explainability** – Understand important words contributing to spam/ham
9. **Improvement Tips** – Ideas to improve the model

---

## 🛠️ Technologies Used

* **Python 3**
* **Pandas** – Data handling
* **NumPy** – Numerical computations
* **Matplotlib / Seaborn** – Visualization
* **Scikit-learn** – ML models & evaluation metrics

  * `TfidfVectorizer`
  * `MultinomialNB`
  * `LogisticRegression`
  * `RandomForestClassifier`


## ▶️ How to Run the Project

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/email-spam-detection.git
   cd email-spam-detection
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the script**

   ```bash
   python spam_detection.py
   ```

