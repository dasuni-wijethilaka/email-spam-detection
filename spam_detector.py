# Email Spam Detection - Complete Machine Learning Project
# A beginner-friendly guide to building your first AI/ML project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ====================================================================
# STEP 1: DATA PREPARATION
# ====================================================================

print("🚀 BUILDING YOUR FIRST AI/ML PROJECT: EMAIL SPAM DETECTION")
print("=" * 60)

# For this tutorial, we'll create a sample dataset
# In real projects, you'd load data from files like CSV, JSON, etc.

# Sample email data (in practice, you'd use datasets from Kaggle or UCI ML Repository)
emails = [
    # Spam emails
    "URGENT! You've won $1000000! Click here now to claim your prize!",
    "Congratulations! You've been selected for a special offer. Act now!",
    "FREE MONEY! No questions asked! Send your bank details now!",
    "WINNER! You've won the lottery! Contact us immediately!",
    "Get rich quick! Make money from home! No experience needed!",
    "URGENT: Your account will be closed. Click here to verify now!",
    "Congratulations winner! Claim your iPhone now!",
    "Make money fast! Work from home! Guaranteed income!",
    "FREE GIFT! Limited time offer! Click now!",
    "URGENT: Security alert! Verify your account immediately!",
    
    # Ham (legitimate) emails
    "Hi, can we schedule a meeting for tomorrow at 2 PM?",
    "Thanks for your presentation. The quarterly report looks good.",
    "Reminder: Team lunch is scheduled for Friday at noon.",
    "Please review the attached document and send your feedback.",
    "The project deadline has been extended to next week.",
    "Your order has been shipped and will arrive tomorrow.",
    "Meeting notes from yesterday's discussion are attached.",
    "Happy birthday! Hope you have a wonderful day!",
    "The conference call is rescheduled to 3 PM today.",
    "Please find the updated schedule in the attachment.",
    "Thank you for your purchase. Your receipt is attached.",
    "The software update is available. Please install when convenient.",
    "Your appointment is confirmed for Monday at 10 AM.",
    "The weather forecast shows rain tomorrow. Drive safely.",
    "Your subscription renewal is due next month."
]

# Labels: 1 for spam, 0 for ham (legitimate)
labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # First 10 are spam
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Rest are ham

# Create a DataFrame (think of it as an Excel spreadsheet)
data = pd.DataFrame({
    'email': emails,
    'label': labels
})

print("\n📊 STEP 1: DATA EXPLORATION")
print("-" * 30)
print(f"Total emails in dataset: {len(data)}")
print(f"Spam emails: {sum(labels)}")
print(f"Ham (legitimate) emails: {len(labels) - sum(labels)}")
print("\nFirst few emails:")
print(data.head())

# ====================================================================
# STEP 2: DATA PREPROCESSING
# ====================================================================

print("\n🔧 STEP 2: DATA PREPROCESSING")
print("-" * 30)

# Convert text to lowercase and remove extra spaces
data['email_clean'] = data['email'].str.lower().str.strip()

print("Sample of cleaned emails:")
for i in range(3):
    print(f"Original: {data['email'].iloc[i]}")
    print(f"Cleaned:  {data['email_clean'].iloc[i]}")
    print()

# ====================================================================
# STEP 3: FEATURE EXTRACTION
# ====================================================================

print("\n🎯 STEP 3: FEATURE EXTRACTION (TEXT TO NUMBERS)")
print("-" * 50)

# Machine learning algorithms work with numbers, not text.
# We'll use TF-IDF (Term Frequency-Inverse Document Frequency)
# This converts text into numerical features based on word importance.

vectorizer = TfidfVectorizer(
    max_features=1000,  # Use top 1000 most important words
    stop_words='english',  # Remove common words like 'the', 'and', etc.
    ngram_range=(1, 2)  # Use single words and pairs of words
)

# Convert text to numbers
X = vectorizer.fit_transform(data['email_clean'])
y = data['label']

print(f"Shape of feature matrix: {X.shape}")
print("This means we have {} emails and {} features (words/phrases)".format(X.shape[0], X.shape[1]))

# Show some of the most important words/features
feature_names = vectorizer.get_feature_names_out()
print(f"\nSample features: {list(feature_names[:10])}")

# ====================================================================
# STEP 4: SPLIT DATA INTO TRAINING AND TESTING SETS
# ====================================================================

print("\n📊 STEP 4: SPLITTING DATA")
print("-" * 25)

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} emails")
print(f"Testing set: {X_test.shape[0]} emails")
print(f"Training spam ratio: {sum(y_train)/len(y_train):.2%}")
print(f"Testing spam ratio: {sum(y_test)/len(y_test):.2%}")

# ====================================================================
# STEP 5: TRAIN DIFFERENT MODELS
# ====================================================================

print("\n🤖 STEP 5: TRAINING DIFFERENT MODELS")
print("-" * 35)

# We'll try three different algorithms and compare them
models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
}

model_results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    model_results[name] = accuracy
    
    print(f"{name} Accuracy: {accuracy:.2%}")

# ====================================================================
# STEP 6: DETAILED EVALUATION OF BEST MODEL
# ====================================================================

print("\n📈 STEP 6: DETAILED MODEL EVALUATION")
print("-" * 35)

# Find the best performing model
best_model_name = max(model_results.keys(), key=lambda k: model_results[k])
best_model = models[best_model_name]

print(f"Best performing model: {best_model_name}")
print(f"Accuracy: {model_results[best_model_name]:.2%}")

# Make predictions with the best model
y_pred_best = best_model.predict(X_test)

# Detailed classification report
print(f"\nDetailed Performance Report for {best_model_name}:")
print(classification_report(y_test, y_pred_best, target_names=['Ham', 'Spam']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
print("\nConfusion Matrix:")
print("Predicted →")
print("Actual ↓   Ham  Spam")
print(f"Ham        {cm[0,0]:3}   {cm[0,1]:3}")
print(f"Spam       {cm[1,0]:3}   {cm[1,1]:3}")

# ====================================================================
# STEP 7: MAKE PREDICTIONS ON NEW EMAILS
# ====================================================================

print("\n🔮 STEP 7: MAKING PREDICTIONS ON NEW EMAILS")
print("-" * 40)

# Test emails to classify
test_emails = [
    "Congratulations! You've won a million dollars! Click here now!",
    "Hey, want to grab lunch tomorrow?",
    "URGENT: Your account needs immediate verification!",
    "The meeting is scheduled for 3 PM in conference room A.",
    "FREE MONEY! No strings attached! Send details now!"
]

# Process the new emails the same way as training data
test_emails_clean = [email.lower().strip() for email in test_emails]
test_features = vectorizer.transform(test_emails_clean)

# Make predictions
predictions = best_model.predict(test_features)
prediction_probs = best_model.predict_proba(test_features)

print("Predictions on new emails:")
print("-" * 50)
for i, email in enumerate(test_emails):
    pred_label = "SPAM" if predictions[i] == 1 else "HAM"
    confidence = max(prediction_probs[i]) * 100
    
    print(f"\nEmail: \"{email}\"")
    print(f"Prediction: {pred_label} (Confidence: {confidence:.1f}%)")

# ====================================================================
# STEP 8: UNDERSTANDING WHAT THE MODEL LEARNED
# ====================================================================

print("\n🧠 STEP 8: UNDERSTANDING WHAT THE MODEL LEARNED")
print("-" * 45)

if best_model_name == 'Logistic Regression':
    # Get feature importance for Logistic Regression
    feature_importance = best_model.coef_[0]
    feature_names = vectorizer.get_feature_names_out()
    
    # Top spam indicators (positive coefficients)
    spam_indices = np.argsort(feature_importance)[-10:]
    print("Top 10 words/phrases that indicate SPAM:")
    for idx in reversed(spam_indices):
        print(f"  '{feature_names[idx]}': {feature_importance[idx]:.3f}")
    
    print("\nTop 10 words/phrases that indicate HAM (legitimate):")
    ham_indices = np.argsort(feature_importance)[:10]
    for idx in ham_indices:
        print(f"  '{feature_names[idx]}': {feature_importance[idx]:.3f}")

# ====================================================================
# STEP 9: TIPS FOR IMPROVEMENT
# ====================================================================

print("\n💡 STEP 9: TIPS FOR IMPROVING YOUR MODEL")
print("-" * 40)
improvement_tips = [
    "1. Get more data - Larger datasets usually improve performance",
    "2. Better text preprocessing - Remove punctuation, handle contractions",
    "3. Feature engineering - Add email length, caps ratio, exclamation count",
    "4. Try different algorithms - SVM, Deep Learning (LSTM, BERT)",
    "5. Hyperparameter tuning - Optimize model parameters",
    "6. Cross-validation - More robust model evaluation",
    "7. Handle imbalanced data - Use SMOTE or class weights",
    "8. Advanced text features - Word embeddings, n-grams"
]

for tip in improvement_tips:
    print(tip)

print(f"\n🎉 CONGRATULATIONS! You've built your first AI/ML model!")
print("=" * 60)
print(f"Your {best_model_name} model achieved {model_results[best_model_name]:.1%} accuracy")
print("Keep practicing and experimenting to improve your skills!")

# ====================================================================
# BONUS: SAVE YOUR MODEL FOR FUTURE USE
# ====================================================================

print(f"\n💾 BONUS: SAVING YOUR MODEL")
print("-" * 25)
print("In real projects, you'd save your trained model like this:")
print("import joblib")
print("joblib.dump(best_model, 'spam_detector_model.pkl')")
print("joblib.dump(vectorizer, 'text_vectorizer.pkl')")
print("\nTo load later:")
print("loaded_model = joblib.load('spam_detector_model.pkl')")
print("loaded_vectorizer = joblib.load('text_vectorizer.pkl')")