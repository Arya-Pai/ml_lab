import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# -------------------------------
# 1. Load dataset (CSV format)
# -------------------------------
# Example CSV: 'text','label'
# Hello how are you,positive
# I am sad today,negative
# What a great day,positive
# This is terrible,negative

data = pd.read_csv("sample.csv")

print("Dataset:\n", data.head(), "\n")

# -------------------------------
# 2. Split into train and test
# -------------------------------
X = data['text']
y = data['label']

# Convert text into features using Bag-of-Words
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()
X = cv.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# -------------------------------
# 3. Train Naive Bayes Classifier
# -------------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -------------------------------
# 4. Predictions
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 5. Evaluation Metrics
# -------------------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='weighted'))
print("Recall:", recall_score(y_test, y_pred, average='weighted'))
print("F1 Score:", f1_score(y_test, y_pred, average='weighted'))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
