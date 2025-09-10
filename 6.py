import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Load small heart disease dataset
data = pd.read_csv("heart.csv")

X = data.drop(columns=['target'])
y = data['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train Gaussian Naive Bayes
model = GaussianNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ----------------------------
# Feature contribution (approx.)
# ----------------------------
print("\nFeature Contribution Analysis (means per class):")
mean_diff = abs(model.theta_[1] - model.theta_[0])
total_diff = sum(mean_diff)
contribution_percent = (mean_diff / total_diff) * 100

feature_contrib = pd.DataFrame({
    'Feature': X.columns,
    'Contribution (%)': contribution_percent
}).sort_values(by='Contribution (%)', ascending=False)
print(feature_contrib)
