import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("iris.csv")

X = data.drop(columns=['species'])
y = data['species']

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)


# Train k-NN with more neighbors (k=5)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", conf_matrix)

# Print correct and wrong predictions
print("\nCorrect predictions:")
for true, pred, features in zip(y_test, y_pred, X_test.values):
    if true == pred:
        print(f"Features: {features}, True: {true}, Predicted: {pred}")

print("\nWrong predictions:")
for true, pred, features in zip(y_test, y_pred, X_test.values):
    if true != pred:
        print(f"Features: {features}, True: {true}, Predicted: {pred}")
