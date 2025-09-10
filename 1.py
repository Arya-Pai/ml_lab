import pandas as pd

def findS_algorithm(data):
    # Separate features and target
    X = data.iloc[:, :-1].values   # feature set
    y = data.iloc[:, -1].values    # target

    # Initialize hypothesis with the first positive example
    hypothesis = None
    for i in range(len(y)):
        if y[i].lower() == "yes":   # assuming "Yes" = positive class
            hypothesis = X[i].copy()
            print(f"Initial hypothesis from first positive example: {hypothesis}")
            break

    # Generalize hypothesis for all other positive examples
    for i in range(len(y)):
        if y[i].lower() == "yes":
            for j in range(len(hypothesis)):
                if hypothesis[j] != X[i][j]:
                    hypothesis[j] = "?"
            print(f"Hypothesis updated after example {i+1}: {hypothesis}")

    return hypothesis


if __name__ == "__main__":
    # Read dataset from CSV
    data = pd.read_csv("training.csv")

    print("Training Data:")
    print(data)

    final_hypothesis = findS_algorithm(data)
    print("\nFinal Hypothesis (Most Specific):")
    print(final_hypothesis)
