import pandas as pd

def candidate_elimination(data):
    X = data.iloc[:, :-1].values   # features
    y = data.iloc[:, -1].values    # target (Yes/No)

    num_attributes = X.shape[1]

    # Start with most specific hypothesis S and most general hypothesis G
    S = ["0"] * num_attributes
    G = [["?"] * num_attributes]

    print(f"Initial S: {S}")
    print(f"Initial G: {G}\n")

    for i, example in enumerate(X):
        if y[i].lower() == "yes":   # Positive example
            # Update S to be consistent with this example
            for j in range(num_attributes):
                if S[j] == "0":
                    S[j] = example[j]
                elif S[j] != example[j]:
                    S[j] = "?"

            # Remove from G any hypothesis inconsistent with this example
            G = [g for g in G if all(g[j] == "?" or g[j] == example[j] for j in range(num_attributes))]

            print(f"Positive Example {i+1}: {example}")
            print(f"S: {S}")
            print(f"G: {G}\n")

        else:   # Negative example
            new_G = []
            for g in G:
                for j in range(num_attributes):
                    if g[j] == "?":
                        for val in set(X[:, j]):
                            if val != example[j]:
                                new_hypothesis = g.copy()
                                new_hypothesis[j] = val
                                if all(S[k] == "?" or new_hypothesis[k] == "?" or S[k] == new_hypothesis[k] for k in range(num_attributes)):
                                    new_G.append(new_hypothesis)
            G = new_G

            print(f"Negative Example {i+1}: {example}")
            print(f"S: {S}")
            print(f"G: {G}\n")

    return S, G


if __name__ == "__main__":
    # Read dataset from CSV
    data = pd.read_csv("training.csv")

    print("Training Data:")
    print(data, "\n")

    S, G = candidate_elimination(data)

    print("Final Specific Boundary S:")
    print(S)
    print("\nFinal General Boundary G:")
    print(G)
