import pandas as pd
import math

# Function to calculate entropy
def entropy(column):
    values = column.unique()
    entropy_val = 0
    for v in values:
        p = len(column[column == v]) / len(column)
        entropy_val -= p * math.log2(p)
    return entropy_val

# Function to calculate Information Gain
def info_gain(data, feature, target):
    total_entropy = entropy(data[target])
    values = data[feature].unique()
    weighted_entropy = 0
    for v in values:
        subset = data[data[feature] == v]
        weighted_entropy += (len(subset)/len(data)) * entropy(subset[target])
    return total_entropy - weighted_entropy

# ID3 Algorithm
def id3(data, features, target):
    # If all values are same → return that value
    if len(data[target].unique()) == 1:
        return data[target].iloc[0]

    # If no features left → return majority class
    if len(features) == 0:
        return data[target].mode()[0]

    # Select feature with highest information gain
    gains = [info_gain(data, f, target) for f in features]
    best_feature = features[gains.index(max(gains))]

    tree = {best_feature: {}}

    # Split the tree based on feature values
    for v in data[best_feature].unique():
        subset = data[data[best_feature] == v]
        new_features = [f for f in features if f != best_feature]
        subtree = id3(subset, new_features, target)
        tree[best_feature][v] = subtree

    return tree

# Function to classify a new sample
def classify(sample, tree):
    feature = list(tree.keys())[0]
    value = sample[feature]
    result = tree[feature].get(value)
    if isinstance(result, dict):
        return classify(sample, result)
    else:
        return result


if __name__ == "__main__":
    # Load dataset from CSV
    data = pd.read_csv("enjoysport.csv")

    print("Training Data:\n", data, "\n")

    features = list(data.columns[:-1])
    target = "EnjoySport"

    # Build tree
    tree = id3(data, features, target)
    print("Decision Tree:\n", tree, "\n")

    # Classify a new sample
    sample = {'Sky':'Sunny', 'Temp':'Warm', 'Humidity':'High', 'Wind':'Strong', 'Water':'Warm', 'Forecast':'Same'}
    print("Classifying sample:", sample)
    print("Prediction:", classify(sample, tree))
