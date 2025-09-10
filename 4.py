import numpy as np

# Activation function (Sigmoid)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of Sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Training dataset (XOR problem for simplicity)
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

# Labels
y = np.array([[0],
              [1],
              [1],
              [0]])

# Set seed for reproducibility
np.random.seed(1)

# Initialize weights randomly
input_layer_neurons = 2
hidden_layer_neurons = 2
output_neurons = 1

weights_input_hidden = np.random.uniform(size=(input_layer_neurons, hidden_layer_neurons))
weights_hidden_output = np.random.uniform(size=(hidden_layer_neurons, output_neurons))

# Learning rate
lr = 0.5

# Train the network
for epoch in range(10000):
    # Forward pass
    hidden_input = np.dot(X, weights_input_hidden)
    hidden_output = sigmoid(hidden_input)   # a1

    final_input = np.dot(hidden_output, weights_hidden_output)
    final_output = sigmoid(final_input)     # a2

    # Error
    error = y - final_output
    loss = np.mean(np.square(error))   # MSE loss

    # Backpropagation
    d_output = error * sigmoid_derivative(final_output)
    error_hidden = d_output.dot(weights_hidden_output.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # Update weights
    weights_hidden_output += hidden_output.T.dot(d_output) * lr
    weights_input_hidden += X.T.dot(d_hidden) * lr

    # Debug print every 1000 epochs (and at epoch 1)
    if epoch % 1000 == 0 or epoch == 1:
        print(f"\nEpoch {epoch}")
        print("Hidden layer output (a1):\n", hidden_output)
        print("Final output (a2):\n", final_output)
        print("Error:\n", error)
        print("Loss:", loss)

# Test
print("\nPredicted Output after training:")
print(final_output)
