import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# 1. Generate a sample dataset
# -------------------------------
np.random.seed(42)

# X: input values
X = np.linspace(0, 10, 20)

# Y: target values (linear + small non-linear component + noise)
Y = 2 * X + np.sin(X) + np.random.normal(0, 1, 20)

# Add bias term (intercept) for regression
X_b = np.c_[np.ones(X.shape[0]), X]  # shape: (n_samples, 2)

# -------------------------------
# 2. Locally Weighted Linear Regression function
# -------------------------------
def lwlr_predict(x_query, X, Y, tau=0.5):
    """
    Predict the output at x_query using Locally Weighted Regression.
    
    Parameters:
    x_query : float  -> the point where prediction is required
    X       : 2D array -> input features with bias term
    Y       : 1D array -> output values
    tau     : float -> bandwidth parameter controlling locality
    
    Returns:
    float -> predicted value at x_query
    """
    m = X.shape[0]  # number of data points
    W = np.eye(m)   # weight matrix (diagonal)

    # Compute weights based on distance to query point
    for i in range(m):
        diff = x_query - X[i, 1]  # X[i,1] is the feature value
        W[i, i] = np.exp(-(diff ** 2) / (2 * tau ** 2))

    # Compute weighted linear regression coefficients: theta = (X^T W X)^-1 X^T W Y
    theta = np.linalg.pinv(X.T @ W @ X) @ X.T @ W @ Y

    # Prediction at x_query
    x_vec = np.array([1, x_query])  # include bias term
    return x_vec @ theta

# -------------------------------
# 3. Predict for multiple points to plot curve
# -------------------------------
X_plot = np.linspace(0, 10, 100)
Y_plot = np.array([lwlr_predict(x, X_b, Y, tau=0.5) for x in X_plot])

# -------------------------------
# 4. Plot original points and regression curve
# -------------------------------
plt.figure(figsize=(8, 5))
plt.scatter(X, Y, color='red', label='Data points')
plt.plot(X_plot, Y_plot, color='blue', label='LWLR curve')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Locally Weighted Regression (Non-Parametric)')
plt.legend()
plt.show()
