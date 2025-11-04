"""
Locally Weighted Regression (LWLR) for 1D data.
Usage: python week12_lwr.py  (displays a matplotlib plot)
"""
import numpy as np
import matplotlib.pyplot as plt

def lwlr_predict(x_query, X, y, tau):
    # X: (n,1), add bias
    Xb = np.column_stack([np.ones(len(X)), X])
    predictions = []
    for xq in x_query:
        weights = np.exp(-((X - xq)**2) / (2 * tau**2)).flatten()
        W = np.diag(weights)
        theta = np.linalg.pinv(Xb.T @ W @ Xb) @ Xb.T @ W @ y
        xq_b = np.array([1, xq])
        predictions.append(xq_b.dot(theta))
    return np.array(predictions)

if __name__ == "__main__":
    # synthetic data
    np.random.seed(0)
    X = np.linspace(-3,3,40).reshape(-1,1)
    y = np.sin(X).ravel() + 0.2 * np.random.randn(X.shape[0])
    x_query = np.linspace(-3,3,200)
    for tau in [0.1, 0.3, 1.0]:
        y_pred = lwlr_predict(x_query, X, y, tau)
        plt.plot(x_query, y_pred, label=f'tau={tau}')
    plt.scatter(X, y, color='k', s=20, label='data')
    plt.legend()
    plt.title("Locally Weighted Regression (LWR)")
    plt.show()
