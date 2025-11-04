"""
Simple ANN (1 hidden layer) with backprop from scratch for binary classification (sigmoid).
"""
import numpy as np

def sigmoid(x): return 1/(1+np.exp(-x))
def sigmoid_deriv(x): return sigmoid(x)*(1-sigmoid(x))

class SimpleNN:
    def __init__(self, nx, nh):
        self.W1 = np.random.randn(nx, nh) * 0.1
        self.b1 = np.zeros((1, nh))
        self.W2 = np.random.randn(nh, 1) * 0.1
        self.b2 = np.zeros((1,1))
    def fit(self, X, y, lr=0.1, epochs=1000):
        for _ in range(epochs):
            z1 = X.dot(self.W1) + self.b1
            a1 = sigmoid(z1)
            z2 = a1.dot(self.W2) + self.b2
            a2 = sigmoid(z2)
            loss = a2 - y.reshape(-1,1)
            dW2 = a1.T.dot(loss) / len(X)
            db2 = loss.mean(axis=0)
            d1 = (loss.dot(self.W2.T)) * a1 * (1-a1)
            dW1 = X.T.dot(d1) / len(X)
            db1 = d1.mean(axis=0)
            self.W2 -= lr * dW2; self.b2 -= lr * db2
            self.W1 -= lr * dW1; self.b1 -= lr * db1
    def predict(self, X):
        a1 = sigmoid(X.dot(self.W1) + self.b1)
        a2 = sigmoid(a1.dot(self.W2) + self.b2)
        return (a2 >= 0.5).astype(int).flatten()

if __name__ == "__main__":
    # synthetic dataset (XOR-like separable)
    np.random.seed(1)
    N = 200
    X = np.random.randn(N,2)
    y = (X[:,0] + X[:,1] > 0).astype(int)
    nn = SimpleNN(nx=2, nh=5)
    nn.fit(X,y, lr=0.5, epochs=2000)
    preds = nn.predict(X)
    print("Accuracy:", (preds==y).mean())
