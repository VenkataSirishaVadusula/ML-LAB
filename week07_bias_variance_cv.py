"""
Estimate bias & variance empirically via repeated sampling (regression), remove duplicates and cross-validation demo.
Usage: python week07_bias_variance_cv.py
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error

def bias_variance(model, X, y, n_rounds=30, sample_size=0.7):
    preds = []
    X = np.array(X); y = np.array(y)
    for _ in range(n_rounds):
        idx = np.random.choice(len(X), int(sample_size*len(X)), replace=True)
        model.fit(X[idx], y[idx])
        preds.append(model.predict(X))
    preds = np.array(preds)
    avg_pred = preds.mean(axis=0)
    bias2 = np.mean((avg_pred - y)**2)
    variance = np.mean(np.var(preds, axis=0))
    return bias2, variance

if __name__ == "__main__":
    X,y = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=1)
    model = DecisionTreeRegressor(max_depth=5)
    b2,v = bias_variance(model, X, y)
    print("Estimated bias^2:", b2, "Variance:", v)
    # remove duplicates demo
    import pandas as pd
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    df['y']=y
    print("Original rows:", len(df))
    df2 = df.drop_duplicates()
    print("After removing duplicates:", len(df2))
    # cross-validation
    scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
    print("CV MSE (5-fold):", -scores.mean())
