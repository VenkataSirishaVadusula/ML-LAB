"""
Linear regression demo. CSV should have last column as target.
Usage: python week04_linear_regression.py [data.csv]
"""
import sys
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn import datasets

def load(path=None):
    if path:
        df = pd.read_csv(path)
        return df.iloc[:,:-1], df.iloc[:,-1]
    d = datasets.load_diabetes()
    return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target)

if __name__ == "__main__":
    X, y = load(sys.argv[1] if len(sys.argv)>1 else None)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=0)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred = lr.predict(X_test)
    print("MSE:", mean_squared_error(y_test, pred))
    print("R2:", r2_score(y_test, pred))
    print("Coefficients:", lr.coef_)
