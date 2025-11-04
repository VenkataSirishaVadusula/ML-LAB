"""
Logistic regression demo. CSV last column target (binary).
Usage: python week05_logistic_regression.py [data.csv]
"""
import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn import datasets

def load(path=None):
    if path:
        df = pd.read_csv(path)
        return df.iloc[:,:-1], df.iloc[:,-1]
    d = datasets.load_breast_cancer()
    return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target)

if __name__ == "__main__":
    X, y = load(sys.argv[1] if len(sys.argv)>1 else None)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25, random_state=1)
    clf = LogisticRegression(max_iter=5000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Report:\n", classification_report(y_test, preds))
