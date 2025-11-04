"""
Decision tree (ID3-like via sklearn with entropy). Reads CSV (last column target) or uses iris.
Usage: python week03_id3.py [data.csv]
"""
import sys
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn import datasets

def load_data(path=None):
    if path:
        df = pd.read_csv(path)
        X = df.iloc[:,:-1]
        y = df.iloc[:,-1]
    else:
        iris = datasets.load_iris()
        X = pd.DataFrame(iris.data, columns=iris.feature_names)
        y = pd.Series(iris.target)
    return X, y

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv)>1 else None
    X, y = load_data(path)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3, random_state=1)
    clf = DecisionTreeClassifier(criterion='entropy', random_state=1)
    clf.fit(X_train, y_train)
    print("Decision tree rules:\n")
    try:
        print(export_text(clf, feature_names=list(X.columns)))
    except Exception:
        print("Tree export failed (maybe many features).")
    print("\nTest accuracy:", clf.score(X_test, y_test))
    # classify a new sample interactively
    print("\nClassify sample input (comma-separated) or press Enter to skip:")
    s = input().strip()
    if s:
        vals = list(map(float, s.split(',')))
        pred = clf.predict([vals])
        print("Prediction:", pred[0])
