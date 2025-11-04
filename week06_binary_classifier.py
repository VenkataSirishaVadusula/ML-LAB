"""
Binary classifier example using SVM. Uses breast cancer dataset if no CSV.
Usage: python week06_binary_classifier.py [data.csv]
"""
import sys
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn import datasets

def load(path=None):
    if path:
        df = pd.read_csv(path)
        return df.iloc[:,:-1], df.iloc[:,-1]
    d = datasets.load_breast_cancer()
    return pd.DataFrame(d.data, columns=d.feature_names), pd.Series(d.target)

if __name__ == "__main__":
    X,y = load(sys.argv[1] if len(sys.argv)>1 else None)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3, random_state=42)
    clf = SVC(probability=True)
    clf.fit(X_train,y_train)
    pred = clf.predict(X_test)
    prob = clf.predict_proba(X_test)[:,1]
    print("Accuracy:", accuracy_score(y_test, pred))
    try:
        print("AUC:", roc_auc_score(y_test, prob))
    except Exception as e:
        print("AUC calc failed:", e)
