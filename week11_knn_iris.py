"""
k-NN on Iris dataset, print correct and wrong predictions.
"""
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

iris = datasets.load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=42)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
pred = knn.predict(X_test)
correct = []
wrong = []
for i,p in enumerate(pred):
    if p == y_test[i]:
        correct.append((i, p, y_test[i]))
    else:
        wrong.append((i, p, y_test[i]))
print("Correct predictions count:", len(correct))
print("Wrong predictions count:", len(wrong))
print("\nSome wrong predictions (index, pred, true):")
print(wrong[:10])
