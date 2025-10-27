# ID3 Implementation
from id3 import Id3Estimator, export_text
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

data = load_iris()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = Id3Estimator()
model.fit(X_train, y_train)

tree_rules = export_text(model.tree_, feature_names=feature_names)
print(tree_rules)

y_pred = model.predict(X_test)
accuracy = (y_pred == y_test).mean()
print("Accuracy:", accuracy)

# Linear Regression Implementation
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 5, 4, 5])

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

print("Coefficient (Slope):", model.coef_[0])
print("Intercept:", model.intercept_)
print("R² Score:", model.score(X, y))

plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, y_pred, color='red', label='Regression Line')
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

# Logistic Regression Implementation
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

X = np.array([
    [1.2, 3.1],
    [2.0, 2.8],
    [3.1, 3.0],
    [4.5, 4.2],
    [5.0, 4.9],
    [6.2, 5.8]
])
y = np.array([0, 0, 0, 1, 1, 1])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predictions:", y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# C4.5 Implementation
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.datasets import load_iris

data = load_iris()
X, y = data.data, data.target
feature_names = data.feature_names

model = DecisionTreeClassifier(criterion='entropy')
model.fit(X, y)

print(export_text(model, feature_names=feature_names))

# Random Forest and AdaBoost Implementation
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

data = load_iris()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, criterion='entropy', max_depth=None, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))

base_estimator = DecisionTreeClassifier(max_depth=1)
ada_model = AdaBoostClassifier(estimator=base_estimator, n_estimators=50, learning_rate=1.0, random_state=42)
ada_model.fit(X_train, y_train)
y_pred_ada = ada_model.predict(X_test)
print("AdaBoost Accuracy:", accuracy_score(y_test, y_pred_ada))

# Perceptron AND Gate Implementation
from sklearn.linear_model import Perceptron
import numpy as np

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([0, 0, 0, 1])

model = Perceptron(max_iter=1000, eta0=0.1, random_state=42)
model.fit(X, y)

print("Predictions:", model.predict(X))
print("Actual Output:", y)
print("Weights:", model.coef_)
print("Bias:", model.intercept_)

# SVM Hard and Soft Margin Implementation
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

X = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [4, 5],
    [1, -1],
    [2, 0],
    [3, 1],
    [4, 2]
])
y = np.array([1, 1, 1, 1, -1, -1, -1, -1])

model_hard = svm.SVC(kernel='linear', C=1e6)
model_hard.fit(X, y)
print("Hard Margin Weights:", model_hard.coef_)
print("Hard Margin Bias:", model_hard.intercept_)

model_soft = svm.SVC(kernel='linear', C=1.0)
model_soft.fit(X, y)
print("Soft Margin Weights:", model_soft.coef_)
print("Soft Margin Bias:", model_soft.intercept_)

# SVM Kernels Implementation
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import pairwise_kernels

X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

def svm_linear(X, y, C=1):
    clf = SVC(kernel='linear', C=C)
    clf.fit(X, y)
    return clf

def svm_polynomial(X, y, degree=3, C=1):
    clf = SVC(kernel='poly', degree=degree, C=C, gamma='scale')
    clf.fit(X, y)
    return clf

def svm_rbf(X, y, C=1):
    clf = SVC(kernel='rbf', C=C, gamma='scale')
    clf.fit(X, y)
    return clf

def svm_sigmoid(X, y, C=1):
    clf = SVC(kernel='sigmoid', C=C, gamma='scale')
    clf.fit(X, y)
    return clf

def svm_exponential(X, y, gamma=1.0, C=1):
    def exponential_kernel(X1, X2):
        return pairwise_kernels(X1, X2, metric="laplacian", gamma=gamma)
    clf = SVC(kernel=exponential_kernel, C=C)
    clf.fit(X, y)
    return clf

def evaluate_and_plot(clf, X, y, title):
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.title(f"{title}\nAcc={acc:.2f}, Prec={prec:.2f}, Rec={rec:.2f}, F1={f1:.2f}")

kernels = {
    "Linear": svm_linear,
    "Polynomial (deg=3)": lambda X, y: svm_polynomial(X, y, degree=3),
    "Gaussian RBF": svm_rbf,
    "Sigmoid": svm_sigmoid,
    "Exponential": svm_exponential
}

plt.figure(figsize=(15, 10))
for i, (name, func) in enumerate(kernels.items(), 1):
    clf = func(X, y)
    plt.subplot(2, 3, i)
    evaluate_and_plot(clf, X, y, name)
plt.tight_layout()
plt.show()

# Naive Bayes Classifier Implementation
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X, y = make_classification(n_samples=500, n_features=2, n_redundant=0, n_informative=2, n_clusters_per_class=1, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    "GaussianNB": GaussianNB(),
    "MultinomialNB": MultinomialNB(),
    "BernoulliNB": BernoulliNB()
}

plt.figure(figsize=(15, 5))
for i, (name, model) in enumerate(models.items(), 1):
    if name != "GaussianNB":
        X_train_ = np.abs(X_train)
        X_test_ = np.abs(X_test)
    else:
        X_train_, X_test_ = X_train, X_test

    model.fit(X_train_, y_train)
    y_pred = model.predict(X_test_)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.subplot(1, 3, i)
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.3)
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.title(f"{name}\nAcc={acc:.2f}, Prec={prec:.2f}, Rec={rec:.2f}, F1={f1:.2f}")

plt.tight_layout()
plt.show()

# Clustering Implementation
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering, KMeans

X, _ = make_blobs(n_samples=300, centers=3, cluster_std=1.0, random_state=42)

models = {
    "Single Linkage (Hierarchical)": AgglomerativeClustering(n_clusters=3, linkage='single'),
    "Complete Linkage (Hierarchical)": AgglomerativeClustering(n_clusters=3, linkage='complete'),
    "K-Means": KMeans(n_clusters=3, random_state=42, n_init=10)
}

plt.figure(figsize=(15, 5))
for i, (name, model) in enumerate(models.items(), 1):
    y_pred = model.fit_predict(X)
    
    plt.subplot(1, 3, i)
    plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap=plt.cm.coolwarm, edgecolors='k', s=50)
    plt.title(name)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

plt.tight_layout()
plt.show()

#hierachical
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

X, _ = make_blobs(n_samples=8, centers=3, random_state=42, cluster_std=1.2)

methods = ['single', 'complete', 'average']

for method in methods:
    Z = linkage(X, method=method)  

    plt.figure(figsize=(6, 3))
    dendrogram(Z, labels=np.arange(1, len(X) + 1))
    plt.title(f"{method.capitalize()} Linkage Dendrogram")
    plt.xlabel("Data Points")
    plt.ylabel("Distance")
    plt.show()

    clusters = fcluster(Z, t=3, criterion='maxclust')
    print(f"{method.capitalize()} linkage cluster labels:", clusters)
