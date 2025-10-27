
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
"""
Machine Learning Plotting Functions & Statistical Measures Cheat Sheet
Complete collection of Python code examples for data visualization and statistical analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, ttest_ind, chi2_contingency, pearsonr
from sklearn.metrics import (mean_squared_error, r2_score, confusion_matrix, 
                           ConfusionMatrixDisplay, classification_report, 
                           roc_curve, auc, precision_recall_curve)
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.model_selection import learning_curve
from sklearn.svm import SVC

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

# =============================================================================
# I. STATISTICAL MEASURES IN MACHINE LEARNING
# =============================================================================

# 1. Basic Descriptive Statistics
def basic_descriptive_stats():
    """Calculate basic descriptive statistics"""
    print("=== BASIC DESCRIPTIVE STATISTICS ===")
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    
    print("Data:", data)
    print("Mean:", np.mean(data))
    print("Median:", np.median(data))
    print("Mode:", pd.Series(data).mode()[0])
    print("Standard Deviation:", np.std(data))
    print("Variance:", np.var(data))
    print("Range:", np.max(data) - np.min(data))
    print("Skewness:", pd.Series(data).skew())
    print("Kurtosis:", pd.Series(data).kurt())
    print()

# 2. Correlation & Covariance
def correlation_covariance_analysis():
    """Calculate correlation and covariance matrices"""
    print("=== CORRELATION & COVARIANCE ===")
    df = pd.DataFrame({
        'x': [1, 2, 3, 4, 5],
        'y': [2, 3, 4, 5, 6],
        'z': [5, 3, 2, 4, 1]
    })
    
    print("Correlation Matrix:")
    print(df.corr())
    print("\nCovariance Matrix:")
    print(df.cov())
    print()

# 3. Probability Distributions Visualization
def plot_probability_distributions():
    """Visualize normal distribution"""
    print("=== PROBABILITY DISTRIBUTIONS ===")
    data = np.random.normal(loc=0, scale=1, size=1000)
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data, kde=True, color='skyblue', bins=30)
    plt.title("Normal Distribution Visualization")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.show()

# 4. Statistical Tests
def statistical_tests():
    """Perform common statistical tests"""
    print("=== STATISTICAL TESTS ===")
    
    # Generate sample data
    np.random.seed(42)
    a = np.random.randn(100)
    b = np.random.randn(100) + 0.5
    
    # Two-sample t-test
    t_stat, p_val = ttest_ind(a, b)
    print(f"T-Test: t-statistic = {t_stat:.4f}, p-value = {p_val:.4f}")
    
    # Pearson Correlation
    corr, p = pearsonr(a, b)
    print(f"Pearson Correlation: r = {corr:.4f}, p-value = {p:.4f}")
    
    # Chi-square Test
    table = [[10, 20, 30], [6, 9, 17]]
    chi2, p, dof, exp = chi2_contingency(table)
    print(f"Chi-square: χ² = {chi2:.4f}, p-value = {p:.4f}, dof = {dof}")
    print()

# =============================================================================
# II. MACHINE LEARNING PLOTTING FUNCTIONS
# =============================================================================

# 1. Data Distribution Plots
def plot_data_distributions():
    """Create various data distribution plots"""
    print("=== DATA DISTRIBUTION PLOTS ===")
    data = np.random.normal(0, 1, 1000)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Histogram with KDE
    sns.histplot(data, bins=20, kde=True, ax=axes[0,0], color='lightblue')
    axes[0,0].set_title('Histogram with KDE')
    
    # Box plot
    sns.boxplot(x=data, ax=axes[0,1], color='lightgreen')
    axes[0,1].set_title('Box Plot')
    
    # Violin plot
    sns.violinplot(x=data, ax=axes[1,0], color='lightcoral')
    axes[1,0].set_title('Violin Plot')
    
    # KDE plot
    sns.kdeplot(data, ax=axes[1,1], color='purple', fill=True)
    axes[1,1].set_title('KDE Plot')
    
    plt.tight_layout()
    plt.show()

# 2. Relationship Plots
def plot_relationships():
    """Create plots showing relationships between variables"""
    print("=== RELATIONSHIP PLOTS ===")
    
    # Create sample dataframe
    df = pd.DataFrame({
        'x': np.arange(1, 51),
        'y': np.arange(1, 51) + np.random.normal(0, 5, 50),
        'z': np.random.randn(50) * 10 + 25,
        'category': np.random.choice(['A', 'B', 'C'], 50)
    })
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Scatter plot
    sns.scatterplot(x='x', y='y', data=df, ax=axes[0,0])
    axes[0,0].set_title('Scatter Plot')
    
    # Line plot
    sns.lineplot(x='x', y='y', data=df, ax=axes[0,1])
    axes[0,1].set_title('Line Plot')
    
    # Pair plot (simplified version)
    sns.scatterplot(x='x', y='z', hue='category', data=df, ax=axes[1,0])
    axes[1,0].set_title('Multi-dimensional Scatter Plot')
    
    # Heatmap
    corr_matrix = df[['x', 'y', 'z']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=axes[1,1])
    axes[1,1].set_title('Correlation Heatmap')
    
    plt.tight_layout()
    plt.show()

# 3. Model Evaluation Plots - Regression
def plot_regression_evaluation():
    """Create regression model evaluation plots"""
    print("=== REGRESSION EVALUATION PLOTS ===")
    
    # Sample data
    y_true = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
    y_pred = [2.8, 5.1, 6.9, 9.3, 10.8, 12.5, 14.9, 16.7, 18.8, 20.5]
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.7, s=100)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--', linewidth=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title('Regression: Actual vs Predicted')
    plt.grid(True, alpha=0.3)
    
    # Add metrics to plot
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    plt.text(0.05, 0.95, f'MSE: {mse:.3f}\nR²: {r2:.3f}', 
             transform=plt.gca().transAxes, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
    
    plt.show()

# 4. Model Evaluation Plots - Classification
def plot_classification_evaluation():
    """Create classification model evaluation plots"""
    print("=== CLASSIFICATION EVALUATION PLOTS ===")
    
    # Sample classification data
    y_true = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0]
    y_pred = [0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0]
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues', ax=ax1)
    ax1.set_title('Confusion Matrix')
    
    # ROC Curve
    y_true_binary = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y_scores = np.array([0.1, 0.3, 0.4, 0.8, 0.2, 0.6, 0.15, 0.7, 0.65, 0.25])
    
    fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
    roc_auc = auc(fpr, tpr)
    
    ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve')
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print classification report
    print("Classification Report:")
    print(classification_report(y_true, y_pred))

# 5. Precision-Recall Curve
def plot_precision_recall_curve():
    """Create precision-recall curve"""
    print("=== PRECISION-RECALL CURVE ===")
    
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y_scores = np.array([0.1, 0.3, 0.4, 0.8, 0.2, 0.6, 0.15, 0.7, 0.65, 0.25])
    
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, marker='.')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True, alpha=0.3)
    plt.show()

# 6. Feature Importance Plot
def plot_feature_importance():
    """Plot feature importance from tree-based models"""
    print("=== FEATURE IMPORTANCE PLOT ===")
    
    # Sample data
    X = pd.DataFrame({
        'age': [25, 32, 47, 51, 62, 29, 35, 42, 55, 68],
        'income': [40, 52, 60, 80, 90, 45, 55, 65, 75, 85],
        'credit_score': [5, 7, 8, 9, 10, 6, 7, 8, 9, 8],
        'employment_years': [2, 5, 10, 15, 20, 3, 6, 8, 12, 25]
    })
    y = [0, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    # Plot feature importance
    importances = model.feature_importances_
    features = X.columns
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(features, importances, color='lightseagreen')
    plt.xlabel('Feature Importance')
    plt.title('Random Forest Feature Importance')
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for bar, importance in zip(bars, importances):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{importance:.3f}', ha='left', va='center')
    
    plt.tight_layout()
    plt.show()

# 7. Clustering Visualization
def plot_clustering():
    """Visualize clustering results"""
    print("=== CLUSTERING VISUALIZATION ===")
    
    # Generate sample data
    X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=4, random_state=42)
    y_kmeans = kmeans.fit_predict(X)
    
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='viridis', s=50, alpha=0.8)
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                s=200, c='red', marker='X', label='Centroids')
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('K-Means Clustering Results')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# 8. Learning Curve Plot
def plot_learning_curve():
    """Plot learning curve for model evaluation"""
    print("=== LEARNING CURVE ===")
    
    # Generate sample data
    X, y = make_blobs(n_samples=1000, centers=2, random_state=42)
    
    # Calculate learning curve
    train_sizes, train_scores, test_scores = learning_curve(
        SVC(), X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10)
    )
    
    # Calculate mean and standard deviation
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    
    # Plot learning curves
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
    plt.plot(train_sizes, test_mean, 'o-', color='red', label='Cross-validation score')
    
    # Add shaded area for standard deviation
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='red')
    
    plt.xlabel('Training Examples')
    plt.ylabel('Score')
    plt.title('Learning Curve')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.show()

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("MACHINE LEARNING PLOTTING & STATISTICS CHEAT SHEET")
    print("=" * 50)
    
    # Run statistical functions
    basic_descriptive_stats()
    correlation_covariance_analysis()
    statistical_tests()
    
    # Run plotting functions (comment out if you don't want all plots to display at once)
    plot_probability_distributions()
    plot_data_distributions()
    plot_relationships()
    plot_regression_evaluation()
    plot_classification_evaluation()
    plot_precision_recall_curve()
    plot_feature_importance()
    plot_clustering()
    plot_learning_curve()
    
    print("All examples completed!")
