# ================================
# IMPORT REQUIRED LIBRARIES
# ================================

import numpy as np                  # Numerical computations
import pandas as pd                 # Data handling using DataFrames
import seaborn as sns               # Data visualization
import matplotlib.pyplot as plt     # Plotting graphs

from sklearn.datasets import load_iris
# Loads the built-in Iris dataset from scikit-learn

from sklearn.model_selection import train_test_split
# Used to split the dataset into training and testing sets

from sklearn.preprocessing import StandardScaler
# Used to standardize features so they lie within a similar range

from sklearn.linear_model import LogisticRegression
# Logistic Regression model (supervised learning classifier)

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# Used to evaluate model performance


# ================================
# LOAD THE IRIS DATASET
# ================================

iris = load_iris()
# Loads the Iris dataset into a dictionary-like object

X = pd.DataFrame(iris.data, columns=iris.feature_names)
# Feature matrix (independent variables)
# Contains sepal length, sepal width, petal length, petal width

y = pd.Series(iris.target, name="species")
# Target variable (dependent variable)
# Contains numeric class labels: 0, 1, 2


# ================================
# MAP NUMERIC LABELS TO SPECIES NAMES
# ================================

species_map = dict(zip(range(3), iris.target_names))
# Creates a mapping:
# 0 -> setosa
# 1 -> versicolor
# 2 -> virginica

y = y.map(species_map)
# Replaces numeric labels with actual species names


# ================================
# COMBINE FEATURES AND TARGET FOR VISUALIZATION
# ================================

df = pd.concat([X, y], axis=1)
# Combines feature data and target labels into one DataFrame
# axis=1 means column-wise concatenation


# ================================
# DATA VISUALIZATION
# ================================

sns.pairplot(df, hue='species')
# Pairwise scatter plots for all features
# Different colors represent different species

plt.show()


plt.figure(figsize=(8, 5))
sns.heatmap(
    df.drop('species', axis=1).corr(),
    annot=True,
    cmap='coolwarm'
)
# Heatmap showing correlation between features
# Red indicates strong positive correlation
# Blue indicates weak or negative correlation

plt.show()


# ================================
# SPLIT DATA INTO TRAINING AND TESTING SETS
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
# 80% data used for training
# 20% data used for testing
# random_state ensures reproducibility


# ================================
# FEATURE SCALING
# ================================

scaler = StandardScaler()
# Creates a StandardScaler object

X_train_scaled = scaler.fit_transform(X_train)
# Fits scaler on training data and transforms it

X_test_scaled = scaler.transform(X_test)
# Transforms test data using the same scaling parameters


# ================================
# TRAIN LOGISTIC REGRESSION MODEL
# ================================

model = LogisticRegression()
# Initializes Logistic Regression classifier
# Logistic Regression is suitable for multi-class classification

model.fit(X_train_scaled, y_train)
# Trains the model using scaled training data


# ================================
# MODEL PREDICTION
# ================================

y_pred = model.predict(X_test_scaled)
# Predicts species labels for test data


# ================================
# MODEL EVALUATION
# ================================

print(confusion_matrix(y_test, y_pred))
# Confusion matrix shows correct vs incorrect predictions

print(classification_report(y_test, y_pred))
# Displays precision, recall, f1-score for each class

print("Accuracy Score:", accuracy_score(y_test, y_pred))
# Displays overall accuracy of the model
