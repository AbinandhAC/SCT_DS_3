# ----------------------------------------
# Decision Tree Classifier - Bank Marketing Dataset
# ----------------------------------------

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# ----------------------------------------
# 1. Load Dataset
# ----------------------------------------
df = pd.read_csv("bank-full.csv", sep=';')

print("Dataset Loaded Successfully!")
print(df.head())

# ----------------------------------------
# 2. Encode Categorical Variables
# ----------------------------------------
le = LabelEncoder()

# Identify categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("\nCategorical Encoding Done!")
print(df.head())

# ----------------------------------------
# 3. Split Data into Features (X) and Target (y)
# ----------------------------------------
X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------
# 4. Train Decision Tree Classifier
# ----------------------------------------
clf = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    random_state=42
)

clf.fit(X_train, y_train)

print("\nModel Training Completed!")

# ----------------------------------------
# 5. Predictions & Evaluation
# ----------------------------------------
y_pred = clf.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ----------------------------------------
# 6. Visualize Decision Tree
# ----------------------------------------
plt.figure(figsize=(20, 10))
plot_tree(
    clf, 
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    fontsize=8
)
plt.show()
