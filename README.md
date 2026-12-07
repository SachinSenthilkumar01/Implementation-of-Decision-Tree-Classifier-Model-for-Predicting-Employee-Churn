# Implementation of Decision Tree Classifier Model for Predicting Employee Churn
SACHIN S.B
212225040353

## AIM
To write a Python program to implement the Decision Tree Classifier Model for predicting employee churn.

## EQUIPMENTS REQUIRED
1. **Hardware:** Personal Computer (PC)
2. **Software:** Anaconda – Python 3.7 Installation
3. **Platform:** Jupyter Notebook

## ALGORITHM
1. Load the employee churn dataset using the Pandas library.
2. Preprocess the dataset by converting categorical variables into numerical values using one-hot encoding.
3. Separate the dataset into independent variables (X) and dependent variable (y).
4. Split the dataset into training and testing sets using the `train_test_split()` function.
5. Create a Decision Tree Classifier using the `DecisionTreeClassifier()` function.
6. Train the model using the training dataset.
7. Predict employee churn using the testing dataset.
8. Evaluate the model performance by calculating its accuracy using `accuracy_score()`.
9. Visualize the trained Decision Tree using the `plot_tree()` function.

## PROGRAM

```python
"""
Program to implement the Decision Tree Classifier Model
for Predicting Employee Churn.

Developed by: RONALD ROSHAN AR
Register Number: 212224060222
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# Load the employee churn dataset
data = pd.read_csv("Employee.csv")

# Preprocess the dataset
data = pd.get_dummies(data, drop_first=True)

# Separate independent and dependent variables
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the Decision Tree Classifier
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Predict employee churn
y_pred = model.predict(X_test)

# Calculate model accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Visualize the Decision Tree
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    filled=True
)

plt.show()
```

## OUTPUT

The program is executed successfully, and the Decision Tree Classifier model generates the prediction accuracy and visual representation of the decision tree.

![Decision Tree Classifier Output](https://github.com/user-attachments/assets/fec98976-af12-408f-9ee4-63b01815f032)

## RESULT

Thus, the Python program to implement the Decision Tree Classifier Model for Predicting Employee Churn was successfully written and executed, and the model accuracy was evaluated using the testing dataset.
