
# Customer Purchase Prediction using Logistic Regression

# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Display project title
print("Customer Purchase Prediction Project")
print("Libraries imported successfully!")

# Create customer dataset

# Input feature 1: Customer age
age = [22, 25, 28, 30, 32, 35, 38, 40, 42, 45,
       48, 50, 52, 55, 58]

# Input feature 2: Customer annual salary
salary = [
    20000, 25000, 30000, 35000, 40000,
    45000, 50000, 55000, 60000, 65000,
    70000, 75000, 80000, 85000, 90000
]

# Target variable:
# 0 = Customer did not purchase
# 1 = Customer purchased
purchased = [0, 0, 0, 0, 0, 0, 0, 1, 0, 1,
             1, 1, 1, 1, 1]

# Create DataFrame
data = pd.DataFrame({
    "Age": age,
    "Salary": salary,
    "Purchased": purchased
})

# Display dataset
print("\nCustomer Purchase Dataset:")
print(data)

# Separate input features (X) and target variable (y)

# X contains customer age and salary
X = data[["Age", "Salary"]]

# y contains purchase status (0 or 1)
y = data["Purchased"]

# Display input features
print("\nInput Features (X):")
print(X)

# Display target variable
print("\nTarget Variable (y):")
print(y)

# Display shapes
print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)

# Visualize Customer Age vs Purchase Status

plt.figure(figsize=(8, 5))

# Create scatter plot
plt.scatter(
    X["Age"],
    y,
    color="blue",
    marker="o"
)

# Add labels and title
plt.xlabel("Customer Age")
plt.ylabel("Purchase Status (0 = No, 1 = Yes)")
plt.title("Customer Age vs Purchase Status")

# Set Y-axis values
plt.yticks([0, 1])

# Display grid
plt.grid(True)

# Display graph
plt.show()


# Split dataset into training and testing sets

from sklearn.model_selection import train_test_split

# Split input features and target variable
# 80% data for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Display training and testing shapes
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)


# Import Logistic Regression algorithm
from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression()

# Train the model using training data
model.fit(X_train, y_train)

# Display training message
print("\nLogistic Regression Model Trained Successfully!")


# Predict customer purchase status using testing data

y_pred = model.predict(X_test)

# Display predicted purchase status
print("\nPredicted Purchase Status:")
print(y_pred)

# Display actual purchase status
print("\nActual Purchase Status:")
print(y_test.values)


# Evaluate model using Accuracy Score

from sklearn.metrics import accuracy_score

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Display model accuracy
print("\nModel Evaluation:")
print("Accuracy:", accuracy * 100, "%")


# Evaluate model using Confusion Matrix

from sklearn.metrics import confusion_matrix

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
print("\nConfusion Matrix:")
print(cm)

# Predict purchase decision for a new customer

# Create new customer details
new_customer = pd.DataFrame({
    "Age": [33],
    "Salary": [45000]
})

# Predict purchase status
new_prediction = model.predict(new_customer)

# Display customer details
print("\nNew Customer Details:")
print(new_customer)

# Display prediction
print("\nPurchase Prediction:")

if new_prediction[0] == 1:
    print("Customer is likely to purchase the product.")
else:
    print("Customer is unlikely to purchase the product.")


# Visualize Confusion Matrix

import seaborn as sns

plt.figure(figsize=(6, 5))

# Create heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)

# Add labels and title
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Purchase Prediction - Confusion Matrix")

# Display graph
plt.show()

# Visualize Confusion Matrix

import seaborn as sns

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Purchase Prediction - Confusion Matrix")

# Save graph inside the project folder
plt.savefig(
    "04_customer_purchase_prediction/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

# Display graph
plt.show()