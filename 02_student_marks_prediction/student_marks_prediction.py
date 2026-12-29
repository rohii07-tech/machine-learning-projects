# Student Marks Prediction

# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("Student Marks Prediction Project")
print("Libraries imported successfully!")

# Create student study hours data
study_hours = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Create corresponding exam marks
exam_marks = [15, 20, 35, 40, 50, 60, 65, 75, 85, 95]

# Create a DataFrame
data = pd.DataFrame({
    "Study Hours": study_hours,
    "Exam Marks": exam_marks
})

# Display the dataset
print("\nStudent Dataset:")
print(data)

# Separate input features and output target

X = data[["Study Hours"]]
y = data["Exam Marks"]

# Display input and output
print("\nInput Features (X):")
print(X)

print("\nOutput Target (y):")
print(y)

# Display shapes
print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)

# Visualize student study hours and exam marks

plt.figure(figsize=(8, 5))

plt.scatter(
    X,
    y,
    color="blue",
    marker="o"
)

plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.title("Study Hours vs Exam Marks")

plt.grid(True)
plt.show()

# Import train_test_split
from sklearn.model_selection import train_test_split

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Display training and testing data
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)    

# Import Linear Regression algorithm
from sklearn.linear_model import LinearRegression

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")
# Make predictions using test data
y_pred = model.predict(X_test)

# Display predicted and actual marks
print("\nPredicted Marks:")
print(y_pred)

print("\nActual Marks:")
print(y_test.values)

# Import Mean Absolute Error
from sklearn.metrics import mean_absolute_error

# Calculate MAE
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
# Import R2 score
from sklearn.metrics import r2_score

# Calculate R2 score
r2 = r2_score(y_test, y_pred)

print("\nR2 Score:", r2)# Import R2 score
from sklearn.metrics import r2_score

# Calculate R2 score
r2 = r2_score(y_test, y_pred)

print("\nR2 Score:", r2)    

# Predict marks for a new student

new_student = pd.DataFrame({
    "Study Hours": [7.5]
})

predicted_marks = model.predict(new_student)

print("\nNew Student Prediction:")
print("Study Hours:", 7.5)
print("Predicted Exam Marks:", predicted_marks[0])
# Visualize Linear Regression Line

plt.figure(figsize=(8, 5))

# Display actual data
plt.scatter(X, y, color="blue", label="Actual Marks")

# Display regression line
plt.plot(X, model.predict(X), color="red", label="Regression Line")

plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.title("Student Marks Prediction - Linear Regression")
plt.legend()
plt.grid(True)
plt.savefig("regression_line.png", dpi=300, bbox_inches="tight")

plt.show()

