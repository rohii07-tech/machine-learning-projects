# House Price Prediction using Multiple Linear Regression

# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("House Price Prediction Project")
print("Libraries imported successfully!")

# Create house details dataset

# Input feature 1: House area in square feet
area = [800, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000]

# Input feature 2: Number of bedrooms
bedrooms = [1, 2, 2, 3, 3, 3, 4, 4, 4, 5]

# Input feature 3: Number of bathrooms
bathrooms = [1, 1, 2, 2, 2, 3, 3, 3, 4, 4]

# Input feature 4: Age of house in years
age = [15, 12, 10, 8, 7, 5, 4, 3, 2, 1]

# Target variable: House price in lakhs
price = [25, 32, 40, 50, 60, 70, 80, 95, 110, 125]

# Create DataFrame
data = pd.DataFrame({
    "Area": area,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "Age": age,
    "Price": price
})

# Display the dataset
print("\nHouse Price Dataset:")
print(data)

# Separate input features (X) and target variable (y)

# X contains four input features
X = data[["Area", "Bedrooms", "Bathrooms", "Age"]]

# y contains the house price
y = data["Price"]

# Display input features
print("\nInput Features (X):")
print(X)

# Display target variable
print("\nTarget Variable (y):")
print(y)

# Display shapes
print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)

# Visualize House Area vs House Price

plt.figure(figsize=(8, 5))

# Create scatter plot
plt.scatter(X["Area"], y, color="blue", marker="o")

# Add labels and title
plt.xlabel("House Area (Square Feet)")
plt.ylabel("House Price (Lakhs)")
plt.title("House Area vs House Price")

# Display grid
plt.grid(True)

# Display graph
plt.show()

# Split dataset into training and testing sets

from sklearn.model_selection import train_test_split

# Split the input and output data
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

# Import Multiple Linear Regression
from sklearn.linear_model import LinearRegression

# Create Linear Regression model
model = LinearRegression()

# Train the model using training data
model.fit(X_train, y_train)

# Display training message
print("\nMultiple Linear Regression Model Trained Successfully!")

# Predict house prices using testing data

y_pred = model.predict(X_test)

# Display predicted prices
print("\nPredicted House Prices:")
print(y_pred)

# Display actual prices
print("\nActual House Prices:")
print(y_test.values)
# Evaluate model using Mean Absolute Error

from sklearn.metrics import mean_absolute_error

# Calculate MAE
mae = mean_absolute_error(y_test, y_pred)

# Display model evaluation
print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)

# Import R2 score
from sklearn.metrics import r2_score

# Calculate R2 score
r2 = r2_score(y_test, y_pred)

# Display R2 score
print("\nR2 Score:", r2)

# Predict price for a new house

# Create new house details
new_house = pd.DataFrame({
    "Area": [1600],
    "Bedrooms": [3],
    "Bathrooms": [2],
    "Age": [5]
})

# Predict house price
predicted_price = model.predict(new_house)

# Display prediction
print("\nNew House Price Prediction:")
print("House Details:")
print(new_house)

print("\nPredicted House Price:", predicted_price[0], "Lakhs")

# Visualize Actual vs Predicted House Prices

plt.figure(figsize=(8, 5))

# Plot actual house prices
plt.scatter(
    range(len(y_test)),
    y_test,
    color="blue",
    label="Actual Prices"
)

# Plot predicted house prices
plt.scatter(
    range(len(y_pred)),
    y_pred,
    color="red",
    marker="x",
    label="Predicted Prices"
)

plt.xlabel("Test House Number")
plt.ylabel("House Price (Lakhs)")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.grid(True)
# Save graph as an image
plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches="tight")

plt.show()  