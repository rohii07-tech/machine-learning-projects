# House Price Prediction – Multiple Linear Regression

## Project Overview
This project uses Multiple Linear Regression to predict house prices based on multiple property features.

## Technologies Used
- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset
The sample dataset contains 10 house records with the following features:

- Area (square feet)
- Bedrooms
- Bathrooms
- Age of house (years)
- Price (lakhs) – Target variable

## Machine Learning Workflow
1. Created a sample house price dataset.
2. Separated input features and target variable.
3. Visualized house area versus house price.
4. Split data into training and testing sets.
5. Trained a Multiple Linear Regression model.
6. Predicted house prices.
7. Evaluated the model using MAE and R² Score.
8. Predicted the price of a new house.
9. Compared actual and predicted house prices visually.

## Model Evaluation
- Mean Absolute Error: approximately 4.22 lakhs
- R² Score: approximately 0.9882

*Note: Evaluation is based on only 10 sample records, with 2 records in the test set. These results do not establish real-world prediction accuracy.*

## New House Prediction
Example property:
- Area: 1600 sq. ft.
- Bedrooms: 3
- Bathrooms: 2
- Age: 5 years

**Predicted Price: 40.97 Lakhs**

## Actual vs Predicted Prices

![Actual vs Predicted House Prices](actual_vs_predicted.png)

## How to Run

```bash
python 03_house_price_prediction/house_price_prediction.py
```

## Learning Outcomes
- Understanding Multiple Linear Regression.
- Working with multiple input features.
- Training and testing ML models.
- Evaluating regression models.
- Making predictions using new data.
- Visualizing model predictions.