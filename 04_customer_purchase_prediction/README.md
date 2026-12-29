# Customer Purchase Prediction – Logistic Regression

## Project Overview
This project uses Logistic Regression to predict whether a customer is likely to purchase a product based on their age and annual salary.

## Technologies Used
- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset
The sample dataset contains 15 customer records.

Input Features:
- Age
- Annual Salary

Target Variable:
- 0 – No Purchase
- 1 – Purchase

## Machine Learning Workflow
1. Created a sample customer dataset.
2. Separated input features and target variable.
3. Visualized customer age and purchase status.
4. Split data into training and testing sets.
5. Trained a Logistic Regression model.
6. Predicted customer purchase decisions.
7. Evaluated the model using Accuracy Score.
8. Created a Confusion Matrix.
9. Predicted the purchase decision for a new customer.

## Model Evaluation
- Accuracy: 100% on the 3 test records.
- Confusion Matrix: [[1, 0], [0, 2]]

**Note:** This project uses only 15 synthetic customer records. The evaluation results are for learning purposes and do not establish real-world prediction accuracy.

## New Customer Prediction
Example customer:
- Age: 33
- Annual Salary: 45,000

The model predicts that the customer is unlikely to purchase the product with the current sample dataset.

## Confusion Matrix Visualization

![Customer Purchase Confusion Matrix](confusion_matrix.png)

## How to Run

```bash
python 04_customer_purchase_prediction/customer_purchase_prediction.py
```

## Learning Outcomes
- Understanding Logistic Regression.
- Learning binary classification.
- Working with multiple input features.
- Training and testing classification models.
- Evaluating classification performance.
- Making predictions for new customers.