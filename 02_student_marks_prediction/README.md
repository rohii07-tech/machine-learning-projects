# Student Marks Prediction – Linear Regression

## Project Overview
This project uses Machine Learning to predict students' exam marks based on their study hours using Linear Regression.
    
## Technologies Used
- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset
The dataset contains 10 sample records with:
- Study Hours – Input feature
- Exam Marks – Target variable

## Machine Learning Workflow
1. Created the dataset using Pandas.
2. Separated input features and target values.
3. Visualized the dataset using a scatter plot.
4. Split data into training and testing sets.
5. Trained a Linear Regression model.
6. Predicted exam marks.
7. Evaluated the model using MAE and R² Score.
8. Predicted marks for a new student.
9. Visualized the regression line.

## Model Evaluation
- Mean Absolute Error (MAE): 2.18
- R² Score: 0.9922

*These results are from the current small sample dataset and test split.*

## Regression Line

![Regression Line](regression_line.png)

## How to Run

```bash
python 02_student_marks_prediction/student_marks_prediction.py
```

## Learning Outcome
Learned the fundamentals of Linear Regression, model training, prediction, evaluation, and data visualization.