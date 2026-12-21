# Iris Flower Classification 🌸

## Project Overview

This is a beginner-level Machine Learning classification project that predicts the species of an Iris flower based on four measurements: sepal length, sepal width, petal length, and petal width.

The project uses the K-Nearest Neighbors (KNN) algorithm from Scikit-learn.

## Dataset

The Iris dataset contains:
- 150 flower records
- 4 input features
- 3 flower species:
  - Setosa
  - Versicolor
  - Virginica

## Technologies Used

- Python 3.12
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Machine Learning Workflow

1. Load the Iris dataset.
2. Explore dataset features and target labels.
3. Separate input features (X) and output labels (y).
4. Split data into training and testing sets.
5. Train a KNN classification model.
6. Predict flower species.
7. Evaluate model accuracy.
8. Visualize the confusion matrix.
9. Predict a new flower using custom measurements.

## Model Details

- Algorithm: K-Nearest Neighbors (KNN)
- Number of Neighbors: 3
- Training Records: 120
- Testing Records: 30
- Test Accuracy: 100% on the current test split.

## Sample Prediction

**Input Measurements:**

```python
[[5.1, 3.5, 1.4, 0.2]]
```

**Predicted Species:**

```text
setosa
```

## How to Run

From the main repository folder, activate your virtual environment and run:

```powershell
python .\01_iris_flower_classification\iris_classification.py
```

## Learning Outcomes

- Understanding classification problems.
- Working with the Scikit-learn Iris dataset.
- Training a KNN model.
- Making predictions.
- Evaluating model performance.
- Visualizing a confusion matrix.

## Confusion Matrix

![Iris Classification Confusion Matrix](confusion_matrix.png)   