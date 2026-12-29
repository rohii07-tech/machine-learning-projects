# Email Spam Detection – Naive Bayes

## Project Overview
This project uses the Multinomial Naive Bayes algorithm to classify email messages as Spam or Not Spam using text classification techniques.

## Technologies Used
- Python 3.12
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset
The sample dataset contains 16 email messages.

Target Labels:
- 0 – Not Spam
- 1 – Spam

## Machine Learning Workflow
1. Created a sample email dataset.
2. Separated input messages and target labels.
3. Converted text into numerical features using CountVectorizer.
4. Split the dataset into training and testing sets.
5. Trained a Multinomial Naive Bayes model.
6. Predicted email categories.
7. Evaluated the model using Accuracy Score.
8. Created a Confusion Matrix.
9. Tested the model with a new email message.

## Model Evaluation
- Accuracy: 75% on 4 test messages.
- Confusion Matrix:

```text
[[1 0]
 [1 2]]
```

**Note:** This project uses only 16 sample messages. The evaluation is for learning purposes and does not establish real-world spam detection accuracy.

## New Email Prediction
Example message:

"Congratulations! You won a free gift"

**Prediction: SPAM**

## Confusion Matrix Visualization

![Email Spam Detection Confusion Matrix](confusion_matrix.png)

## How to Run

```bash
python 05_email_spam_detection/email_spam_detection.py
```

## Learning Outcomes
- Understanding Natural Language Processing (NLP).
- Converting text into numerical features.
- Learning CountVectorizer.
- Understanding Multinomial Naive Bayes.
- Performing text classification.
- Evaluating classification models.
- Predicting spam and normal email messages.