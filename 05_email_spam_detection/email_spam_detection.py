
# Email Spam Detection using Naive Bayes

# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Display project title
print("Email Spam Detection Project")
print("Libraries imported successfully!")

# Create email message dataset

# Input feature: Email messages
messages = [
    "Congratulations! You won a free lottery",
    "Claim your free cash prize now",
    "Win an iPhone for free",
    "Get a free gift voucher today",
    "You have won a lucky draw",
    "Click here to claim your reward",
    "Limited offer! Buy now",
    "Congratulations! You are a winner",

    "Hello, how are you?",
    "Let's meet for lunch tomorrow",
    "Please send me the project report",
    "Your meeting is scheduled for Monday",
    "Can you call me later?",
    "The project deadline is tomorrow",
    "Thank you for your help",
    "Please check your email"
]

# Target variable:
# 1 = Spam
# 0 = Not Spam
labels = [
    1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0
]

# Create DataFrame
data = pd.DataFrame({
    "Message": messages,
    "Label": labels
})

# Display dataset
print("\nEmail Dataset:")
print(data)

# Separate input features (X) and target variable (y)

# X contains email messages
X = data["Message"]

# y contains email labels
y = data["Label"]

# Display input features
print("\nInput Features (X):")
print(X)

# Display target variable
print("\nTarget Variable (y):")
print(y)

# Display shapes
print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)


# Convert email text into numerical features

from sklearn.feature_extraction.text import CountVectorizer

# Create CountVectorizer object
vectorizer = CountVectorizer()

# Convert text messages into numerical data
X_vectorized = vectorizer.fit_transform(X)

# Display vocabulary
print("\nWords Learned by CountVectorizer:")
print(vectorizer.get_feature_names_out())

# Display numerical representation
print("\nVectorized Email Data:")
print(X_vectorized.toarray())

# Display shape
print("\nVectorized Data Shape:", X_vectorized.shape)

# Split dataset into training and testing sets

from sklearn.model_selection import train_test_split

# Split vectorized messages and labels
# 80% data for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Display training and testing shapes
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)


# Import Multinomial Naive Bayes algorithm
from sklearn.naive_bayes import MultinomialNB

# Create Naive Bayes model
model = MultinomialNB()

# Train the model using training data
model.fit(X_train, y_train)

# Display training message
print("\nNaive Bayes Model Trained Successfully!")


# Predict email categories using testing data

y_pred = model.predict(X_test)

# Display predicted email labels
print("\nPredicted Email Labels:")
print(y_pred)

# Display actual email labels
print("\nActual Email Labels:")
print(y_test.values)


# Evaluate model using Accuracy Score

from sklearn.metrics import accuracy_score

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Display model evaluation
print("\nModel Evaluation:")
print("Accuracy:", accuracy * 100, "%")


# Evaluate model using Confusion Matrix

from sklearn.metrics import confusion_matrix

# Calculate confusion matrix    
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
print("\nConfusion Matrix:")
print(cm)


# Predict category of a new email message

# Create a new email message
new_email = ["Congratulations! You won a free gift"]

# Convert new email into numerical features
new_email_vectorized = vectorizer.transform(new_email)

# Predict email category
new_prediction = model.predict(new_email_vectorized)

# Display new email
print("\nNew Email Message:")
print(new_email[0])

# Display prediction
print("\nEmail Prediction:")

if new_prediction[0] == 1:
    print("This email is SPAM.")
else:
    print("This email is NOT SPAM.")


# Visualize Confusion Matrix

import seaborn as sns

plt.figure(figsize=(6, 5))

# Create heatmap
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Spam", "Spam"],
    yticklabels=["Not Spam", "Spam"]
)

# Add labels and title
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Email Spam Detection - Confusion Matrix")

# Save graph
plt.savefig(
    "05_email_spam_detection/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

# Display graph
plt.show()
