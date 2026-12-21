# Import the Iris dataset from Scikit-learn

from sklearn.datasets import load_iris

# Load the dataset
iris = load_iris()

# Display dataset information
print("Iris Dataset Loaded Successfully!")

print("\nFeature Names:")
print(iris.feature_names)

print("\nTarget Names:")
print(iris.target_names)

print("\nDataset Shape:")
print(iris.data.shape)

print("\nFirst Five Records:")
print(iris.data[:5])    

print("\nFirst Five Target Values:")
print(iris.target[:5])

print("\nFirst Five Target Names:")
print(iris.target_names[iris.target[:5]])


# Separate input features and output labels

X = iris.data
y = iris.target

print("Input Features (X):")
print(X[:5])

print("\nOutput Labels (y):")
print(y[:5])

print("\nInput Shape:")
print(X.shape)

print("\nOutput Shape:")
print(y.shape)

# Import train_test_split
from sklearn.model_selection import train_test_split

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Display dataset sizes
print("\nTraining and Testing Data")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Import KNN algorithm
from sklearn.neighbors import KNeighborsClassifier

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Make predictions using test data
y_pred = model.predict(X_test)

print("\nPredicted Values:")
print(y_pred)

print("\nActual Values:")
print(y_test)

# Import accuracy score
from sklearn.metrics import accuracy_score

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Import confusion matrix
from sklearn.metrics import confusion_matrix

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Import visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Create confusion matrix heatmap
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted Flower")
plt.ylabel("Actual Flower")
plt.title("Iris Flower Classification - Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")

plt.show()

# Predict a new flower

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

predicted_flower = iris.target_names[prediction[0]]

print("\nNew Flower Prediction:")
print("Flower Measurements:", new_flower)
print("Predicted Flower Species:", predicted_flower)

## Confusion Matrix

![Iris Classification Confusion Matrix](confusion_matrix.png)