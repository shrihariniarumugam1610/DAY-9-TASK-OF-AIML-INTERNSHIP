# Day 9 - Prediction using Linear Regression

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Create sample dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Score": [20, 30, 35, 50, 55, 65, 70, 80, 90, 95]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Display dataset
print("Dataset:")
print(df)

# Define features (X) and target (y)
X = df[["Study_Hours"]]
y = df["Score"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict scores for the test data
y_pred = model.predict(X_test)

# Display actual vs predicted scores
result = pd.DataFrame({
    "Study Hours": X_test["Study_Hours"].values,
    "Actual Score": y_test.values,
    "Predicted Score": y_pred
})

print("\nActual vs Predicted Scores")
print(result)

# Predict score for a new student
study_hours = 7
predicted_score = model.predict([[study_hours]])

print(f"\nPredicted Score for {study_hours} study hours: {predicted_score[0]:.2f}")
