import matplotlib.pyplot as plt 
import numpy as np
import pandas as pd

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
data = pd.read_csv(url, delimiter=";")

alcohol_mean = data['alcohol'].mean()
alcohol_median = data['alcohol'].median()
alcohol_variance = data['alcohol'].var()
alcohol_std = data['alcohol'].std()

print('Alcohol: ')
print(f'Mean:{alcohol_mean:.2f}')
print(f'Median:{alcohol_median}')
print(f'Variance:{alcohol_variance:.2f}')
print(f'Standard Deviation:{alcohol_std:.2f}')
sulphates_mean = data['sulphates'].mean()
sulphates_median = data['sulphates'].median()
sulphates_variance = data['sulphates'].var()
sulphates_std = data['sulphates'].std()
print('Sulphates: ')
print(f'Mean:{sulphates_mean:.2f}')
print(f'Median:{sulphates_median}')
print(f'Variance:{sulphates_variance:.2f}')
print(f'Standard Deviation:{sulphates_std:.2f}')
# Histogram of wine quality
plt.figure(figsize=(8, 6))
plt.hist(data['quality'], bins=range(3, 9), align='left', color='purple', alpha=0.7)
plt.xlabel('Quality')
plt.ylabel('Frequency')
plt.title('Histogram of Wine Quality')
plt.xticks(range(3, 9))
plt.show()

#  Box plot of alcohol content for each quality rating
plt.figure(figsize=(8, 6))
data.boxplot(column='alcohol', by='quality')
plt.xlabel('Quality')
plt.ylabel('Alcohol Content (%)')
plt.title('Box Plot of Alcohol Content by Wine Quality')
plt.suptitle('')  # Remove automatic suptitle
plt.show()

# Scatter plot of alcohol content vs. volatile acidity
plt.figure(figsize=(8, 6))
plt.scatter(data['alcohol'], data['volatile acidity'], c=data['quality'], cmap='viridis', alpha=0.5)
plt.xlabel('Alcohol Content (%)')
plt.ylabel('Volatile Acidity (g/L)')
plt.title('Scatter Plot of Alcohol Content vs. Volatile Acidity')
plt.colorbar(label='Quality')
plt.show()

# Pie chart of wine quality distribution
quality_counts = data['quality'].value_counts().sort_index()
plt.figure(figsize=(8, 6))
plt.pie(quality_counts, labels=quality_counts.index, autopct='%1.1f%%', startangle=90)
plt.axis('equal')
plt.title('Pie Chart of Wine Quality Distribution')
plt.show()

def gradient_descent(X, y, learning_rate, n_iterations):
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0

    for _ in range(n_iterations):
        y_pred = np.dot(X, weights) + bias
        dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
        db = (1 / n_samples) * np.sum(y_pred - y)
        
        weights -= learning_rate * dw
        bias -= learning_rate * db

    return weights, bias

def predict(X, weights, bias):
    return np.dot(X, weights) + bias

def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# Prepare the input features (X) and the target variable (y)
X = data.drop('quality', axis=1).values
y = data['quality'].values

# Normalize the input features
X = (X - X.mean(axis=0)) / X.std(axis=0)

# Split the data into a training set (80%) and a validation set (20%)
split_idx = int(0.8 * len(X))
X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]

# Train a linear regression model using gradient descent
learning_rate = 0.01
n_iterations = 1000
weights, bias = gradient_descent(X_train, y_train, learning_rate, n_iterations)

# Make predictions on the validation set
y_pred = predict(X_val, weights, bias)

# Calculate the mean squared error (MSE) of the model
mse = mean_squared_error(y_val, y_pred)

print("Mean Squared Error (MSE):", mse)