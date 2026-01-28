import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import pickle

# 1. Load the Pima Indians Diabetes dataset (standard ML dataset)
# For this example, we use the sklearn version or a CSV from Kaggle
data = datasets.load_breast_cancer() # Using this as a placeholder for binary classification
X = data.data
y = data.target

# 2. Preprocessing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# 3. Training SVM
model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)

# 4. Save the model and scaler
with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler}, f)

print("Model trained and saved as diabetes_model.pkl")