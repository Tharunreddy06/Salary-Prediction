import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load dataset
data = pd.read_csv("data/salary.csv")

# Select relevant features
data = data[['Age', 'Education Level', 'Years of Experience', 'Salary']]

# Remove rows with missing values
data = data.dropna()

# Encode Education Level
le = LabelEncoder()
data['Education Level'] = le.fit_transform(data['Education Level'])

# Split features and target
X = data[['Age', 'Education Level', 'Years of Experience']]
y = data['Salary']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Create model folder if not exists
os.makedirs("model", exist_ok=True)

# Save model and encoder
joblib.dump(model, "model/model.pkl")
joblib.dump(le, "model/encoder.pkl")

print("Model and encoder saved in /model folder")
