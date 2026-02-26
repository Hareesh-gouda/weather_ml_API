# train.py

import pandas as pd
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from config import *

# ------------------------------
# 1️⃣ MongoDB Connection
# ------------------------------
client = MongoClient(MONGO_URI)
db = client[DATABASE_NAME]
collection = db[COLLECTION_NAME]

# ------------------------------
# 2️⃣ Fetch Data from MongoDB
# ------------------------------
data = list(collection.find({}, {"_id": 0}))
df = pd.DataFrame(data)

print("Data Loaded from MongoDB")
print("Initial Data Shape:", df.shape)
print("\nColumn Data Types Before Processing:\n", df.dtypes)

# ------------------------------
# 3️⃣ Handle Missing Values
# ------------------------------
numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

# Fill numeric columns
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical columns
for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")

# ------------------------------
# 4️⃣ Separate Target & Features
# ------------------------------
target_column = df.columns[-1]   # last column is target
feature_columns = df.columns[:-1].tolist()

print("\nTarget Column:", target_column)
print("Feature Columns:", feature_columns)

# Remove target from categorical list (IMPORTANT FIX)
if target_column in categorical_columns:
    categorical_columns.remove(target_column)

# ------------------------------
# 5️⃣ Encode Only Feature Categorical Columns
# ------------------------------
label_encoders = {}

for column in categorical_columns:
    df[column] = df[column].astype(str)
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

# Encode target column separately if categorical
if df[target_column].dtype == "object":
    df[target_column] = df[target_column].astype(str)
    target_encoder = LabelEncoder()
    df[target_column] = target_encoder.fit_transform(df[target_column])
    joblib.dump(target_encoder, "target_encoder.pkl")

print("\nCategorical Encoding Completed")

# ------------------------------
# 6️⃣ Split Features & Target
# ------------------------------
X = df[feature_columns]
y = df[target_column]

# ------------------------------
# 7️⃣ Train-Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# 8️⃣ Train Model
# ------------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("\nModel Accuracy:", accuracy)

# ------------------------------
# 9️⃣ Save Everything
# ------------------------------
joblib.dump(model, "model.pkl")
joblib.dump(label_encoders, "encoders.pkl")
joblib.dump(categorical_columns, "categorical_columns.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")
joblib.dump(target_column, "target_column.pkl")

print("\nModel, Encoders & Column Info saved successfully!")