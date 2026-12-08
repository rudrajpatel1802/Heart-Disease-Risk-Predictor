
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. Load and clean dataset
# --------------------------------------------------

df = pd.read_csv("heart.csv")

# Remove invalid anomaly value
df = df[df["ca"] != 4].copy()

# One-hot encode categorical columns
df = pd.get_dummies(
    df,
    columns=["cp", "slope", "thal"],
    drop_first=False
)

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

print("Dataset shape:", df.shape)
print("\nOriginal class distribution:")
print(y.value_counts())


# --------------------------------------------------
# 2. Split data BEFORE balancing
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# --------------------------------------------------
# 3. Scale the features
# --------------------------------------------------

scaler = StandardScaler()

# Fit scaler only on original training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data without fitting again
X_test_scaled = scaler.transform(X_test)


# --------------------------------------------------
# 4. Balance ONLY the training data
# --------------------------------------------------

train_balanced = pd.DataFrame(
    X_train_scaled,
    columns=X.columns
)

train_balanced["target"] = y_train.to_numpy()

# Identify majority and minority classes automatically
class_counts = train_balanced["target"].value_counts()

majority_class = class_counts.idxmax()
minority_class = class_counts.idxmin()

majority = train_balanced[
    train_balanced["target"] == majority_class
]

minority = train_balanced[
    train_balanced["target"] == minority_class
]

# Upsample minority class
minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42
)

# Combine balanced training data
train_balanced = pd.concat(
    [majority, minority_upsampled]
).sample(frac=1, random_state=42)

X_train_balanced = train_balanced.drop(
    "target", axis=1
).values

y_train_balanced = train_balanced["target"]

print("\nBalanced training distribution:")
print(y_train_balanced.value_counts())

print("\nTesting distribution (unchanged):")
print(y_test.value_counts())


# --------------------------------------------------
# 5. Train Random Forest model
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

model.fit(X_train_balanced, y_train_balanced)


# --------------------------------------------------
# 6. Evaluate model on original test data
# --------------------------------------------------

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# --------------------------------------------------
# 7. Save model, scaler and feature names
# --------------------------------------------------

with open("model.pkl", "wb") as f:
    pickle.dump(
        {
            "model": model,
            "features": X.columns.tolist(),
            "scaler": scaler
        },
        f
    )

print("\nModel, scaler and features saved successfully!")
print("File created: model.pkl")
