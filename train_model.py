import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import pickle

# --- 1. Load and clean data ---
# Make sure 'clean_heart.csv' is in the same folder
df = pd.read_csv('heart.csv')
# Remove anomaly value
df = df[df['ca'] != 4]
# One-Hot Encode categorical features
df = pd.get_dummies(df, columns=['cp', 'slope', 'thal'], drop_first=False)

X = df.drop('target', axis=1)
y = df['target']

# --- 2. Balance the data (Upsampling) ---
df_balanced = pd.concat([X, y], axis=1)
majority = df_balanced[df_balanced.target == 0]
minority = df_balanced[df_balanced.target == 1]

# Upsample the minority class to match the majority class size
minority_upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=42)
df_balanced = pd.concat([majority, minority_upsampled])

X = df_balanced.drop('target', axis=1)
y = df_balanced['target']

# --- 3. Split & Scale the data ---
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and fit the StandardScaler on the training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
# Transform the test data using the fitted scaler
X_test_scaled = scaler.transform(X_test)

# --- 4. Train model ---
model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
model.fit(X_train_scaled, y_train)

# --- 5. Save model, scaler, and features list ---
# CRITICAL: We MUST save the scaler object for deployment
with open('model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'features': X.columns.tolist(),
        'scaler': scaler # <-- This is the key 'app.py' is looking for!
    }, f)

print("✅ Model retrained and saved successfully!")
print(f"Train accuracy: {model.score(X_train_scaled, y_train):.2f}")
print(f"Test accuracy: {model.score(X_test_scaled, y_test):.2f}")
