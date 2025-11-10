import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Step 1: Create dummy emotion dataset
# (For demo purposes — we’ll simulate small dataset)
data = {
    'happy_score': [8, 2, 9, 1, 7, 3, 9, 4, 8, 1],
    'sad_score': [1, 9, 2, 8, 3, 7, 1, 6, 2, 9],
    'angry_score': [2, 7, 1, 8, 3, 6, 1, 7, 2, 9],
    'neutral_score': [5, 4, 5, 3, 6, 5, 4, 5, 6, 4],
    'emotion': ['happy', 'sad', 'happy', 'sad', 'happy', 'sad', 'happy', 'sad', 'happy', 'sad']
}

df = pd.DataFrame(data)

# Step 2: Split dataset
X = df[['happy_score', 'sad_score', 'angry_score', 'neutral_score']]
y = df['emotion']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 3: Train RandomForest model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 4: Evaluate accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Step 5: Save model
joblib.dump(model, "emotion_model.pkl")
print("✅ Model saved as emotion_model.pkl")
