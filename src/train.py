"""
Training script for spam call detection model.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def load_data(filepath):
    """Load dataset from CSV file."""
    return pd.read_csv(filepath)

def preprocess_data(df):
    """Preprocess the data."""
    # Add your preprocessing logic here
    return df

def train_model(X_train, y_train):
    """Train the spam detection model."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def main():
    # Load and preprocess data
    df = load_data('data/calls.csv')
    df = preprocess_data(df)
    
    # Split features and target
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))
    
    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/spam_classifier.pkl')
    print("Model saved to models/spam_classifier.pkl")

if __name__ == "__main__":
    main()
