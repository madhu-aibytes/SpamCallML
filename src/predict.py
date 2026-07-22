"""
Prediction script for spam call detection.
"""

import pandas as pd
import joblib

def load_model(model_path):
    """Load the trained model."""
    return joblib.load(model_path)

def predict_spam(model, features):
    """Predict if a call is spam."""
    prediction = model.predict([features])
    probability = model.predict_proba([features])
    return prediction[0], probability[0]

def main():
    # Load model
    model = load_model('models/spam_classifier.pkl')
    
    # Example prediction
    # Replace with actual features
    example_features = [0, 1, 0, 1, 0]  # Example feature vector
    prediction, probability = predict_spam(model, example_features)
    
    print(f"Prediction: {'Spam' if prediction == 1 else 'Not Spam'}")
    print(f"Probability: {probability}")

if __name__ == "__main__":
    main()
