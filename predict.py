"""
Prediction script for spam call detection.

This script loads a trained model and makes predictions on new spam call data.
"""

import pandas as pd
import joblib
import logging
from typing import Tuple, List
from config import MODEL_CONFIG
from utils import setup_logging, validate_file_exists

logger = setup_logging()

def load_model(model_path: str) -> object:
    """
    Load the trained model.
    
    Args:
        model_path: Path to the saved model file.
        
    Returns:
        Loaded model object.
        
    Raises:
        FileNotFoundError: If model file doesn't exist.
    """
    validate_file_exists(model_path)
    logger.info(f"Loading model from {model_path}")
    
    model = joblib.load(model_path)
    logger.info("Model loaded successfully")
    return model

def predict_spam(model: object, features: List[float]) -> Tuple[int, List[float]]:
    """
    Predict if a call is spam.
    
    Args:
        model: Trained classifier model.
        features: Feature vector for prediction.
        
    Returns:
        Tuple of (prediction: 0 or 1, probability: [not_spam_prob, spam_prob]).
    """
    prediction = model.predict([features])
    probability = model.predict_proba([features])
    return prediction[0], probability[0]

def main() -> None:
    """
    Main prediction pipeline.
    """
    try:
        # Load model
        model = load_model(MODEL_CONFIG["model_path"])
        
        # Example prediction
        # Replace with actual features from your dataset
        example_features = [0, 1, 0, 1, 0]
        
        logger.info(f"Making prediction with features: {example_features}")
        
        prediction, probability = predict_spam(model, example_features)
        
        prediction_label = "Spam" if prediction == 1 else "Not Spam"
        
        print(f"\nPrediction: {prediction_label}")
        print(f"Confidence: {max(probability):.4f}")
        print(f"Probability Distribution: Not Spam: {probability[0]:.4f}, Spam: {probability[1]:.4f}")
        
        logger.info(f"Prediction: {prediction_label}, Confidence: {max(probability):.4f}")
        
    except FileNotFoundError as e:
        logger.error(f"File error: {e}")
        print(f"Error: {e}")
        print(f"\nMake sure to train the model first using: python train.py")
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        print(f"Error during prediction: {e}")
        raise

if __name__ == "__main__":
    main()
