"""
Training script for spam call detection model.

This script loads data, preprocesses it, trains a RandomForest classifier,
and saves the trained model for later use.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import logging
from typing import Tuple
from config import MODEL_CONFIG, DATA_CONFIG
from utils import setup_logging, validate_file_exists, validate_dataframe_has_column

logger = setup_logging()

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    
    Args:
        filepath: Path to the CSV file.
        
    Returns:
        Loaded DataFrame.
        
    Raises:
        FileNotFoundError: If file doesn't exist.
        ValueError: If file is empty or invalid.
    """
    validate_file_exists(filepath)
    logger.info(f"Loading data from {filepath}")
    
    df = pd.read_csv(filepath)
    
    if df.empty:
        raise ValueError(f"Dataset is empty: {filepath}")
    
    logger.info(f"Data loaded successfully. Shape: {df.shape}")
    return df

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the data.
    
    Args:
        df: Input DataFrame.
        
    Returns:
        Preprocessed DataFrame.
    """
    logger.info("Starting data preprocessing")
    
    # Handle missing values
    df = df.fillna(df.mean(numeric_only=True))
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    logger.info(f"Preprocessing complete. New shape: {df.shape}")
    return df

def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """
    Train the spam detection model.
    
    Args:
        X_train: Training features.
        y_train: Training target labels.
        
    Returns:
        Trained RandomForestClassifier model.
    """
    logger.info("Starting model training")
    
    model = RandomForestClassifier(
        n_estimators=MODEL_CONFIG["n_estimators"],
        random_state=MODEL_CONFIG["random_state"]
    )
    model.fit(X_train, y_train)
    
    logger.info("Model training completed")
    return model

def main() -> None:
    """
    Main training pipeline.
    """
    try:
        # Load and preprocess data
        df = load_data(DATA_CONFIG["dataset_path"])
        df = preprocess_data(df)
        
        # Validate required column exists
        validate_dataframe_has_column(df, DATA_CONFIG["target_column"])
        
        # Split features and target
        X = df.drop(DATA_CONFIG["target_column"], axis=1)
        y = df[DATA_CONFIG["target_column"]]
        
        logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=MODEL_CONFIG["test_size"],
            random_state=MODEL_CONFIG["random_state"]
        )
        
        logger.info(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        
        # Train model
        model = train_model(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        logger.info(f"Model Accuracy: {accuracy:.4f}")
        print(f"\nAccuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Save model
        joblib.dump(model, MODEL_CONFIG["model_path"])
        logger.info(f"Model saved to {MODEL_CONFIG['model_path']}")
        print(f"\nModel saved to {MODEL_CONFIG['model_path']}")
        
    except FileNotFoundError as e:
        logger.error(f"File error: {e}")
        print(f"Error: {e}")
    except ValueError as e:
        logger.error(f"Data error: {e}")
        print(f"Error: {e}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"Unexpected error: {e}")
        raise

if __name__ == "__main__":
    main()
