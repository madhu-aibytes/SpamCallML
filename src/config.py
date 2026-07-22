"""
Configuration file for Spam Call ML Project.
"""

# Model Configuration
MODEL_CONFIG = {
    "n_estimators": 100,
    "random_state": 42,
    "test_size": 0.2,
    "model_path": "models/spam_classifier.pkl"
}

# Data Configuration
DATA_CONFIG = {
    "dataset_path": "data/calls.csv",
    "target_column": "label",
    "random_state": 42
}

# Logging Configuration
LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": "../spam_call_ml.log"
}
