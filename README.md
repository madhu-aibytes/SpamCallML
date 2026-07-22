# Spam Call ML Project

Machine learning project to detect and classify spam calls.

## Project Structure

```
SpamCallML/
├── main.py              # Main entry point
├── setup.py             # Package setup configuration
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── src/                 # Source code
│   ├── __init__.py
│   ├── config.py        # Configuration settings
│   ├── utils.py         # Utility functions
│   ├── train.py         # Training script
│   └── predict.py       # Prediction script
│
├── data/                # Data directory (add calls.csv here)
│   └── .gitkeep
│
├── models/              # Trained models
│   └── .gitkeep
│
└── tests/               # Unit tests
    └── .gitkeep
```

## Installation

### Option 1: Using pip with requirements.txt
```bash
pip install -r requirements.txt
```

### Option 2: Using setup.py
```bash
pip install -e .
```

### Option 3: Development mode
```bash
pip install -e ".[dev]"
```

## Usage

### Run Interactive Menu
```bash
python main.py
```

### Train Model Directly
```bash
python src/train.py
```

### Make Predictions Directly
```bash
python src/predict.py
```

## Dataset

Add your spam call dataset as `calls.csv` in the `data/` directory with at least these columns:
- Features (various call characteristics)
- `label` (0 for Not Spam, 1 for Spam)

Example structure:
```csv
duration,frequency,time_of_day,label
45,5,morning,1
120,2,evening,0
```

## Features

✅ **Modular Design** - Organized source code structure  
✅ **Configuration Management** - Centralized settings in config.py  
✅ **Error Handling** - Comprehensive error handling and validation  
✅ **Logging** - Detailed logging for debugging and monitoring  
✅ **Type Hints** - Full type annotations for better code clarity  
✅ **Random Forest Classifier** - Powerful ML model for spam detection  

## Model Performance

The trained model uses RandomForest with 100 estimators. Performance metrics are logged during training.

## Logging

Logs are saved to `spam_call_ml.log` in the project root directory.

## Project Files

- `config.py` - Model and data configuration
- `utils.py` - Helper functions for logging and validation
- `train.py` - Model training pipeline
- `predict.py` - Prediction pipeline
- `main.py` - Interactive menu interface

## Requirements

- Python 3.7+
- pandas >= 2.0.3
- scikit-learn >= 1.3.0
- joblib >= 1.0.0
- numpy >= 1.24.3
- matplotlib >= 3.7.2
- seaborn >= 0.12.2

## License

This project is licensed under the MIT License.

## Author

AI Developer - Spam Call ML Project
