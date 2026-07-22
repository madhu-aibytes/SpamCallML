"""
Utility functions for Spam Call ML Project.
"""

import logging
from typing import Optional
from config import LOG_CONFIG

def setup_logging(log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_file: Optional path to log file. If None, uses config default.
        
    Returns:
        Configured logger instance.
    """
    log_file = log_file or LOG_CONFIG.get("log_file")
    
    logging.basicConfig(
        level=LOG_CONFIG.get("level", "INFO"),
        format=LOG_CONFIG.get("format"),
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    return logger

def validate_file_exists(filepath: str) -> bool:
    """
    Validate if a file exists.
    
    Args:
        filepath: Path to the file.
        
    Returns:
        True if file exists, False otherwise.
        
    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    import os
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    return True

def validate_dataframe_has_column(df, column: str) -> bool:
    """
    Validate if dataframe has required column.
    
    Args:
        df: Pandas DataFrame.
        column: Column name to check.
        
    Returns:
        True if column exists.
        
    Raises:
        ValueError: If column doesn't exist.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataframe. Available columns: {list(df.columns)}")
    return True
