"""
Spam Call ML Package
"""

__version__ = "1.0.0"
__author__ = "AI Developer"

from src.train import main as train
from src.predict import main as predict

__all__ = ["train", "predict"]
