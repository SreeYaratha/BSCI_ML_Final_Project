"""
Fast configuration settings for DDI Prediction Project
Use this for quicker training/testing
"""
from config import Config

class FastConfig(Config):
    # Model settings - reduced for faster training
    RF_N_ESTIMATORS = 50  # Reduced from 200
    RF_MAX_DEPTH = 15     # Reduced from 20

