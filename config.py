"""
Configuration settings for DDI Prediction Project
"""


class Config:
    # Dataset paths (UPDATE THESE TO YOUR ACTUAL PATHS)
    DDI_PATH = "data/raw/drug_ddi.csv"  # From Kaggle: drug-drug interactions
    DRUGBANK_PATH = "data/raw/drug_bank.csv"  # From Kaggle: DrugBank dataset

    # Column names in your datasets (from your info)
    DDI_COLUMNS = {
        "drug1": "Drug 1",
        "drug2": "Drug 2",
        "interaction": "Interaction Description",
    }

    DRUGBANK_COLUMNS = {
        "id": "drugbank-id",
        "name": "name",
        "atc": "atc-codes",
        "mass": "average-mass",
        "description": "description",
    }

    # Project settings
    SAMPLE_SIZE = 1500  # Number of drugs to work with (TA's advice)
    RANDOM_SEED = 42
    TEST_DRUG_RATIO = 0.2  # 20% drugs held out for cold-start evaluation

    # Feature engineering
    USE_MOLECULAR_FEATURES = True
    FINGERPRINT_SIZE = 256  # Morgan fingerprint bits

    # Model settings
    RF_N_ESTIMATORS = 100  # Increased back since we have manageable categories now
    RF_MAX_DEPTH = 20  # Increased back for better model performance

    # Output
    TOP_K_PREDICTIONS = 10
    CONFIDENCE_THRESHOLD = 0.6


config = Config()
