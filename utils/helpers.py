"""
Utility functions for the DDI project
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


def create_directory_structure(base_dir="ddi_project"):
    """Create the project directory structure."""
    directories = [
        base_dir,
        f"{base_dir}/data/raw",
        f"{base_dir}/data/processed",
        f"{base_dir}/models",
        f"{base_dir}/reports",
        f"{base_dir}/explanations",
        f"{base_dir}/notebooks",
    ]
    for dir_path in directories:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created: {dir_path}")
    return base_dir


def save_config(config_dict, filepath="config_backup.json"):
    """Save configuration to JSON file."""
    with open(filepath, "w") as f:
        json.dump(config_dict, f, indent=2)
    print(f"Configuration saved to {filepath}")


def load_config(filepath="config_backup.json"):
    """Load configuration from JSON file."""
    with open(filepath, "r") as f:
        config = json.load(f)
    print(f"Configuration loaded from {filepath}")
    return config


def print_progress(current, total, message=""):
    """Print progress bar."""
    bar_length = 40
    progress = current / total
    arrow = "=" * max(int(round(progress * bar_length) - 1), 0) + ">"
    spaces = " " * (bar_length - len(arrow))
    if message:
        print(f"\r{message}: [{arrow + spaces}] {current}/{total} ({progress:.1%})", end="")
    else:
        print(f"\rProgress: [{arrow + spaces}] {current}/{total} ({progress:.1%})", end="")
    if current == total:
        print()


def get_timestamp():
    """Get current timestamp for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def summarize_dataframe(df, name=""):
    """Print summary of a DataFrame."""
    if name:
        print(f"\n{'=' * 50}")
        print(f"DATA SUMMARY: {name}")
        print(f"{'=' * 50}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 3 rows:")
    print(df.head(3))
    print("\nMissing values:")
    print(df.isnull().sum())
    if len(df) > 0:
        print("\nData types:")
        print(df.dtypes)


def save_results(results, filename="results.json"):
    """Save results dictionary to JSON file."""

    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert_types(item) for item in obj]
        return obj

    results_converted = convert_types(results)
    with open(filename, "w") as f:
        json.dump(results_converted, f, indent=2)
    print(f"Results saved to {filename}")
