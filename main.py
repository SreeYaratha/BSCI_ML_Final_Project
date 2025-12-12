"""
Main script to run the DDI prediction pipeline
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

# Ensure project modules import correctly when run as a script
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data.loader import DataLoader
from data.merger import DataMerger
from features.drug_features import DrugFeatureGenerator
from features.pair_features import PairFeatureGenerator
from models.random_forest import DDI_RandomForest
from models.evaluator import ModelEvaluator
from explanations.generator import ExplanationGenerator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Drug-Drug Interaction Prediction System")
    parser.add_argument(
        "--mode",
        choices=["process", "train", "evaluate", "explain"],
        default="process",
        help="Pipeline mode",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=1500,
        help="Number of drugs to sample",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("DRUG-DRUG INTERACTION PREDICTION SYSTEM")
    print("=" * 60)

    os.makedirs(args.output, exist_ok=True)

    if args.mode == "process":
        process_data(args.sample, args.output)
    elif args.mode == "train":
        train_model(args.output)
    elif args.mode == "evaluate":
        evaluate_model(args.output)
    elif args.mode == "explain":
        generate_explanations(args.output)
    else:
        print(f"Mode '{args.mode}' not implemented yet")


def process_data(sample_size, output_dir):
    """Step 1: Process and prepare data."""
    print(f"\n📊 STEP 1: PROCESSING DATA ({sample_size} drugs)")

    print("  1.1 Loading datasets...")
    loader = DataLoader(Config.DDI_PATH, Config.DRUGBANK_PATH)
    
    # Validate dataset paths
    if not os.path.exists(Config.DDI_PATH):
        raise FileNotFoundError(f"DDI dataset not found at {Config.DDI_PATH}")
    if not os.path.exists(Config.DRUGBANK_PATH):
        raise FileNotFoundError(f"DrugBank dataset not found at {Config.DRUGBANK_PATH}")
    
    ddi_df = loader.load_ddi()
    drugbank_df = loader.load_drugbank()
    
    if ddi_df is None or len(ddi_df) == 0:
        raise ValueError("DDI dataset is empty or could not be loaded")
    if drugbank_df is None or len(drugbank_df) == 0:
        raise ValueError("DrugBank dataset is empty or could not be loaded")

    print("  1.2 Merging datasets (fuzzy name matching)...")
    merger = DataMerger(loader)
    merged_drugs = merger.merge_datasets(sample_size=sample_size)
    
    if merged_drugs is None or len(merged_drugs) == 0:
        raise ValueError("No drugs matched between DDI and DrugBank datasets. Try lowering similarity_threshold in DataMerger.")

    merged_path = os.path.join(output_dir, "merged_drugs.csv")
    merged_drugs.to_csv(merged_path, index=False)
    print(f"      Saved merged data to {merged_path}")

    print("  1.3 Generating drug features...")
    feature_gen = DrugFeatureGenerator()
    drug_features = feature_gen.generate_features(merged_drugs)
    
    if drug_features is None or len(drug_features) == 0:
        raise ValueError("Failed to generate drug features")

    drug_features_path = os.path.join(output_dir, "drug_features.csv")
    drug_features.to_csv(drug_features_path, index=False)
    print(f"      Saved drug features to {drug_features_path}")

    print("  1.4 Generating pair features with cold-start split...")
    pair_gen = PairFeatureGenerator(loader, drug_features)
    X_train, y_train, X_test, y_test = pair_gen.generate_training_data()

    train_data_path = os.path.join(output_dir, "train_test_data")
    os.makedirs(train_data_path, exist_ok=True)

    X_train.to_csv(os.path.join(train_data_path, "X_train.csv"), index=False)
    y_train.to_csv(os.path.join(train_data_path, "y_train.csv"), index=False)
    X_test.to_csv(os.path.join(train_data_path, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(train_data_path, "y_test.csv"), index=False)

    # Save label encoder for later use
    import joblib
    label_encoder_path = os.path.join(train_data_path, "label_encoder.pkl")
    joblib.dump(pair_gen.label_encoder, label_encoder_path)
    print(f"      Saved label encoder to {label_encoder_path}")

    print(f"      Saved training data to {train_data_path}/")
    print(f"      Training pairs: {len(X_train)}, Test pairs: {len(X_test)}")
    print("\n✅ DATA PROCESSING COMPLETE!")


def train_model(output_dir):
    """Step 2: Train Random Forest model."""
    print("\n🤖 STEP 2: TRAINING MODEL")

    train_data_path = os.path.join(output_dir, "train_test_data")
    
    # Validate files exist
    train_files = [
        os.path.join(train_data_path, "X_train.csv"),
        os.path.join(train_data_path, "y_train.csv"),
        os.path.join(train_data_path, "label_encoder.pkl"),
    ]
    for file_path in train_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}. Run 'process' mode first.")
    
    X_train = pd.read_csv(os.path.join(train_data_path, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(train_data_path, "y_train.csv")).squeeze()
    
    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("Training data is empty")

    # Load label encoder
    import joblib
    label_encoder_path = os.path.join(train_data_path, "label_encoder.pkl")
    label_encoder = joblib.load(label_encoder_path)

    model = DDI_RandomForest(
        n_estimators=Config.RF_N_ESTIMATORS,
        max_depth=Config.RF_MAX_DEPTH,
        random_state=Config.RANDOM_SEED,
    )

    print(f"   Training on {len(X_train)} drug pairs...")
    # Note: y_train values are offset by 1 (0 = negative, 1+ = interaction types)
    model.train(X_train.values, y_train.values, label_encoder=label_encoder)

    model_path = os.path.join(output_dir, "models")
    os.makedirs(model_path, exist_ok=True)

    model.save(os.path.join(model_path, "ddi_rf_model.pkl"))
    print(f"   Model saved to {model_path}/ddi_rf_model.pkl")

    feature_names = X_train.columns.tolist()
    importances = model.get_feature_importances()
    feat_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importances,
            }
        ).sort_values("importance", ascending=False)
    )
    feat_df.to_csv(os.path.join(output_dir, "feature_importances.csv"), index=False)
    print("   Feature importances saved")
    print("\n✅ MODEL TRAINING COMPLETE!")


def evaluate_model(output_dir):
    """Step 3: Evaluate model."""
    print("\n📈 STEP 3: EVALUATING MODEL")

    model_path = os.path.join(output_dir, "models", "ddi_rf_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run 'train' mode first.")
    
    model = DDI_RandomForest.load(model_path)

    train_data_path = os.path.join(output_dir, "train_test_data")
    test_files = [
        os.path.join(train_data_path, "X_test.csv"),
        os.path.join(train_data_path, "y_test.csv"),
    ]
    for file_path in test_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required file not found: {file_path}. Run 'process' mode first.")
    
    X_test = pd.read_csv(os.path.join(train_data_path, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(train_data_path, "y_test.csv")).squeeze()
    
    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Test data is empty")

    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(X_test.values, y_test.values)
    results["true_labels"] = y_test.values

    report_path = os.path.join(output_dir, "evaluation_report.txt")
    evaluator.generate_report(results, report_path)

    print(f"   Evaluation report saved to {report_path}")
    print("\n✅ MODEL EVALUATION COMPLETE!")


def generate_explanations(output_dir):
    """Step 4: Generate clinical explanations."""
    print("\n📝 STEP 4: GENERATING EXPLANATIONS")

    model_path = os.path.join(output_dir, "models", "ddi_rf_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run 'train' mode first.")
    
    model = DDI_RandomForest.load(model_path)
    
    if model.label_encoder is None:
        raise ValueError("Model's label encoder is missing. Model may be corrupted.")

    train_data_path = os.path.join(output_dir, "train_test_data")
    test_file = os.path.join(train_data_path, "X_test.csv")
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"Test data not found at {test_file}. Run 'process' mode first.")
    
    X_test = pd.read_csv(test_file)
    y_test = pd.read_csv(os.path.join(train_data_path, "y_test.csv")).squeeze()
    
    if len(X_test) == 0:
        raise ValueError("Test data is empty")

    exp_gen = ExplanationGenerator()

    explanations = []
    np.random.seed(Config.RANDOM_SEED)
    sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)

    for idx in sample_indices:
        X_sample = X_test.iloc[idx].values.reshape(1, -1)
        pred_class = model.predict(X_sample)[0]
        pred_proba = model.predict_proba(X_sample)[0]
        confidence = pred_proba[pred_class]

        feature_names = X_test.columns.tolist()
        top_features = model.get_top_features(feature_names, top_n=5)

        # Handle label decoding: 0 = negative, 1+ = interaction types (offset by 1)
        if pred_class == 0:
            interaction_type = "No Interaction"
        else:
            # Decode: subtract 1 to get original label, then inverse transform
            interaction_type = model.label_encoder.inverse_transform([pred_class - 1])[0]

        prediction_result = {
            "interaction_type": interaction_type,
            "confidence": confidence,
            "top_features": top_features,
        }

        explanation = exp_gen.generate_explanation(prediction_result)
        explanations.append(explanation)

        print(f"\n{'=' * 50}")
        print(f"Sample {idx + 1}:")
        print(explanation)

    exp_path = os.path.join(output_dir, "clinical_explanations.txt")
    with open(exp_path, "w") as f:
        for i, exp in enumerate(explanations):
            f.write(f"Sample {i + 1}:\n")
            f.write(exp)
            f.write("\n" + "=" * 50 + "\n\n")

    print(f"\n   Explanations saved to {exp_path}")
    print("\n✅ EXPLANATION GENERATION COMPLETE!")


if __name__ == "__main__":
    main()
