"""
Random Forest model for DDI prediction
"""
import warnings

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")


class DDI_RandomForest:
    def __init__(self, n_estimators=100, max_depth=20, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = None
        self.label_encoder = LabelEncoder()
        self.feature_importances_ = None
        self.classes_ = None

    def train(self, X, y, label_encoder=None, use_validation_split=True):
        """
        Train Random Forest model.
        
        Args:
            X: Feature matrix
            y: Labels (0 = negative, 1+ = interaction types offset by 1)
            label_encoder: LabelEncoder from PairFeatureGenerator (required for explanations)
            use_validation_split: If True, create internal validation split (default False - we already have cold-start split)
        """
        print(f"Training Random Forest (n_estimators={self.n_estimators})...")

        if label_encoder is not None:
            self.label_encoder = label_encoder

        if use_validation_split:
            # Check if stratification is possible (need at least 2 samples per class)
            from collections import Counter
            class_counts = Counter(y)
            min_class_count = min(class_counts.values())
            
            if min_class_count >= 2:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=self.random_state, stratify=y
                )
            else:
                print(f"  Warning: Some classes have < 2 samples. Using non-stratified split.")
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y, test_size=0.2, random_state=self.random_state
                )
            print(f"  Training samples: {len(X_train)}")
            print(f"  Validation samples: {len(X_val)}")
        else:
            X_train, y_train = X, y
            X_val, y_val = None, None
            print(f"  Training samples: {len(X_train)}")
            print("  (Using pre-split data, no internal validation split)")

        print(f"  Unique classes: {len(np.unique(y))}")

        # Use fewer cores and less memory per tree for large datasets
        import os
        n_cores = min(4, os.cpu_count() or 1)  # Limit to 4 cores to reduce memory
        
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=n_cores,  # Limit cores to reduce memory pressure
            class_weight="balanced",
            verbose=1,  # Show progress
            max_samples=0.5,  # Use 50% of samples per tree to significantly reduce memory
            max_features='sqrt',  # Use sqrt of features instead of all (default)
        )
        self.model.fit(X_train, y_train)

        self.feature_importances_ = self.model.feature_importances_

        y_train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_train_pred)
        train_f1 = f1_score(y_train, y_train_pred, average="weighted")

        self.classes_ = self.model.classes_

        print("\nTraining Results:")
        print(f"  Training Accuracy: {train_accuracy:.4f}")
        print(f"  Training F1-score: {train_f1:.4f}")

        if X_val is not None and y_val is not None:
            y_val_pred = self.model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_val_pred)
            val_f1 = f1_score(y_val, y_val_pred, average="weighted")
            print(f"  Validation Accuracy: {val_accuracy:.4f}")
            print(f"  Validation F1-score: {val_f1:.4f}")

            print("\nPer-class performance (top 5 by support):")
            class_report = classification_report(y_val, y_val_pred, output_dict=True)
            classes_by_support = []
            for class_name, metrics in class_report.items():
                if class_name.isdigit():
                    classes_by_support.append((int(class_name), metrics["support"]))
            classes_by_support.sort(key=lambda x: x[1], reverse=True)
            for class_idx, support in classes_by_support[:5]:
                metrics = class_report[str(class_idx)]
                print(
                    f"  Class {class_idx}: "
                    f"Precision={metrics['precision']:.3f}, "
                    f"Recall={metrics['recall']:.3f}, "
                    f"F1={metrics['f1-score']:.3f}, "
                    f"Support={support}"
                )

            return {
                "train_accuracy": train_accuracy,
                "val_accuracy": val_accuracy,
                "train_f1": train_f1,
                "val_f1": val_f1,
            }
        else:
            return {
                "train_accuracy": train_accuracy,
                "train_f1": train_f1,
            }

    def predict(self, X):
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X):
        """Get prediction probabilities."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)

    def get_feature_importances(self):
        """Get feature importance scores."""
        if self.feature_importances_ is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.feature_importances_

    def get_top_features(self, feature_names, top_n=10):
        """Get top N most important features."""
        importances = self.get_feature_importances()
        indices = np.argsort(importances)[::-1]

        top_features = []
        for i in range(min(top_n, len(importances))):
            idx = indices[i]
            top_features.append(
                {
                    "feature": feature_names[idx],
                    "importance": importances[idx],
                    "rank": i + 1,
                }
            )
        return top_features

    def save(self, filepath):
        """Save model to file."""
        model_data = {
            "model": self.model,
            "label_encoder": self.label_encoder,
            "feature_importances": self.feature_importances_,
            "classes": self.classes_,
            "params": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "random_state": self.random_state,
            },
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        """Load model from file."""
        model_data = joblib.load(filepath)
        instance = cls(
            n_estimators=model_data["params"]["n_estimators"],
            max_depth=model_data["params"]["max_depth"],
            random_state=model_data["params"]["random_state"],
        )
        instance.model = model_data["model"]
        instance.label_encoder = model_data["label_encoder"]
        instance.feature_importances_ = model_data["feature_importances"]
        instance.classes_ = model_data["classes"]
        print(f"Model loaded from {filepath}")
        return instance

    def evaluate(self, X_test, y_test):
        """Evaluate model on test data."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        return {
            "accuracy": accuracy,
            "f1_score": f1,
            "predictions": y_pred,
        }
