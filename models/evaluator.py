"""
Model evaluation utilities
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class ModelEvaluator:
    def __init__(self, model):
        self.model = model

    def evaluate(self, X_test, y_test):
        """
        Comprehensive model evaluation.
        """
        print("Evaluating model...")

        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")

        class_report = classification_report(y_test, y_pred, output_dict=True)

        print("\nEvaluation Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-score (macro): {f1_macro:.4f}")
        print(f"  F1-score (weighted): {f1_weighted:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")

        return {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "precision": precision,
            "recall": recall,
            "classification_report": class_report,
            "predictions": y_pred,
            "probabilities": y_pred_proba,
        }

    def generate_report(self, results, output_path):
        """
        Generate detailed evaluation report.
        """
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("DDI PREDICTION MODEL EVALUATION REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")

        report_lines.append("OVERALL METRICS:")
        report_lines.append(f"Accuracy: {results['accuracy']:.4f}")
        report_lines.append(f"F1-score (macro): {results['f1_macro']:.4f}")
        report_lines.append(f"F1-score (weighted): {results['f1_weighted']:.4f}")
        report_lines.append(f"Precision (weighted): {results['precision']:.4f}")
        report_lines.append(f"Recall (weighted): {results['recall']:.4f}")
        report_lines.append("")

        report_lines.append("TOP 10 CLASSES BY SAMPLE COUNT:")
        class_report = results["classification_report"]
        classes_info = []
        for class_name, metrics in class_report.items():
            if class_name.isdigit():
                class_idx = int(class_name)
                classes_info.append(
                    {
                        "class": class_idx,
                        "precision": metrics["precision"],
                        "recall": metrics["recall"],
                        "f1": metrics["f1-score"],
                        "support": metrics["support"],
                    }
                )
        classes_info.sort(key=lambda x: x["support"], reverse=True)
        for class_info in classes_info[:10]:
            report_lines.append(
                f"  Class {class_info['class']}: "
                f"Precision={class_info['precision']:.3f}, "
                f"Recall={class_info['recall']:.3f}, "
                f"F1={class_info['f1']:.3f}, "
                f"Support={class_info['support']}"
            )

        report_lines.append("")
        report_lines.append("CONFUSION MATRIX SUMMARY:")

        y_test = results.get("true_labels", [])
        y_pred = results["predictions"]
        if len(y_test) > 0:
            cm = confusion_matrix(y_test, y_pred)
            confused_pairs = []
            n_classes = cm.shape[0]
            for i in range(n_classes):
                for j in range(n_classes):
                    if i != j and cm[i, j] > 0:
                        confused_pairs.append((i, j, cm[i, j]))
            confused_pairs.sort(key=lambda x: x[2], reverse=True)
            report_lines.append(f"  Total misclassifications: {np.sum(cm) - np.trace(cm)}")
            if confused_pairs:
                report_lines.append("  Top confused class pairs:")
                for i, j, count in confused_pairs[:5]:
                    report_lines.append(f"    {i} → {j}: {count} samples")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write("\n".join(report_lines))
        print(f"Report saved to {output_path}")

        self._create_visualizations(results, os.path.dirname(output_path))

    def _create_visualizations(self, results, output_dir):
        """Create visualization plots."""
        y_test = results.get("true_labels", [])
        y_pred = results["predictions"]
        if len(y_test) > 0:
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
            plt.title("Confusion Matrix")
            plt.ylabel("True Label")
            plt.xlabel("Predicted Label")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
            plt.close()
            print(f"  Confusion matrix saved to {output_dir}/confusion_matrix.png")
