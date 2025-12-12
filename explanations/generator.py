"""
Generate clinical explanations for DDI predictions
"""
from typing import Dict, List


class ExplanationGenerator:
    def __init__(self):
        self.templates = self._load_templates()

    def _load_templates(self):
        """Load clinical explanation templates."""
        return {
            "CYP450 Inhibition": {
                "mechanism": "Drug A inhibits cytochrome P450 enzymes that metabolize Drug B",
                "clinical_effect": "Increased plasma levels of Drug B, risk of toxicity",
                "monitoring": [
                    "Therapeutic drug monitoring",
                    "Liver function tests",
                    "Watch for side effects",
                ],
                "actions": [
                    "Consider dose reduction",
                    "Monitor closely",
                    "Use alternative if possible",
                ],
            },
            "QT Prolongation": {
                "mechanism": "Both drugs affect cardiac ion channels, prolonging QT interval",
                "clinical_effect": "Risk of Torsades de Pointes and sudden cardiac death",
                "monitoring": [
                    "Baseline ECG",
                    "Repeat ECG after initiation",
                    "Monitor electrolytes",
                ],
                "actions": [
                    "Avoid in high-risk patients",
                    "Consider alternative",
                    "Monitor ECG",
                ],
            },
            "Increased Bleeding Risk": {
                "mechanism": "Additive effects on coagulation pathways",
                "clinical_effect": "Increased risk of bleeding complications",
                "monitoring": ["Monitor INR if on warfarin", "Check for signs of bleeding"],
                "actions": ["Consider lower doses", "Monitor coagulation parameters"],
            },
            "CNS Depression": {
                "mechanism": "Additive sedative effects on central nervous system",
                "clinical_effect": "Increased drowsiness, impaired cognition, respiratory depression",
                "monitoring": ["Assess level of consciousness", "Monitor respiratory rate"],
                "actions": ["Avoid driving/operating machinery", "Start with lower doses"],
            },
            "Renal Toxicity": {
                "mechanism": "Additive nephrotoxic effects",
                "clinical_effect": "Increased risk of kidney damage",
                "monitoring": ["Monitor renal function", "Check creatinine levels"],
                "actions": ["Ensure adequate hydration", "Monitor kidney function"],
            },
        }

    def generate_explanation(self, prediction_result: Dict) -> str:
        """
        Generate clinical explanation for a prediction.
        """
        interaction_type = prediction_result.get("interaction_type", "Unknown Interaction")
        confidence = prediction_result.get("confidence", 0.5)
        top_features = prediction_result.get("top_features", [])

        # Handle "No Interaction" case
        if interaction_type == "No Interaction":
            return self._generate_no_interaction_explanation(confidence, top_features)

        template = self.templates.get(interaction_type, self._get_generic_template())

        explanation_parts = []
        confidence_level = self._get_confidence_level(confidence)
        explanation_parts.append(f"🔍 **Prediction: {interaction_type}**")
        explanation_parts.append(f"   Confidence: {confidence_level} ({confidence:.1%})")
        explanation_parts.append("")

        explanation_parts.append("**Mechanism of Interaction:**")
        explanation_parts.append(f"  {template['mechanism']}")
        explanation_parts.append("")

        explanation_parts.append("**Potential Clinical Effect:**")
        explanation_parts.append(f"  {template['clinical_effect']}")
        explanation_parts.append("")

        if top_features:
            explanation_parts.append("**Key Contributing Factors:**")
            for i, feat in enumerate(top_features[:3], 1):
                feat_name = feat.get("feature", "Unknown")
                clinical_meaning = self._feature_to_clinical(feat_name)
                explanation_parts.append(f"  {i}. {clinical_meaning}")
            explanation_parts.append("")

        explanation_parts.append("**Recommended Monitoring:**")
        for i, item in enumerate(template["monitoring"][:3], 1):
            explanation_parts.append(f"  {i}. {item}")
        explanation_parts.append("")

        explanation_parts.append("**Suggested Actions:**")
        for i, action in enumerate(template["actions"][:3], 1):
            explanation_parts.append(f"  {i}. {action}")

        if confidence < 0.6:
            explanation_parts.append("")
            explanation_parts.append(
                "⚠️ **Note:** Prediction confidence is moderate. Clinical judgment is advised."
            )
        return "\n".join(explanation_parts)

    def _get_generic_template(self):
        """Get generic template for unknown interaction types."""
        return {
            "mechanism": "Pharmacodynamic or pharmacokinetic interaction affecting drug response",
            "clinical_effect": "Altered therapeutic effect or increased risk of adverse reactions",
            "monitoring": [
                "Monitor for unexpected side effects",
                "Assess therapeutic response",
                "Consider therapeutic drug monitoring if available",
            ],
            "actions": [
                "Monitor patient closely",
                "Consider dose adjustment if needed",
                "Document potential interaction in patient record",
            ],
        }

    def _get_confidence_level(self, confidence):
        """Convert confidence score to level description."""
        if confidence >= 0.9:
            return "Very High"
        if confidence >= 0.8:
            return "High"
        if confidence >= 0.7:
            return "Moderate-High"
        if confidence >= 0.6:
            return "Moderate"
        if confidence >= 0.5:
            return "Low-Moderate"
        return "Low"

    def _feature_to_clinical(self, feature_name):
        """Convert feature name to clinical concept."""
        mappings = {
            "logp": "Lipid solubility difference",
            "mol_weight": "Molecular size difference",
            "hbd": "Hydrogen bonding capacity difference",
            "hba": "Hydrogen bond acceptor difference",
            "atc_": "Therapeutic class similarity",
            "diff_": "Property difference between drugs",
            "prod_": "Interaction between drug properties",
            "ratio_": "Property ratio between drugs",
        }
        for pattern, meaning in mappings.items():
            if pattern in feature_name.lower():
                return meaning
        for prefix in ["diff_", "prod_", "drug1_", "drug2_", "ratio_"]:
            if feature_name.startswith(prefix):
                base_feature = feature_name[len(prefix) :]
                return f"{self._feature_to_clinical(base_feature)} ({prefix[:-1]})"
        return f"Feature: {feature_name}"

    def generate_batch_explanations(self, predictions: List[Dict]) -> List[str]:
        """Generate explanations for multiple predictions."""
        explanations = []
        for pred in predictions:
            explanations.append(self.generate_explanation(pred))
        return explanations

    def _generate_no_interaction_explanation(self, confidence, top_features):
        """Generate explanation for no interaction prediction."""
        explanation_parts = []
        confidence_level = self._get_confidence_level(confidence)
        explanation_parts.append(f"🔍 **Prediction: No Interaction**")
        explanation_parts.append(f"   Confidence: {confidence_level} ({confidence:.1%})")
        explanation_parts.append("")
        explanation_parts.append("**Clinical Interpretation:**")
        explanation_parts.append("  No significant drug-drug interaction predicted between these medications.")
        explanation_parts.append("")
        if top_features:
            explanation_parts.append("**Supporting Factors:**")
            for i, feat in enumerate(top_features[:3], 1):
                feat_name = feat.get("feature", "Unknown")
                clinical_meaning = self._feature_to_clinical(feat_name)
                explanation_parts.append(f"  {i}. {clinical_meaning}")
            explanation_parts.append("")
        explanation_parts.append("**Note:**")
        explanation_parts.append("  While no interaction is predicted, always monitor patients for unexpected effects.")
        explanation_parts.append("  Clinical judgment and patient-specific factors should always be considered.")
        return "\n".join(explanation_parts)

    def add_template(self, interaction_type: str, template: Dict):
        """Add a new explanation template."""
        self.templates[interaction_type] = template
        print(f"Added template for '{interaction_type}'")
