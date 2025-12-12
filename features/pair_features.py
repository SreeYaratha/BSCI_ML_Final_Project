"""
Generate features for drug pairs
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import Config

warnings.filterwarnings("ignore")


class PairFeatureGenerator:
    def __init__(self, data_loader, drug_features_df):
        self.loader = data_loader
        self.drug_features = drug_features_df
        self.drug_to_idx = {}
        self.label_encoder = LabelEncoder()

    def _categorize_interaction(self, interaction_text):
        """Categorize interaction into detailed groups (30-50 categories for better granularity)."""
        if pd.isna(interaction_text) or not interaction_text:
            return "Unknown"
        
        text_lower = str(interaction_text).lower()
        
        # Detailed categorization with more specific categories
        
        # Metabolism interactions (more specific)
        if any(word in text_lower for word in ["cyp1a2", "cyp1a"]):
            return "CYP1A2_Interaction"
        elif any(word in text_lower for word in ["cyp2c9", "cyp2c19", "cyp2c"]):
            return "CYP2C_Interaction"
        elif any(word in text_lower for word in ["cyp2d6", "cyp2d"]):
            return "CYP2D6_Interaction"
        elif any(word in text_lower for word in ["cyp3a4", "cyp3a"]):
            return "CYP3A4_Interaction"
        elif any(word in text_lower for word in ["cyp450", "cytochrome", "p450"]):
            return "CYP450_General"
        elif any(word in text_lower for word in ["metabolism", "metabolize", "metabolic", "metabolized"]):
            return "Metabolism_General"
        
        # Cardiac interactions
        elif any(word in text_lower for word in ["qt", "prolongation", "qtc", "qt interval"]):
            return "QT_Prolongation"
        elif any(word in text_lower for word in ["arrhythmia", "torsades", "torsade", "ventricular"]):
            return "Cardiac_Arrhythmia"
        elif any(word in text_lower for word in ["cardiac", "heart", "myocardial"]):
            return "Cardiac_General"
        
        # Bleeding/Coagulation
        elif any(word in text_lower for word in ["warfarin", "coumarin"]):
            return "Warfarin_Interaction"
        elif any(word in text_lower for word in ["bleeding", "hemorrhage", "hemorrhagic"]):
            return "Bleeding_Risk"
        elif any(word in text_lower for word in ["coagulation", "anticoagulant", "clotting", "platelet"]):
            return "Coagulation_Disorder"
        
        # CNS interactions
        elif any(word in text_lower for word in ["sedation", "sedative", "drowsiness", "somnolence"]):
            return "Sedation"
        elif any(word in text_lower for word in ["cns depression", "central nervous system"]):
            return "CNS_Depression"
        elif any(word in text_lower for word in ["seizure", "convulsion", "epilepsy"]):
            return "Seizure_Risk"
        elif any(word in text_lower for word in ["serotonin", "serotonergic", "5-ht"]):
            return "Serotonin_Syndrome"
        
        # Organ toxicity
        elif any(word in text_lower for word in ["renal", "kidney", "nephrotoxic", "creatinine", "nephrotoxicity"]):
            return "Renal_Toxicity"
        elif any(word in text_lower for word in ["hepatic", "liver", "hepatotoxic", "hepatotoxicity"]):
            return "Hepatic_Toxicity"
        
        # Pharmacokinetic interactions
        elif any(word in text_lower for word in ["absorption", "bioavailability", "oral absorption"]):
            return "Absorption_Interaction"
        elif any(word in text_lower for word in ["excretion", "elimination", "clearance", "renal clearance"]):
            return "Excretion_Interaction"
        elif any(word in text_lower for word in ["protein binding", "plasma protein", "albumin"]):
            return "Protein_Binding"
        
        # Effect modifications
        elif any(word in text_lower for word in ["increase", "enhance", "potentiate", "augment", "elevate"]):
            if any(word in text_lower for word in ["toxicity", "toxic", "adverse", "side effect"]):
                return "Increased_Toxicity"
            elif any(word in text_lower for word in ["level", "concentration", "plasma", "serum"]):
                return "Increased_Levels"
            else:
                return "Increased_Effect"
        elif any(word in text_lower for word in ["decrease", "reduce", "diminish", "inhibit", "lower"]):
            if any(word in text_lower for word in ["efficacy", "effectiveness", "therapeutic"]):
                return "Decreased_Efficacy"
            elif any(word in text_lower for word in ["level", "concentration", "plasma", "serum"]):
                return "Decreased_Levels"
            else:
                return "Decreased_Effect"
        
        # Specific drug classes
        elif any(word in text_lower for word in ["antidepressant", "ssri", "snri", "tricyclic"]):
            return "Antidepressant_Interaction"
        elif any(word in text_lower for word in ["antipsychotic", "neuroleptic"]):
            return "Antipsychotic_Interaction"
        elif any(word in text_lower for word in ["diuretic", "thiazide", "loop diuretic"]):
            return "Diuretic_Interaction"
        elif any(word in text_lower for word in ["antibiotic", "antimicrobial", "antifungal"]):
            return "Antimicrobial_Interaction"
        
        # Other specific interactions
        elif any(word in text_lower for word in ["hypoglycemia", "hypoglycemic", "blood glucose", "blood sugar"]):
            return "Hypoglycemia_Risk"
        elif any(word in text_lower for word in ["hypertension", "blood pressure", "hypotension"]):
            return "Blood_Pressure_Effect"
        elif any(word in text_lower for word in ["electrolyte", "potassium", "magnesium", "sodium"]):
            return "Electrolyte_Imbalance"
        else:
            return "Other_Interaction"

    def generate_training_data(self):
        """
        Generate features for drug pairs with cold-start split.
        """
        print("Generating pair features with cold-start evaluation...")

        self.drug_to_idx = {row["drugbank_id"]: idx for idx, row in self.drug_features.iterrows()}

        ddi_df = self.loader.ddi_df

        ddi_to_drugbank = {}
        for _, row in self.drug_features.iterrows():
            if pd.notna(row["ddi_name"]):
                ddi_to_drugbank[row["ddi_name"]] = row["drugbank_id"]

        positive_pairs = []
        interaction_types = []
        for _, row in ddi_df.iterrows():
            drug1_ddi = row["drug1"]
            drug2_ddi = row["drug2"]

            if drug1_ddi not in ddi_to_drugbank or drug2_ddi not in ddi_to_drugbank:
                continue

            drug1_id = ddi_to_drugbank[drug1_ddi]
            drug2_id = ddi_to_drugbank[drug2_ddi]
            if drug1_id == drug2_id:
                continue

            positive_pairs.append((drug1_id, drug2_id))
            # Categorize interaction instead of using raw text
            categorized = self._categorize_interaction(row["interaction"])
            interaction_types.append(categorized)

        print(f"  Positive pairs: {len(positive_pairs)}")

        # Encode interaction types and offset by 1 to avoid conflict with negative class (0)
        y_positive = self.label_encoder.fit_transform(interaction_types) + 1
        print(f"  Interaction classes: {len(self.label_encoder.classes_)}")

        X_positive = self._generate_pair_features(positive_pairs)

        print("  Generating negative samples...")
        negative_pairs, X_negative = self._generate_negative_samples(len(positive_pairs))
        # Negative samples get label 0
        y_negative = np.zeros(len(negative_pairs), dtype=int)

        # Combine all pairs for cold-start split
        all_pairs = positive_pairs + negative_pairs
        X_all = np.vstack([X_positive, X_negative])
        y_all = np.concatenate([y_positive, y_negative])

        feature_names = self._get_feature_names()
        X_df = pd.DataFrame(X_all, columns=feature_names)

        print("  Performing cold-start split...")
        all_drugs = list(self.drug_to_idx.keys())
        np.random.seed(Config.RANDOM_SEED)
        np.random.shuffle(all_drugs)

        split_idx = int(len(all_drugs) * (1 - Config.TEST_DRUG_RATIO))
        train_drugs = set(all_drugs[:split_idx])
        test_drugs = set(all_drugs[split_idx:])

        train_indices = []
        test_indices = []
        # Split all pairs (positive and negative) based on cold-start
        for i, (drug1_id, drug2_id) in enumerate(all_pairs):
            if drug1_id in train_drugs and drug2_id in train_drugs:
                train_indices.append(i)
            elif drug1_id in test_drugs or drug2_id in test_drugs:
                test_indices.append(i)

        print(f"  Train drugs: {len(train_drugs)}, Test drugs: {len(test_drugs)}")
        print(f"  Train pairs: {len(train_indices)}, Test pairs: {len(test_indices)}")

        X_train = X_df.iloc[train_indices].reset_index(drop=True)
        y_train = pd.Series(y_all[train_indices])
        X_test = X_df.iloc[test_indices].reset_index(drop=True)
        y_test = pd.Series(y_all[test_indices])
        return X_train, y_train, X_test, y_test

    def _generate_pair_features(self, drug_pairs):
        """Generate features for list of drug pairs."""
        features_list = []
        for drug1_id, drug2_id in drug_pairs:
            idx1 = self.drug_to_idx.get(drug1_id)
            idx2 = self.drug_to_idx.get(drug2_id)
            if idx1 is None or idx2 is None:
                continue

            drug1 = self.drug_features.iloc[idx1]
            drug2 = self.drug_features.iloc[idx2]
            pair_features = self._combine_features(drug1, drug2)
            features_list.append(pair_features)
        return np.array(features_list)

    def _combine_features(self, drug1, drug2):
        """Combine features from two drugs."""
        exclude_cols = ["drugbank_id", "ddi_name", "name"]
        numeric_cols = [
            col
            for col in self.drug_features.columns
            if col not in exclude_cols and self.drug_features[col].dtype in [np.int64, np.float64]
        ]

        feat1 = drug1[numeric_cols].values.astype(float)
        feat2 = drug2[numeric_cols].values.astype(float)

        features = []
        features.extend(np.abs(feat1 - feat2))
        features.extend(feat1 * feat2)
        features.extend(feat1)
        features.extend(feat2)

        ratios = np.zeros_like(feat1)
        mask = feat2 != 0
        ratios[mask] = feat1[mask] / feat2[mask]
        features.extend(ratios)
        return np.array(features)

    def _generate_negative_samples(self, n_positive):
        """Generate negative (non-interacting) samples."""
        drug_ids = list(self.drug_to_idx.keys())
        n_drugs = len(drug_ids)

        negative_pairs = []
        max_attempts = n_positive * 5

        existing_pairs = set()
        ddi_df = self.loader.ddi_df
        ddi_to_drugbank = {}
        for _, row in self.drug_features.iterrows():
            if pd.notna(row["ddi_name"]):
                ddi_to_drugbank[row["ddi_name"]] = row["drugbank_id"]
        for _, row in ddi_df.iterrows():
            drug1_ddi = row["drug1"]
            drug2_ddi = row["drug2"]
            if drug1_ddi in ddi_to_drugbank and drug2_ddi in ddi_to_drugbank:
                pair = tuple(sorted([ddi_to_drugbank[drug1_ddi], ddi_to_drugbank[drug2_ddi]]))
                existing_pairs.add(pair)

        np.random.seed(Config.RANDOM_SEED)
        for _ in range(max_attempts):
            if len(negative_pairs) >= n_positive:
                break
            idx1, idx2 = np.random.choice(n_drugs, 2, replace=False)
            drug1_id = drug_ids[idx1]
            drug2_id = drug_ids[idx2]
            pair_key = tuple(sorted([drug1_id, drug2_id]))
            if pair_key not in existing_pairs:
                negative_pairs.append((drug1_id, drug2_id))

        print(f"    Generated {len(negative_pairs)} negative pairs")

        X_negative = self._generate_pair_features(negative_pairs)
        return negative_pairs, X_negative

    def _get_feature_names(self):
        """Generate descriptive feature names."""
        exclude_cols = ["drugbank_id", "ddi_name", "name"]
        numeric_cols = [
            col
            for col in self.drug_features.columns
            if col not in exclude_cols and self.drug_features[col].dtype in [np.int64, np.float64]
        ]

        feature_names = []
        for col in numeric_cols:
            feature_names.append(f"diff_{col}")
        for col in numeric_cols:
            feature_names.append(f"prod_{col}")
        for col in numeric_cols:
            feature_names.append(f"drug1_{col}")
        for col in numeric_cols:
            feature_names.append(f"drug2_{col}")
        for col in numeric_cols:
            feature_names.append(f"ratio_{col}")
        return feature_names
