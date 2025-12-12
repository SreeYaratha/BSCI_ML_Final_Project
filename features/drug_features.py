"""
Generate features for individual drugs from DrugBank data
"""
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from config import Config

warnings.filterwarnings("ignore")


class DrugFeatureGenerator:
    def __init__(self):
        self.feature_descriptions = {}

    def generate_features(self, drug_df):
        """
        Generate features for each drug.
        """
        print("Generating drug features...")

        features_list = []
        for idx, row in drug_df.iterrows():
            features = self._extract_features(row)
            features_list.append(features)
            if idx % 100 == 0 and idx > 0:
                print(f"  Processed {idx} drugs...")

        features_df = pd.DataFrame(features_list)

        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        features_df[numeric_cols] = features_df[numeric_cols].fillna(
            features_df[numeric_cols].mean()
        )

        print(f"Generated {len(features_df.columns)} features for {len(features_df)} drugs")
        return features_df

    def _extract_features(self, drug_row):
        """Extract features from a single drug row."""
        features = {
            "drugbank_id": drug_row.get("id", ""),
            "ddi_name": drug_row.get("ddi_name", ""),
        }

        smiles = self._get_smiles(drug_row)
        features.update(self._get_molecular_features(smiles))
        atc_codes = drug_row.get("atc", "")
        features.update(self._get_atc_features(atc_codes))
        features.update(self._get_drugbank_features(drug_row))
        return features

    def _get_smiles(self, drug_row):
        """Extract SMILES string if available."""
        for col in ["smiles", "canonical_smiles", "SMILES"]:
            if col in drug_row and not pd.isna(drug_row[col]):
                return str(drug_row[col])
        return ""

    def _get_molecular_features(self, smiles):
        """Generate molecular descriptors from SMILES."""
        features = {}
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                features["mol_weight"] = Descriptors.MolWt(mol)
                features["logp"] = Descriptors.MolLogP(mol)
                features["hbd"] = Descriptors.NumHDonors(mol)
                features["hba"] = Descriptors.NumHAcceptors(mol)
                features["rotatable_bonds"] = Descriptors.NumRotatableBonds(mol)
                features["heavy_atoms"] = mol.GetNumHeavyAtoms()
                features["ring_count"] = rdMolDescriptors.CalcNumRings(mol)

                if Config.USE_MOLECULAR_FEATURES and Config.FINGERPRINT_SIZE > 0:
                    fp = AllChem.GetMorganFingerprintAsBitVect(
                        mol, radius=2, nBits=Config.FINGERPRINT_SIZE
                    )
                    for i in range(min(50, Config.FINGERPRINT_SIZE)):
                        features[f"fp_{i}"] = fp[i]
            else:
                features.update(
                    {
                        k: np.nan
                        for k in [
                            "mol_weight",
                            "logp",
                            "hbd",
                            "hba",
                            "rotatable_bonds",
                            "heavy_atoms",
                            "ring_count",
                        ]
                    }
                )
        except Exception:
            features.update(
                {
                    k: np.nan
                    for k in [
                        "mol_weight",
                        "logp",
                        "hbd",
                        "hba",
                        "rotatable_bonds",
                        "heavy_atoms",
                        "ring_count",
                    ]
                }
            )
        return features

    def _get_atc_features(self, atc_codes):
        """Process ATC codes into features."""
        features = {}
        if pd.isna(atc_codes) or atc_codes == "":
            features["has_atc"] = 0
            features["atc_count"] = 0
            for code in [
                "A",
                "B",
                "C",
                "D",
                "G",
                "H",
                "J",
                "L",
                "M",
                "N",
                "P",
                "R",
                "S",
                "V",
            ]:
                features[f"atc_{code}"] = 0
        else:
            features["has_atc"] = 1
            if ";" in str(atc_codes):
                codes = [c.strip() for c in str(atc_codes).split(";")]
            else:
                codes = [str(atc_codes).strip()]
            features["atc_count"] = len(codes)

            atc_categories = {
                "A": "Alimentary tract and metabolism",
                "B": "Blood and blood forming organs",
                "C": "Cardiovascular system",
                "D": "Dermatologicals",
                "G": "Genito-urinary system and sex hormones",
                "H": "Systemic hormonal preparations",
                "J": "Antiinfectives for systemic use",
                "L": "Antineoplastic and immunomodulating agents",
                "M": "Musculo-skeletal system",
                "N": "Nervous system",
                "P": "Antiparasitic products",
                "R": "Respiratory system",
                "S": "Sensory organs",
                "V": "Various",
            }
            for code in atc_categories.keys():
                features[f"atc_{code}"] = 0
            for code in codes:
                if code and len(code) > 0:
                    first_letter = code[0].upper()
                    if first_letter in atc_categories:
                        features[f"atc_{first_letter}"] = 1
        return features

    def _get_drugbank_features(self, drug_row):
        """Extract features from DrugBank columns."""
        features = {}
        if "mass" in drug_row and not pd.isna(drug_row["mass"]):
            features["drugbank_mw"] = float(drug_row["mass"])
        if "description" in drug_row and not pd.isna(drug_row["description"]):
            features["desc_length"] = len(str(drug_row["description"]))
        else:
            features["desc_length"] = 0
        return features

    def get_feature_descriptions(self):
        """Get descriptions of all features for interpretability."""
        descriptions = {
            "mol_weight": "Molecular weight (g/mol)",
            "logp": "Log partition coefficient (lipophilicity)",
            "hbd": "Number of hydrogen bond donors",
            "hba": "Number of hydrogen bond acceptors",
            "rotatable_bonds": "Number of rotatable bonds",
            "heavy_atoms": "Number of non-hydrogen atoms",
            "ring_count": "Number of rings in molecule",
            "has_atc": "Has ATC classification (1) or not (0)",
            "atc_count": "Number of ATC codes assigned",
            "drugbank_mw": "Molecular weight from DrugBank",
            "desc_length": "Length of drug description",
        }
        atc_map = {
            "A": "Alimentary tract and metabolism",
            "B": "Blood and blood forming organs",
            "C": "Cardiovascular system",
            "D": "Dermatologicals",
            "G": "Genito-urinary system and sex hormones",
            "H": "Systemic hormonal preparations",
            "J": "Antiinfectives for systemic use",
            "L": "Antineoplastic and immunomodulating agents",
            "M": "Musculo-skeletal system",
            "N": "Nervous system",
            "P": "Antiparasitic products",
            "R": "Respiratory system",
            "S": "Sensory organs",
            "V": "Various",
        }
        for code, desc in atc_map.items():
            descriptions[f"atc_{code}"] = f"ATC category {code}: {desc}"
        return descriptions
