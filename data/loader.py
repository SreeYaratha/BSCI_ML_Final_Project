"""
Data loading for DDI and DrugBank datasets
"""
import pandas as pd
import numpy as np

from config import Config


class DataLoader:
    def __init__(self, ddi_path, drugbank_path):
        self.ddi_path = ddi_path
        self.drugbank_path = drugbank_path
        self.ddi_df = None
        self.drugbank_df = None

    def load_ddi(self):
        """Load Kaggle DDI dataset."""
        print(f"Loading DDI data from {self.ddi_path}")
        self.ddi_df = pd.read_csv(self.ddi_path)

        self.ddi_df = self.ddi_df.rename(
            columns={
                Config.DDI_COLUMNS["drug1"]: "drug1",
                Config.DDI_COLUMNS["drug2"]: "drug2",
                Config.DDI_COLUMNS["interaction"]: "interaction",
            }
        )

        print(f"  Loaded {len(self.ddi_df)} DDI records")
        print(f"  Unique drugs: {len(self.get_unique_drugs())}")
        print(f"  Interaction types: {len(self.ddi_df['interaction'].unique())}")
        return self.ddi_df

    def load_drugbank(self):
        """Load DrugBank dataset."""
        print(f"Loading DrugBank data from {self.drugbank_path}")
        self.drugbank_df = pd.read_csv(self.drugbank_path)

        rename_dict = {}
        for key, col in Config.DRUGBANK_COLUMNS.items():
            if col in self.drugbank_df.columns:
                rename_dict[col] = key
        self.drugbank_df = self.drugbank_df.rename(columns=rename_dict)

        print(f"  Loaded {len(self.drugbank_df)} DrugBank records")
        return self.drugbank_df

    def get_unique_drugs(self):
        """Get all unique drug names from DDI dataset."""
        if self.ddi_df is None:
            self.load_ddi()
        drugs1 = self.ddi_df["drug1"].unique()
        drugs2 = self.ddi_df["drug2"].unique()
        return np.unique(np.concatenate([drugs1, drugs2]))

    def get_interaction_counts(self):
        """Count interactions per drug."""
        if self.ddi_df is None:
            self.load_ddi()

        counts1 = self.ddi_df["drug1"].value_counts()
        counts2 = self.ddi_df["drug2"].value_counts()

        all_counts = pd.concat([counts1, counts2], axis=1).fillna(0)
        all_counts.columns = ["as_drug1", "as_drug2"]
        all_counts["total"] = all_counts["as_drug1"] + all_counts["as_drug2"]
        return all_counts["total"]
