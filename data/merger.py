"""
Merge DDI and DrugBank datasets using fuzzy matching.
"""
import re
import pandas as pd
from rapidfuzz import fuzz
from tqdm import tqdm

from config import Config


class DataMerger:
    def __init__(self, data_loader):
        self.loader = data_loader
        self.mapping = {}  # DDI name -> DrugBank ID
        self.stats = {}

    def clean_drug_name(self, name):
        """Clean drug name for matching."""
        if pd.isna(name):
            return ""

        name = str(name).lower()
        suffixes = [
            "tablet",
            "capsule",
            "injection",
            "solution",
            "cream",
            "ointment",
            "syrup",
            "suspension",
            "film",
            "patch",
        ]
        for suffix in suffixes:
            name = re.sub(fr"\b{suffix}\b", "", name)

        name = re.sub(r"[^\w\s]", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        return name

    def merge_datasets(self, sample_size=1000, similarity_threshold=75):
        """
        Merge DDI drugs with DrugBank using fuzzy matching.
        """
        print(f"Merging datasets (sample={sample_size}, threshold={similarity_threshold})")

        interaction_counts = self.loader.get_interaction_counts()
        top_ddi_drugs = interaction_counts.nlargest(sample_size).index.tolist()

        drugbank_df = self.loader.load_drugbank()

        print("  Cleaning drug names...")
        ddi_clean = {drug: self.clean_drug_name(drug) for drug in top_ddi_drugs}
        drugbank_clean = {
            idx: self.clean_drug_name(row["name"]) for idx, row in drugbank_df.iterrows()
        }

        print("  Performing fuzzy matching...")
        matches = []
        used_drugbank = set()

        for ddi_name, ddi_clean_name in tqdm(ddi_clean.items()):
            if not ddi_clean_name:
                continue

            best_score = 0
            best_idx = None

            for db_idx, db_clean_name in drugbank_clean.items():
                if db_idx in used_drugbank or not db_clean_name:
                    continue

                score = fuzz.token_sort_ratio(ddi_clean_name, db_clean_name)
                if score > best_score and score >= similarity_threshold:
                    best_score = score
                    best_idx = db_idx

            if best_idx is not None:
                matches.append(
                    {
                        "ddi_name": ddi_name,
                        "drugbank_id": drugbank_df.loc[best_idx, "id"],
                        "drugbank_name": drugbank_df.loc[best_idx, "name"],
                        "match_score": best_score,
                    }
                )
                used_drugbank.add(best_idx)
                self.mapping[ddi_name] = drugbank_df.loc[best_idx, "id"]

        matches_df = pd.DataFrame(matches)
        if len(matches_df) == 0:
            print("Warning: No matches found. Try lowering similarity_threshold.")
            return pd.DataFrame()

        matched_ids = matches_df["drugbank_id"].unique()
        merged_df = drugbank_df[drugbank_df["id"].isin(matched_ids)].copy()

        name_map = dict(zip(matches_df["drugbank_id"], matches_df["ddi_name"]))
        merged_df["ddi_name"] = merged_df["id"].map(name_map)

        self.stats = {
            "ddi_drugs_considered": len(top_ddi_drugs),
            "successful_matches": len(matches),
            "match_rate": len(matches) / len(top_ddi_drugs),
            "avg_match_score": matches_df["match_score"].mean(),
        }

        print("\nMerge Results:")
        print(f"  DDI drugs considered: {self.stats['ddi_drugs_considered']}")
        print(
            f"  Successfully matched: {self.stats['successful_matches']} "
            f"({self.stats['match_rate']:.1%})"
        )
        print(f"  Average match score: {self.stats['avg_match_score']:.1f}")

        print("\nSample matches:")
        for match in matches_df.head(3).itertuples():
            print(f"  {match.ddi_name} → {match.drugbank_name} ({match.match_score})")
        return merged_df

    def map_ddi_to_drugbank(self, ddi_name):
        """Map DDI drug name to DrugBank ID."""
        return self.mapping.get(ddi_name)
