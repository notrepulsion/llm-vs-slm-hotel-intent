"""
Data Preparation Utilities for LLM vs SLM Hotel Intent Classification

This module provides functions for loading, preprocessing, and formatting
the GYDE hotel dataset for fine-tuning and evaluation.

Author: [Author Name]
Institution: IIT Delhi
Date: November 2025
"""

import json
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split


# Domain mappings for 7-class classification
DOMAIN_MAPPING = {
    "Pre-Arrival": "Pre-Arrival",
    "1. Pre-Arrival": "Pre-Arrival",
    "In-Stay": "In-Stay Experience",
    "2. In-Stay Experience": "In-Stay Experience",
    "Upsells": "Upsells & Ancillary Revenue",
    "3. Upsells & Services": "Upsells & Ancillary Revenue",
    "Support": "Guest Support & Resolution",
    "4. Support & Resolution": "Guest Support & Resolution",
    "Arrival": "Arrival & Onboarding",
    "5. Arrival/Departure": "Arrival & Onboarding",
    "Departure": "Departure & Billing",
    "Post-Stay": "Post-Stay & Loyalty",
    "6. Post-Stay": "Post-Stay & Loyalty",
}

ALL_DOMAINS = [
    "Pre-Arrival",
    "Arrival & Onboarding",
    "In-Stay Experience",
    "Upsells & Ancillary Revenue",
    "Guest Support & Resolution",
    "Departure & Billing",
    "Post-Stay & Loyalty",
]


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load hotel dataset from CSV file.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame with hotel queries
    """
    df = pd.read_csv(filepath)
    return df


def map_domain(domain: str) -> str:
    """
    Map raw domain labels to standardized 7-class domains.

    Args:
        domain: Raw domain string from dataset

    Returns:
        Standardized domain name
    """
    domain_lower = str(domain).lower()

    if "pre-arrival" in domain_lower or "pre arrival" in domain_lower:
        return "Pre-Arrival"
    elif "in-stay" in domain_lower or "in stay" in domain_lower:
        return "In-Stay Experience"
    elif (
        "upsell" in domain_lower
        or "ancillary" in domain_lower
        or "service" in domain_lower
    ):
        return "Upsells & Ancillary Revenue"
    elif "support" in domain_lower or "resolution" in domain_lower:
        return "Guest Support & Resolution"
    elif "arrival" in domain_lower and "departure" in domain_lower:
        return "Arrival & Onboarding"
    elif "arrival" in domain_lower:
        return "Arrival & Onboarding"
    elif "departure" in domain_lower or "billing" in domain_lower:
        return "Departure & Billing"
    elif (
        "post-stay" in domain_lower
        or "post stay" in domain_lower
        or "loyalty" in domain_lower
    ):
        return "Post-Stay & Loyalty"
    else:
        return domain


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare dataset with standardized domain labels.

    Args:
        df: Raw DataFrame

    Returns:
        Processed DataFrame with Domain_Mapped column
    """
    df = df.copy()
    df["Domain_Mapped"] = df["Domain"].apply(map_domain)
    return df


def create_train_test_split(
    df: pd.DataFrame, test_size: int = 500, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train/test split.

    Args:
        df: Prepared DataFrame
        test_size: Number of test samples
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, test_df)
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["Domain_Mapped"], random_state=random_state
    )
    return train_df, test_df


def format_for_finetuning(df: pd.DataFrame) -> List[Dict]:
    """
    Format DataFrame for SFT fine-tuning.

    Args:
        df: DataFrame with Query, Intent, Domain_Mapped columns

    Returns:
        List of dictionaries with text, intent_label, domain_label
    """
    data = []
    for _, row in df.iterrows():
        data.append(
            {
                "text": row["Query"],
                "intent_label": row["Intent"],
                "domain_label": row["Domain_Mapped"],
            }
        )
    return data


def format_for_evaluation(df: pd.DataFrame) -> List[Dict]:
    """
    Format DataFrame for model evaluation.

    Args:
        df: DataFrame with Query, Intent, Domain_Mapped, Subcategory columns

    Returns:
        List of dictionaries for evaluation
    """
    data = []
    for idx, (_, row) in enumerate(df.iterrows()):
        data.append(
            {
                "id": f"T{idx + 1:03d}",
                "query": row["Query"],
                "ground_truth_intent": row["Intent"],
                "ground_truth_domain": row["Domain_Mapped"],
                "subcategory": row.get("Subcategory", "unknown"),
            }
        )
    return data


def format_llama_chat(query: str, domain: str = None) -> str:
    """
    Format query using Llama-3.2 chat template.

    Args:
        query: User query text
        domain: Target domain (for training) or None (for inference)

    Returns:
        Formatted chat template string
    """
    if domain:
        # Training format
        return f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Classify this hotel query into one department: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{domain}<|eot_id|>"""
    else:
        # Inference format
        return f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Classify this hotel query into one department: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


def save_json(data: List[Dict], filepath: str) -> None:
    """Save data to JSON file."""
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> List[Dict]:
    """Load data from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    # Example usage
    print("Loading dataset...")
    df = load_dataset("../data/hotel_ai_dataset.csv")

    print("Preparing dataset...")
    df = prepare_dataset(df)

    print(f"Total samples: {len(df)}")
    print(f"\nDomain distribution:")
    print(df["Domain_Mapped"].value_counts())

    print("\nCreating train/test split...")
    train_df, test_df = create_train_test_split(df)
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
