"""
Shared data loading, cleaning, and feature engineering.
Single source of truth imported by all retrieval modules.
"""

import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Product-type category lists
# ---------------------------------------------------------------------------
OUTERWEAR_TYPES = [
    "Jackets", "Rain Jacket", "Blazers", "Waistcoat", "Nehru Jackets", "Tracksuits",
]
TOP_TYPES = [
    "Tshirts", "Shirts", "Tops", "Sweatshirts", "Sweaters",
    "Tunics", "Kurtas", "Kurtis", "Camisoles", "Shrug",
]
BOTTOM_TYPES = [
    "Jeans", "Trousers", "Track Pants", "Shorts", "Skirts",
    "Leggings", "Capris", "Jeggings", "Lounge Pants",
]
SHOE_TYPES = [
    "Casual Shoes", "Formal Shoes", "Sports Shoes", "Sandals",
    "Heels", "Flats", "Flip Flops", "Booties", "Sports Sandals",
]
ACCESSORY_TYPES = [
    "Watches", "Belts", "Handbags", "Sunglasses", "Caps", "Hat",
    "Scarves", "Mufflers", "Backpacks", "Clutches", "Wallets",
    "Earrings", "Necklace and Chains", "Bracelet", "Ties",
]

# Reverse lookup: product_type label -> list of article types
TYPE_MAP: dict[str, list[str]] = {
    "Outerwear": OUTERWEAR_TYPES,
    "Top": TOP_TYPES,
    "Bottom": BOTTOM_TYPES,
    "Shoe": SHOE_TYPES,
    "Accessory": ACCESSORY_TYPES,
}

# Occasion -> allowed style values in dataset
OCCASION_TO_STYLE: dict[str, list[str]] = {
    "Party": ["Party"],
    "Formal": ["Formal", "Smart Casual"],
    "Sports": ["Sports"],
    "Ethnic": ["Ethnic"],
    "Casual": ["Casual"],
    "Travel": ["Casual", "Sports"],
    "Smart Casual": ["Smart Casual", "Formal"],
}

_STYLE_PATTERNS = {
    "Party": r"\b(party)\b",
    "Formal": r"\b(formal|office|work|business)\b",
    "Casual": r"\b(casual|daily|everyday)\b",
    "Sports": r"\b(sport|sports|gym|training|running)\b",
    "Ethnic": r"\b(ethnic|traditional|festive)\b",
}


# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------

def map_product_type(article_type: str) -> str:
    """Map articleType string to one of: Top/Bottom/Shoe/Outerwear/Accessory/Other."""
    if article_type in OUTERWEAR_TYPES:
        return "Outerwear"
    if article_type in TOP_TYPES:
        return "Top"
    if article_type in BOTTOM_TYPES:
        return "Bottom"
    if article_type in SHOE_TYPES:
        return "Shoe"
    if article_type in ACCESSORY_TYPES:
        return "Accessory"
    return "Other"


def map_season(season: str) -> str:
    """Map season string to weather label: cold / warm / any."""
    s = str(season).strip().lower()
    if s in ("winter", "fall"):
        return "cold"
    if s in ("summer", "spring"):
        return "warm"
    return "any"


def normalize_style(row: pd.Series) -> str:
    """
    Regex-based style normalizer.
    Overrides the usage column if the product name contains a stronger signal.
    Falls back to the original usage value.
    """
    name = str(row["name"]).lower()
    for label, pattern in _STYLE_PATTERNS.items():
        if re.search(pattern, name):
            return label
    return str(row["style"])


def build_text_feature(row: pd.Series) -> str:
    """Concatenate item attributes into a single TF-IDF text string."""
    parts = [
        str(row.get("name", "")),
        str(row.get("product_type", "")),
        str(row.get("color", "")),
        str(row.get("style", "")),
        str(row.get("weather", "")),
        str(row.get("gender", "")),
        str(row.get("articleType", "")),
    ]
    return " ".join(parts).lower()


def _safe_str(value) -> str:
    return "" if pd.isna(value) else str(value)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_raw(csv_path: str = "data/styles.csv") -> pd.DataFrame:
    """Load the raw styles.csv with on_bad_lines='skip'."""
    return pd.read_csv(csv_path, on_bad_lines="skip")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all filters and add engineered feature columns.

    Filters applied:
    - Keep gender in [Men, Women]
    - Keep masterCategory in [Apparel, Footwear, Accessories]
    - Drop rows missing usage, baseColour, season, productDisplayName
    - Remove product_type == 'Other'

    Columns added:
    - product_type, weather, color, style, name, text
    """
    df = df[
        df["gender"].isin(["Men", "Women"])
        & df["masterCategory"].isin(["Apparel", "Footwear", "Accessories"])
    ].copy()

    df = df.dropna(
        subset=["usage", "baseColour", "season", "productDisplayName"]
    ).reset_index(drop=True)

    df["color"] = df["baseColour"].apply(_safe_str)
    df["style"] = df["usage"].apply(_safe_str)
    df["name"] = df["productDisplayName"].apply(_safe_str)

    df["product_type"] = df["articleType"].apply(map_product_type)
    df["weather"] = df["season"].apply(map_season)

    # Style normalisation (regex override from product name)
    df["style"] = df.apply(normalize_style, axis=1)

    df["text"] = df.apply(build_text_feature, axis=1)

    df = df[df["product_type"] != "Other"].reset_index(drop=True)

    return df


def load_items_clean(
    parquet_path: str = "models/items_clean.parquet",
    csv_path: str = "data/styles.csv",
) -> pd.DataFrame:
    """
    Fast path: load cleaned items from parquet if it exists.
    Fallback: load CSV, clean, and return (does NOT save to disk).

    The parquet is produced by notebook 01 and preserves the exact row
    ordering required by the Annoy index.
    """
    p = Path(parquet_path)
    if p.exists():
        return pd.read_parquet(p)

    # Fallback: try root-level styles.csv if data/ path missing
    csv = Path(csv_path)
    if not csv.exists():
        csv = Path("styles.csv")

    raw = load_raw(str(csv))
    return clean(raw)
