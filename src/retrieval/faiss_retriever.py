"""
FAISS + sentence-transformers semantic retriever.

Refactored from backend.py with two key fixes:
  1. Load-or-build: loads the FAISS index from disk on subsequent runs
     instead of rebuilding from scratch every time.
  2. API keys loaded from .env via python-dotenv (not hardcoded).

The index covers a sample of 3,000 items (configurable) encoded with
sentence-transformers/all-MiniLM-L6-v2.
"""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.preprocessing import (
    OCCASION_TO_STYLE,
    clean,
    load_raw,
    map_product_type,
    map_season,
    normalize_style,
)

load_dotenv()

_OUTERWEAR = [
    "Jackets", "Rain Jacket", "Blazers", "Waistcoat",
    "Nehru Jackets", "Tracksuits",
]


def _get_categories(weather: str) -> list[str]:
    cats = ["Top", "Bottom", "Shoe"]
    if weather == "cold":
        cats.append("Outerwear")
    cats.append("Accessory")
    return cats


class FAISSRetriever:
    """Semantic similarity retriever using FAISS and sentence-transformers."""

    def __init__(
        self,
        index_path: str = "models/faiss_index",
        csv_path: str = "data/styles.csv",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        sample_size: int = 3000,
        random_state: int = 42,
    ) -> None:
        self._index_path = index_path
        self._csv_path = csv_path
        self._model_name = model_name
        self._sample_size = sample_size
        self._random_state = random_state
        self._vectorstore: FAISS | None = None
        self._embeddings = None
        self._df: pd.DataFrame | None = None

        self._load_or_build()

    # ------------------------------------------------------------------
    # Internal setup
    # ------------------------------------------------------------------

    def _get_embeddings(self):
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._model_name,
                model_kwargs={"device": "cpu"},
            )
        return self._embeddings

    def _load_or_build(self) -> None:
        idx = Path(self._index_path)
        if idx.exists() and any(idx.iterdir()):
            self._vectorstore = FAISS.load_local(
                str(idx),
                self._get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            return

        # Build from scratch
        csv = Path(self._csv_path)
        if not csv.exists():
            csv = Path("styles.csv")

        raw = load_raw(str(csv))
        df = clean(raw)
        df = df[df["product_type"] != "Other"].reset_index(drop=True)

        sample_size = min(self._sample_size, len(df))
        df_sample = df.sample(sample_size, random_state=self._random_state)
        self._df = df_sample

        docs = [
            Document(
                page_content=row["text"],
                metadata={
                    "name": row["name"],
                    "type": row["product_type"],
                    "color": row["color"],
                    "style": row["style"],
                    "weather": row["weather"],
                    "gender": row["gender"],
                },
            )
            for _, row in df_sample.iterrows()
        ]

        self._vectorstore = FAISS.from_documents(docs, self._get_embeddings())
        idx.mkdir(parents=True, exist_ok=True)
        self._vectorstore.save_local(str(idx))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query: str,
        k: int = 80,
    ) -> list[Document]:
        """Run a semantic similarity search against the FAISS index."""
        return self._vectorstore.similarity_search(query, k=k)

    def retrieve_candidates(
        self, context: dict
    ) -> dict[str, list[Document]]:
        """
        Full candidate retrieval pipeline (from backend.py).

        Retrieves top candidates per clothing category applying a
        4-level fallback chain:
          1. Strict: type + style + weather + gender
          2. Relax weather, keep style + gender
          3. Relax gender, keep style
          4. Type only
        """
        weather = context.get("weather", "unknown")
        occasion = context.get("occasion", "unknown")
        style = context.get("style", "unknown")
        gender = context.get("gender")
        categories = _get_categories(weather)

        allowed_styles = OCCASION_TO_STYLE.get(occasion, [style, "Casual"])
        candidates: dict[str, list[Document]] = {}

        for cat in categories:
            if cat == "Bottom" and weather == "cold":
                query = f"Jeans Trousers {style} {occasion}"
            else:
                query = f"{cat} {style} {occasion}"

            results = self._vectorstore.similarity_search(query, k=80)

            # Level 1: strict
            filtered = [
                d for d in results
                if d.metadata["type"] == cat
                and d.metadata.get("style") in allowed_styles
                and d.metadata.get("weather") in [weather, "unknown", "any"]
                and d.metadata.get("gender") == gender
            ]

            # Level 2: relax weather
            if not filtered:
                filtered = [
                    d for d in results
                    if d.metadata["type"] == cat
                    and d.metadata.get("style") in allowed_styles
                    and d.metadata.get("gender") in [gender, "Unisex", None]
                ]

            # Level 3: relax gender
            if not filtered:
                filtered = [
                    d for d in results
                    if d.metadata["type"] == cat
                    and d.metadata.get("style") in allowed_styles
                ]

            # Level 4: type only
            if not filtered:
                filtered = [d for d in results if d.metadata["type"] == cat]

            candidates[cat] = filtered[:10]

        # Cold weather: prefer jeans/trousers for bottoms
        if weather == "cold" and "Bottom" in candidates:
            jeans = [
                d for d in candidates["Bottom"]
                if any(
                    k in d.metadata["name"].lower()
                    for k in ["jean", "jeans", "denim", "trouser", "pant"]
                )
            ]
            if jeans:
                candidates["Bottom"] = jeans

        return candidates
