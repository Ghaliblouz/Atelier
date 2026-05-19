"""
AtelierPipeline — central orchestrator for all retrieval and generation.

All retrievers are lazy-initialised on first access so that the Streamlit
`@st.cache_resource` singleton starts instantly and only loads the models
that are actually needed by the current page.

Usage in Streamlit pages:
    from src.pipeline import get_pipeline
    pipeline = get_pipeline()
"""

from __future__ import annotations

import pandas as pd
from langchain_core.documents import Document

from src.utils import build_context, extract_state, get_categories, get_missing


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class AtelierPipeline:
    """Orchestrates TF-IDF, ALS, BPR, NCF, FAISS, and LLM retrievers."""

    def __init__(self) -> None:
        # All retrievers are None until first access
        self._tfidf = None
        self._als = None
        self._bpr = None
        self._ncf = None
        self._faiss = None

    # ------------------------------------------------------------------
    # Lazy retriever accessors
    # ------------------------------------------------------------------

    @property
    def tfidf(self):
        if self._tfidf is None:
            from src.retrieval.tfidf_retriever import TFIDFRetriever
            self._tfidf = TFIDFRetriever()
        return self._tfidf

    @property
    def als(self):
        if self._als is None:
            from src.retrieval.als_retriever import ALSRetriever
            self._als = ALSRetriever()
        return self._als

    @property
    def bpr(self):
        if self._bpr is None:
            from src.retrieval.bpr_retriever import BPRRetriever
            self._bpr = BPRRetriever()
        return self._bpr

    @property
    def ncf(self):
        if self._ncf is None:
            from src.retrieval.ncf_retriever import NCFRetriever
            self._ncf = NCFRetriever()
        return self._ncf

    @property
    def faiss(self):
        if self._faiss is None:
            from src.retrieval.faiss_retriever import FAISSRetriever
            self._faiss = FAISSRetriever()
        return self._faiss

    # ------------------------------------------------------------------
    # Home page — "For You" (ALS collaborative filtering)
    # ------------------------------------------------------------------

    def get_for_you_feed(
        self,
        gender: str,
        occasion: str,
        season: str,
        n_per_category: int = 8,
    ) -> dict[str, pd.DataFrame]:
        """
        ALS-based personalised recommendations per clothing category.

        Returns a dict mapping category name → DataFrame with columns:
            name, product_type, color, style, gender, score
        """
        categories = ["Top", "Bottom", "Shoe", "Accessory"]
        feed: dict[str, pd.DataFrame] = {}
        for cat in categories:
            df = self.als.recommend_for_profile(
                gender=gender,
                occasion=occasion,
                season=season,
                n=n_per_category,
                product_type_filter=cat,
            )
            if not df.empty:
                feed[cat] = df
        return feed

    # ------------------------------------------------------------------
    # Home page — "Trending" (TF-IDF content-based)
    # ------------------------------------------------------------------

    def get_trending_by_style(
        self,
        gender: str,
        weather: str,
        occasion: str,
        n: int = 6,
    ) -> dict[str, pd.DataFrame]:
        """
        TF-IDF cosine-similarity trending items per clothing category.

        Returns a dict mapping category name → DataFrame with columns:
            name, product_type, color, style, weather, gender,
            cosine_similarity, item_idx
        """
        categories = ["Top", "Shoe"]
        trending: dict[str, pd.DataFrame] = {}
        for cat in categories:
            df = self.tfidf.query_by_profile(
                gender=gender,
                weather=weather,
                occasion=occasion,
                product_type=cat,
                n=n,
            )
            if not df.empty:
                trending[cat] = df
        return trending

    # ------------------------------------------------------------------
    # Home page — "You Might Also Like" (ALS item-item)
    # ------------------------------------------------------------------

    def get_item_item_als(
        self, item_name: str, n: int = 8
    ) -> pd.DataFrame | None:
        """ALS item-item similarity for the given item name substring."""
        return self.als.similar_items_als(item_name, n=n)

    # ------------------------------------------------------------------
    # Item Detail page — similar items (TF-IDF)
    # ------------------------------------------------------------------

    def get_similar_items_tfidf(
        self,
        item_idx: int,
        product_type_filter: str | None = None,
        gender: str | None = None,
        n: int = 8,
    ) -> pd.DataFrame:
        """TF-IDF nearest-neighbour similar items for `item_idx`."""
        return self.tfidf.get_similar_items(
            item_idx=item_idx,
            product_type_filter=product_type_filter,
            gender_filter=gender,
            n=n,
        )

    # ------------------------------------------------------------------
    # Item Detail page — complete the look (TF-IDF cross-category)
    # ------------------------------------------------------------------

    def get_complete_the_look(
        self,
        item_row: pd.Series,
        gender: str,
        n_per_category: int = 3,
    ) -> dict[str, pd.DataFrame]:
        """
        Given a selected item, return complementary items in other categories.

        Cross-category map:
            Top      → Bottoms, Shoes, Accessories
            Bottom   → Tops, Shoes, Accessories
            Shoe     → Tops, Bottoms
            Accessory→ Tops, Bottoms, Shoes
            Outerwear→ Tops, Bottoms, Shoes
        """
        occasion = item_row.get("style", "Casual")
        weather = item_row.get("weather", "any")
        product_type = item_row.get("product_type", "Top")

        complement_map: dict[str, list[str]] = {
            "Top":       ["Bottom", "Shoe", "Accessory"],
            "Bottom":    ["Top", "Shoe", "Accessory"],
            "Shoe":      ["Top", "Bottom"],
            "Accessory": ["Top", "Bottom", "Shoe"],
            "Outerwear": ["Top", "Bottom", "Shoe"],
        }
        target_cats = complement_map.get(product_type, ["Top", "Bottom", "Shoe"])

        look: dict[str, pd.DataFrame] = {}
        for cat in target_cats:
            df = self.tfidf.query_by_profile(
                gender=gender,
                weather=weather if weather in ("cold", "warm") else "warm",
                occasion=occasion,
                product_type=cat,
                n=n_per_category,
            )
            if not df.empty:
                look[cat] = df
        return look

    # ------------------------------------------------------------------
    # Item Detail page — LLM stylist explanation
    # ------------------------------------------------------------------

    def get_item_explanation(self, item_row: pd.Series | dict, context: dict) -> str:
        """Generate a short LLM explanation for why the item suits the context."""
        from src.llm import generate_explanation
        return generate_explanation(dict(item_row), context)

    # ------------------------------------------------------------------
    # AI Stylist chatbot
    # ------------------------------------------------------------------

    def chat(self, user_input: str, state: dict) -> dict:
        """
        Update `state` from user input, then either ask a follow-up question
        or generate a full outfit.

        Returns:
            {"type": "question", "content": str}
          or
            {"type": "outfit", "content": dict[category, item_dict]}
        """
        extracted = extract_state(user_input)
        for k, v in extracted.items():
            if v:
                state[k] = v

        missing = get_missing(state)
        if missing:
            from src.llm import ask_missing_info
            return {"type": "question", "content": ask_missing_info(missing[0], state)}

        outfit = self.generate_outfit(state)
        return {"type": "outfit", "content": outfit}

    def generate_outfit(self, state: dict) -> dict:
        """
        Build a complete outfit for the given state dict.

        Returns a dict mapping category → {"name", "image", "color", "style"}.
        """
        from src.llm import fetch_image_url, generate_outfit_selection, parse_llm_output

        context = build_context(state)
        candidates: dict[str, list[Document]] = self.faiss.retrieve_candidates(context)

        # Build candidate preview for the LLM
        categories = get_categories(context["weather"])
        candidate_preview = ""
        for cat in categories:
            names = [d.metadata["name"] for d in candidates.get(cat, [])][:5]
            candidate_preview += f"{cat}: {', '.join(names)}\n"

        response = generate_outfit_selection(context, candidate_preview)
        parsed = parse_llm_output(response)

        def _match(name: str | None, docs: list[Document]) -> Document | None:
            if not docs:
                return None
            if not name:
                return docs[0]
            name_lower = name.lower()
            for d in docs:
                if name_lower in d.metadata["name"].lower():
                    return d
            return docs[0]

        outfit: dict = {}
        for cat in categories:
            item = _match(parsed.get(cat), candidates.get(cat, []))
            if item:
                outfit[cat] = {
                    "name":  item.metadata["name"],
                    "image": fetch_image_url(item.metadata["name"]),
                    "color": item.metadata.get("color"),
                    "style": item.metadata.get("style"),
                }

        return outfit


# ---------------------------------------------------------------------------
# Streamlit singleton
# ---------------------------------------------------------------------------

def get_pipeline() -> AtelierPipeline:
    """
    Return the shared AtelierPipeline singleton.

    In Streamlit pages, wrap with @st.cache_resource:
        from src.pipeline import get_pipeline
        pipeline = get_pipeline()

    The @st.cache_resource decorator must be applied at the call site so that
    this module does not import streamlit at the library level.
    """
    return AtelierPipeline()
