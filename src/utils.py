"""
Stateless utility helpers — extracted from backend.py.

All functions are pure (no side-effects, no model loading).
"""

import re

import numpy as np


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def angular_to_cosine(d: float) -> float:
    """Convert Annoy angular distance to cosine similarity: cos = 1 - d²/2."""
    return float(np.clip(1.0 - (d ** 2) / 2.0, 0.0, 1.0))


def format_score_badge(score: float) -> str:
    """Format a [0,1] score as a percentage badge string, e.g. '87% match'."""
    return f"{round(score * 100)}% match"


# ---------------------------------------------------------------------------
# Category helpers
# ---------------------------------------------------------------------------

def get_categories(weather: str) -> list[str]:
    """Return ordered clothing categories for the given weather condition."""
    cats = ["Top", "Bottom", "Shoe"]
    if weather == "cold":
        cats.append("Outerwear")
    cats.append("Accessory")
    return cats


# ---------------------------------------------------------------------------
# State parsing
# ---------------------------------------------------------------------------

def extract_state(text: str) -> dict:
    """
    Parse free-text user input into structured state fields.

    Returns a dict with keys: gender, weather, occasion, style.
    Values are None when not detected.
    """
    text = text.lower()
    state: dict = {"weather": None, "occasion": None, "style": None, "gender": None}

    # weather
    if any(w in text for w in ["sunny", "hot", "warm", "summer", "spring"]):
        state["weather"] = "warm"
    elif any(w in text for w in ["cold", "winter", "chilly", "fall", "autumn"]):
        state["weather"] = "cold"

    # occasion
    occasion_map = {
        "party":    "Party",
        "sports":   "Sports",
        "sport":    "Sports",
        "gym":      "Sports",
        "work":     "Smart Casual",
        "office":   "Smart Casual",
        "formal":   "Formal",
        "casual":   "Casual",
        "everyday": "Casual",
        "ethnic":   "Ethnic",
        "travel":   "Travel",
        "beach":    "Casual",
        "date":     "Smart Casual",
        "dinner":   "Smart Casual",
    }
    for keyword, mapped in occasion_map.items():
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            state["occasion"] = mapped
            break

    # gender — longer keys first so "women" matches before "men"
    gender_map = {
        "women":  "Women",
        "woman":  "Women",
        "female": "Women",
        "girl":   "Women",
        "girls":  "Women",
        "men":    "Men",
        "man":    "Men",
        "male":   "Men",
        "boy":    "Men",
        "boys":   "Men",
    }
    for keyword in sorted(gender_map, key=len, reverse=True):
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            state["gender"] = gender_map[keyword]
            break

    # style
    style_map = {
        "semi-formal":   "Smart Casual",
        "smart casual":  "Smart Casual",
        "party":         "Party",
        "casual":        "Casual",
        "formal":        "Formal",
        "sporty":        "Sports",
        "gym":           "Sports",
        "athletic":      "Sports",
        "ethnic":        "Ethnic",
        "boho":          "Ethnic",
        "elegant":       "Formal",
        "chic":          "Casual",
        "classic":       "Smart Casual",
    }
    for keyword, mapped in style_map.items():
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            state["style"] = mapped
            break

    return state


def build_context(state: dict) -> dict:
    """Normalize a partial state dict, filling missing fields with defaults."""
    return {
        "weather":  state.get("weather")  or "unknown",
        "occasion": state.get("occasion") or "unknown",
        "style":    state.get("style")    or "unknown",
        "gender":   state.get("gender")   or None,
    }


def get_missing(state: dict) -> list[str]:
    """Return required fields that are absent or falsy in state."""
    return [k for k in ("gender", "weather", "occasion", "style") if not state.get(k)]
