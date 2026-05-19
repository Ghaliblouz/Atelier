"""
LLM helpers — Groq + SerpApi.

All API keys are loaded from .env via python-dotenv.
No keys are hardcoded here.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

_SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def get_llm(model: str = "llama-3.1-8b-instant") -> ChatGroq:
    """Return a ChatGroq instance (uses GROQ_API_KEY from environment)."""
    return ChatGroq(model=model)


# Keep a module-level singleton to avoid re-initialising on every call.
_llm: ChatGroq | None = None


def _get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


# ---------------------------------------------------------------------------
# Image search
# ---------------------------------------------------------------------------

def fetch_image_url(product_name: str) -> str | None:
    """
    Fetch the first image result for `product_name` via SerpApi.
    Returns None on failure or when SERPAPI_KEY is not set.
    """
    if not _SERPAPI_KEY:
        return None
    try:
        from serpapi import GoogleSearch

        results = GoogleSearch({
            "q":       f"{product_name} fashion clothing",
            "tbm":     "isch",
            "num":     1,
            "api_key": _SERPAPI_KEY,
        }).get_dict()
        images = results.get("images_results", [])
        if images:
            return images[0].get("original") or images[0].get("thumbnail")
    except Exception as exc:
        print(f"[SerpApi] Error fetching image for '{product_name}': {exc}")
    return None


# ---------------------------------------------------------------------------
# Chatbot helpers
# ---------------------------------------------------------------------------

def ask_missing_info(missing: str, state: dict) -> str:
    """
    Return a friendly question to collect the missing user-profile field.
    Uses a hardcoded template when possible; falls back to the LLM.
    """
    questions = {
        "gender":   "Hi! Let's build your perfect outfit 👗 Are you shopping for men or women?",
        "weather":  (
            "Hey! First things first — what's the weather like where you are? ☀️ "
            "Is it warm and sunny, or cold and chilly? 🧥"
        ),
        "occasion": (
            "Love it! And what's the occasion? Are we talking something casual, "
            "a fancy dinner, a party, hitting the gym, or something else? 🎉"
        ),
        "style": (
            "Almost there! How would you describe your vibe? Classic and elegant, "
            "laid-back casual, sporty, or maybe something more ethnic and bohemian? ✨"
        ),
    }

    if missing in questions:
        return questions[missing]

    prompt = (
        f"You are a fashion assistant. Ask ONE short friendly question to find out "
        f"the user's {missing}.\nCurrent state: {state}"
    )
    return _get_llm().invoke(prompt).content


# ---------------------------------------------------------------------------
# Outfit generation
# ---------------------------------------------------------------------------

def generate_outfit_selection(context: dict, candidate_preview: str) -> str:
    """
    Ask the LLM to select one item per category from `candidate_preview`.
    Returns the raw LLM response string.
    """
    weather = context["weather"]
    outerwear_line = "Outerwear: <item name>" if weather == "cold" else ""

    prompt = f"""
You are a professional fashion stylist. You MUST select items appropriate for the occasion.

Context:
- Weather: {weather}
- Occasion: {context['occasion']}  ← THIS IS THE PRIORITY
- Style: {context['style']}

Available items per category (all pre-filtered for this occasion):
{candidate_preview}

Select the item that best fits a {context['occasion']} occasion from each category.
Only use items from the lists above, do not invent names.

Return EXACTLY in this format:
Top: <item name>
Bottom: <item name>
Shoe: <item name>
Accessory: <item name>
{outerwear_line}
""".strip()

    return _get_llm().invoke(prompt).content.strip()


def generate_explanation(item_row: dict, context: dict) -> str:
    """
    Generate a short stylist explanation for why `item_row` fits `context`.
    Used on the Item Detail page.
    """
    prompt = f"""
You are a fashion stylist. In 2-3 sentences, explain why this item is a great pick for the occasion.

Item: {item_row.get('name', 'Unknown')}
Category: {item_row.get('product_type', '')}
Color: {item_row.get('color', '')}
Style: {item_row.get('style', '')}

Occasion: {context.get('occasion', 'any')}
Weather: {context.get('weather', 'any')}
Gender: {context.get('gender', 'any')}

Keep the tone warm and concise. Do not repeat the item name in the first word.
""".strip()

    return _get_llm().invoke(prompt).content.strip()


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def parse_llm_output(response: str) -> dict:
    """
    Parse the structured LLM outfit response into a dict keyed by category.

    Expected format:
        Top: <name>
        Bottom: <name>
        ...
    """
    lines = response.split("\n")

    def extract(prefix: str) -> str | None:
        for line in lines:
            if line.lower().startswith(prefix.lower()):
                parts = line.split(":", 1)
                return parts[1].strip() if len(parts) == 2 else None
        return None

    return {
        "Top":       extract("Top"),
        "Bottom":    extract("Bottom"),
        "Shoe":      extract("Shoe"),
        "Accessory": extract("Accessory"),
        "Outerwear": extract("Outerwear"),
    }
