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
# Conversational chatbot
# ---------------------------------------------------------------------------

_STYLIST_SYSTEM = """You are ATELIER, a sophisticated personal fashion stylist. \
You have excellent taste and a warm, engaging personality.

Your goal is to gather 4 pieces of information through natural conversation:
1. Gender (men / women)
2. Occasion (casual / formal / sports / party / ethnic / smart casual)
3. Weather (warm or cold)
4. Style vibe (e.g. classic, streetwear, minimalist, bohemian, sporty, elegant)

Rules:
- Be natural and conversational — never robotic or formulaic
- Ask at most ONE question per message
- Pick up on hints the user drops (e.g. "beach wedding" = warm + formal)
- Once you have all 4, end your reply with this exact line (nothing after it):
  [READY gender=<value> occasion=<value> weather=<value> style=<value>]

Valid values:
  gender:  Men | Women
  occasion: Casual | Formal | Sports | Party | Ethnic | Smart Casual
  weather:  warm | cold
  style:    any short phrase describing the vibe
"""


def chat_with_history(messages: list[dict]) -> str:
    """
    Drive the stylist conversation using the full chat history.

    `messages` is a list of {"role": "user"|"assistant", "content": str}.
    Returns the LLM's reply (may contain [READY ...] at the end).
    """
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

    lc_messages = [SystemMessage(content=_STYLIST_SYSTEM)]
    for m in messages:
        if m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant" and m.get("type") != "outfit":
            lc_messages.append(AIMessage(content=m["content"]))

    return _get_llm().invoke(lc_messages).content.strip()


def parse_ready_signal(reply: str) -> dict | None:
    """
    Extract [READY gender=X occasion=X weather=X style=X] from an LLM reply.
    Returns a state dict or None if the signal is not present.
    Uses re.DOTALL so the match works whether [READY] is inline or on its own line.
    """
    import re
    match = re.search(r"\[READY\s+(.+?)\]", reply, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    state = {}
    for pair in re.findall(r"(\w+)=([\w\s]+?)(?=\s+\w+=|\]|$)", match.group(1)):
        state[pair[0].lower()] = pair[1].strip()
    return state if len(state) >= 3 else None


def strip_ready_signal(text: str) -> str:
    """Remove the [READY ...] marker from any text before displaying it."""
    import re
    return re.sub(r"\[READY[^\]]*\]", "", text, flags=re.IGNORECASE | re.DOTALL).strip()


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
