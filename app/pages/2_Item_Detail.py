"""Page 2 — Item Detail."""

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.components.item_card import render_card_grid
from app.components.image_cache import get_image, is_cached
from app.components.profile_sidebar import render_profile_sidebar

st.set_page_config(page_title="ATELIER — Item Detail", page_icon="✦",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Inter:wght@400;600;700&display=swap');

#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #f7f5f2; }
body, [class*="css"] { font-family: 'Inter', sans-serif; }

.section-header { display:flex; align-items:baseline; gap:12px; margin:28px 0 4px 0; }
.section-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.25rem; font-weight: 700; color: #1a1a1a; margin: 0;
}
.section-sub { font-size: 0.7rem; color: #aaa; letter-spacing: 0.08em; text-transform: uppercase; }
.cat-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #888; margin: 16px 0 6px 0; }
.accent-bar { height: 3px; border-radius: 2px; margin-bottom: 20px; }

/* Hero section */
.hero-meta { font-size: 0.72rem; color: #999; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px; }
.hero-name {
  font-family: 'Playfair Display', serif;
  font-size: 1.8rem; font-weight: 900;
  color: #1a1a1a; line-height: 1.2; margin: 0 0 14px 0;
}
.hero-badge {
  display: inline-block; border-radius: 20px;
  padding: 4px 14px; font-size: 0.72rem; font-weight: 600;
  margin-right: 6px; margin-bottom: 8px; color: #fff;
}
.insight-box {
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
  border-radius: 12px; padding: 18px 20px; margin-top: 16px;
  border-left: 4px solid #e94560;
}
.insight-text { font-size: 0.84rem; color: rgba(255,255,255,0.85); line-height: 1.7; margin: 0; }
.insight-label { font-size: 0.65rem; color: #e94560; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 8px; }

div[data-testid="stButton"] button {
  border: 1px solid #e0e0e0 !important; border-radius: 6px !important;
  background: transparent !important; color: #555 !important;
  font-size: 0.7rem !important; font-weight: 600 !important;
  letter-spacing: 0.05em !important; transition: all 0.15s !important;
}
div[data-testid="stButton"] button:hover {
  background: #1a1a1a !important; color: #fff !important; border-color: #1a1a1a !important;
}
hr { border: none; border-top: 1px solid #ece8e1; margin: 28px 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models…")
def _get_pipeline():
    from src.pipeline import AtelierPipeline
    return AtelierPipeline()


if st.button("← Back to Discovery"):
    st.switch_page("pages/1_Home.py")

item_row = st.session_state.get("selected_item_row")
item_idx = st.session_state.get("selected_item_idx")

if item_row is None:
    st.info("No item selected. Go to the Discovery page and click a card.")
    st.stop()

profile     = render_profile_sidebar()
show_images = profile["show_images"]
gender      = profile["gender"]
pipeline    = _get_pipeline()

name         = item_row.get("name", "Unknown Item")
product_type = item_row.get("product_type", "")
color        = item_row.get("color", "")
style        = item_row.get("style", "")
weather_tag  = item_row.get("weather", "")

_TYPE_GRAD = {
    "Top":       "linear-gradient(135deg,#2980b9,#6dd5fa)",
    "Bottom":    "linear-gradient(135deg,#8e44ad,#c0392b)",
    "Shoe":      "linear-gradient(135deg,#16a085,#1abc9c)",
    "Accessory": "linear-gradient(135deg,#e74c3c,#f39c12)",
    "Outerwear": "linear-gradient(135deg,#2c3e50,#4ca1af)",
}
type_grad = _TYPE_GRAD.get(product_type, "linear-gradient(135deg,#555,#888)")

# ── Hero ──────────────────────────────────────────────────────────
img_col, info_col = st.columns([1, 2], gap="large")

with img_col:
    item_gender = item_row.get("gender", gender)
    if not is_cached(name):
        with st.spinner("Loading image…"):
            img_url = get_image(name, product_type=product_type,
                                color=color, gender=item_gender)
    else:
        img_url = get_image(name, product_type=product_type,
                            color=color, gender=item_gender)
    if img_url:
        st.markdown(
            '<div style="border-radius:16px;overflow:hidden;'
            'box-shadow:0 8px 32px rgba(0,0,0,0.18);">',
            unsafe_allow_html=True,
        )
        st.image(img_url, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="aspect-ratio:3/4;background:{type_grad};
                    border-radius:16px;display:flex;align-items:center;
                    justify-content:center;font-size:5rem;
                    box-shadow:0 8px 32px rgba(0,0,0,0.18);">
          {'👕' if product_type=='Top' else '👖' if product_type=='Bottom' else '👟' if product_type=='Shoe' else '👜' if product_type=='Accessory' else '🧥'}
        </div>
        """, unsafe_allow_html=True)

with info_col:
    st.markdown(f'<p class="hero-meta">{product_type} &nbsp;·&nbsp; {style}</p>',
                unsafe_allow_html=True)
    st.markdown(f'<h2 class="hero-name">{name}</h2>', unsafe_allow_html=True)

    badges_html = ""
    for tag, grad in [(color, "#555"), (weather_tag, "#2980b9")]:
        if tag and tag not in ("unknown", "any", ""):
            badges_html += (f'<span class="hero-badge" style="background:{grad};">'
                            f'{tag}</span>')
    if product_type:
        badges_html += (f'<span class="hero-badge" style="background:{type_grad};">'
                        f'{product_type}</span>')
    st.markdown(badges_html, unsafe_allow_html=True)

    # Stylist Insight
    with st.spinner("✦ Generating stylist insight…"):
        context = {"gender": gender, "occasion": profile["occasion"],
                   "weather": profile["weather"]}
        try:
            explanation = pipeline.get_item_explanation(item_row, context)
            st.markdown(f"""
            <div class="insight-box">
              <div class="insight-label">✦ Stylist Insight</div>
              <p class="insight-text">{explanation}</p>
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.info(f"Explanation unavailable: {e}")

st.markdown("<hr>", unsafe_allow_html=True)

# ── Similar Items ─────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
  <h2 class="section-title">Similar Items</h2>
  <span class="section-sub">Same style · same category</span>
</div>
<div class="accent-bar" style="background:linear-gradient(90deg,#e94560,#f39c12);"></div>
""", unsafe_allow_html=True)

if item_idx is not None:
    try:
        similar = pipeline.get_similar_items_tfidf(
            int(item_idx), product_type_filter=product_type or None,
            gender=gender, n=8)
        if not similar.empty:
            render_card_grid(similar, score_col="cosine_similarity",
                             score_label="similarity", cols=4,
                             id_prefix="sim", show_images=show_images)
        else:
            st.info("No similar items found.")
    except FileNotFoundError as e:
        st.warning(f"Recommendations unavailable.\n\n{e}")
    except Exception as e:
        st.warning(f"Could not load similar items: {e}")

# ── Complete the Look ─────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div class="section-header">
  <h2 class="section-title">Complete the Look</h2>
  <span class="section-sub">Complementary pieces to complete your outfit</span>
</div>
<div class="accent-bar" style="background:linear-gradient(90deg,#9b59b6,#3498db);"></div>
""", unsafe_allow_html=True)

try:
    import pandas as pd
    look = pipeline.get_complete_the_look(pd.Series(item_row), gender, n_per_category=3)
    if look:
        lcols = st.columns(len(look))
        for col_w, (cat, df_cat) in zip(lcols, look.items()):
            with col_w:
                st.markdown(f'<p class="cat-label">{cat}s</p>', unsafe_allow_html=True)
                render_card_grid(df_cat, score_col="cosine_similarity",
                                 score_label="similarity", cols=1,
                                 id_prefix=f"look_{cat}", show_images=show_images)
    else:
        st.info("No complementary items found.")
except FileNotFoundError as e:
    st.warning(f"Recommendations unavailable.\n\n{e}")
except Exception as e:
    st.warning(f"Could not load complete-the-look: {e}")
