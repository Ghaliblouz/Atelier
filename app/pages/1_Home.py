"""Page 1 — Netflix-style Discovery Feed."""

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.components.item_card import render_card_grid
from app.components.profile_sidebar import render_profile_sidebar

st.set_page_config(page_title="ATELIER — Discovery", page_icon="✦",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Inter:wght@400;600;700&display=swap');

#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #f7f5f2; }
body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Banner ── */
.page-banner {
  position: relative;
  border-radius: 16px;
  overflow: hidden;
  min-height: 180px;
  margin-bottom: 32px;
  display: flex;
  align-items: flex-end;
}
.page-banner-bg {
  position: absolute; inset: 0;
  background: url('https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=1600&q=80')
              center/cover no-repeat;
  filter: brightness(0.35);
}
.page-banner-content {
  position: relative;
  padding: 28px 32px;
  width: 100%;
}
.banner-title {
  font-family: 'Playfair Display', serif;
  font-size: 2.2rem; font-weight: 900;
  color: #fff; margin: 0;
  letter-spacing: 0.06em;
}
.banner-sub {
  font-size: 0.78rem; color: rgba(255,255,255,0.6);
  letter-spacing: 0.12em; text-transform: uppercase;
  margin: 6px 0 0 0;
}

/* ── Section headers ── */
.section-header {
  display: flex; align-items: baseline; gap: 12px;
  margin: 32px 0 4px 0;
}
.section-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.25rem; font-weight: 700;
  color: #1a1a1a; margin: 0;
}
.section-sub {
  font-size: 0.7rem; color: #aaa;
  letter-spacing: 0.08em; text-transform: uppercase;
}
.cat-label {
  font-size: 0.68rem; font-weight: 700;
  letter-spacing: 0.12em; text-transform: uppercase;
  color: #888; margin: 16px 0 6px 0;
}

/* ── Gradient accent bar ── */
.accent-bar {
  height: 3px;
  background: linear-gradient(90deg, #e94560, #9b59b6, #3498db);
  border-radius: 2px;
  margin-bottom: 20px;
}

/* ── Cards ── */
div[data-testid="stButton"] button {
  border: 1px solid #e0e0e0 !important;
  border-radius: 6px !important; background: transparent !important;
  color: #555 !important; font-size: 0.7rem !important;
  font-weight: 600 !important; letter-spacing: 0.05em !important;
  transition: all 0.15s !important;
}
div[data-testid="stButton"] button:hover {
  background: #1a1a1a !important; color: #fff !important;
  border-color: #1a1a1a !important;
}
hr { border: none; border-top: 1px solid #ece8e1; margin: 28px 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models…")
def _get_pipeline():
    from src.pipeline import AtelierPipeline
    return AtelierPipeline()


_prev_show = st.session_state.get("_prev_show_images", None)
profile     = render_profile_sidebar()
gender      = profile["gender"]
occasion    = profile["occasion"]
season      = profile["season"]
weather     = profile["weather"]
show_images = profile["show_images"]
user_num    = profile["user_num"]

# Toast when user just enabled images
if show_images and _prev_show is False:
    st.toast("🖼 Fetching images… first load takes a few seconds per card.", icon="⏳")
st.session_state["_prev_show_images"] = show_images

# ── Banner ────────────────────────────────────────────────────────
st.markdown(f"""
<div class="page-banner">
  <div class="page-banner-bg"></div>
  <div class="page-banner-content">
    <h1 class="banner-title">✦ Your Style Feed</h1>
    <p class="banner-sub">{gender} &nbsp;·&nbsp; {occasion} &nbsp;·&nbsp; {season}</p>
  </div>
</div>
""", unsafe_allow_html=True)

pipeline = _get_pipeline()

# ── For You ───────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
  <h2 class="section-title">For You</h2>
  <span class="section-sub">Personalised for you</span>
</div>
<div class="accent-bar"></div>
""", unsafe_allow_html=True)

try:
    use_v2 = pipeline.als.v2_available
    if use_v2:
        user_id = pipeline.build_user_id(gender, occasion, weather, user_num)
        for_you = pipeline.get_for_you_feed_v2(
            user_id=user_id, n_per_category=8,
            weather=weather, occasion=occasion,
        )
        st.caption(f"Personalised for user **#{user_num}** within {gender} · {occasion} · {'Cold' if weather == 'cold' else 'Warm'}")
    else:
        for_you = pipeline.get_for_you_feed(gender=gender, occasion=occasion,
                                            season=season, n_per_category=8)
    if for_you:
        for cat, df_cat in for_you.items():
            st.markdown(f'<p class="cat-label">{cat}s</p>', unsafe_allow_html=True)
            render_card_grid(df_cat, score_col="score", score_label="match",
                             cols=min(len(df_cat), 4), id_prefix=f"fy_{cat}",
                             show_images=show_images)
    else:
        st.info("Personalised recommendations are not available yet.")
except FileNotFoundError as e:
    st.warning(f"Personalised recommendations unavailable.\n\n{e}")

# ── Trending ──────────────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(f"""
<div class="section-header">
  <h2 class="section-title">Trending · {occasion}</h2>
  <span class="section-sub">Popular in your style</span>
</div>
<div class="accent-bar" style="background:linear-gradient(90deg,#3498db,#1abc9c);"></div>
""", unsafe_allow_html=True)

try:
    trending = pipeline.get_trending_by_style(gender=gender, weather=weather,
                                              occasion=occasion, n=6)
    if trending:
        tcols = st.columns(len(trending))
        for col_w, (cat, df_cat) in zip(tcols, trending.items()):
            with col_w:
                st.markdown(f'<p class="cat-label">{cat}s</p>', unsafe_allow_html=True)
                render_card_grid(df_cat, score_col="cosine_similarity",
                                 score_label="similarity", cols=1,
                                 id_prefix=f"tr_{cat}", show_images=show_images)
    else:
        st.info("Trending recommendations are not available yet.")
except FileNotFoundError as e:
    st.warning(f"Trending recommendations unavailable.\n\n{e}")

# ── You Might Also Like ───────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div class="section-header">
  <h2 class="section-title">You Might Also Like</h2>
  <span class="section-sub">Based on your taste</span>
</div>
<div class="accent-bar" style="background:linear-gradient(90deg,#9b59b6,#e94560);"></div>
""", unsafe_allow_html=True)

seed_name = None
if "for_you" in dir() and for_you:
    first_df = next(iter(for_you.values()))
    if not first_df.empty:
        seed_name = first_df.iloc[0]["name"]

if seed_name:
    try:
        similar = pipeline.get_item_item_als(seed_name, n=8)
        if similar is not None and not similar.empty:
            st.markdown(
                f'<p class="section-sub" style="margin-bottom:12px;">Because you might like: '
                f'<strong style="color:#333">{seed_name}</strong></p>',
                unsafe_allow_html=True)
            render_card_grid(similar, score_col="score", score_label="similarity",
                             cols=4, id_prefix="ymal", show_images=show_images)
    except Exception as e:
        st.info(f"Item-item similarity unavailable: {e}")
