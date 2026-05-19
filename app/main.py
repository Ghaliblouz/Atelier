"""ATELIER — Landing page."""

import logging
import os
import warnings

# Suppress noisy deprecation warnings from transformers / sentence_transformers
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

try:
    import transformers as _tf
    _tf.logging.set_verbosity_error()
except Exception:
    pass

import streamlit as st

st.set_page_config(page_title="ATELIER", page_icon="✦",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Inter:wght@400;600;700&display=swap');

#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #0d0d0d; }

body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Hero ── */
.hero {
  position: relative;
  min-height: 520px;
  border-radius: 20px;
  overflow: hidden;
  margin-bottom: 40px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.hero-bg {
  position: absolute; inset: 0;
  background: url('https://images.unsplash.com/photo-1469334031218-e382a71b716b?w=1920&q=80')
              center/cover no-repeat;
  filter: brightness(0.38);
}
.hero-content {
  position: relative;
  text-align: center;
  padding: 60px 40px;
}
.hero-title {
  font-family: 'Playfair Display', serif;
  font-size: 5rem; font-weight: 900;
  color: #ffffff; letter-spacing: 0.22em;
  margin: 0; line-height: 1;
  text-shadow: 0 4px 32px rgba(0,0,0,0.6);
}
.hero-sub {
  font-size: 0.85rem; color: rgba(255,255,255,0.65);
  letter-spacing: 0.28em; text-transform: uppercase;
  margin: 16px 0 0 0;
}

/* ── Feature cards ── */
.feat-card {
  border-radius: 16px;
  overflow: hidden;
  position: relative;
  min-height: 300px;
  cursor: pointer;
  transition: transform 0.2s, box-shadow 0.2s;
}
.feat-card:hover { transform: translateY(-4px); box-shadow: 0 20px 48px rgba(0,0,0,0.4); }

.feat-bg {
  position: absolute; inset: 0;
  background-size: cover; background-position: center;
  filter: brightness(0.42);
}
.feat-content {
  position: relative;
  padding: 28px 24px;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
}
.feat-icon { font-size: 2rem; margin-bottom: 8px; }
.feat-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.4rem; font-weight: 700;
  color: #fff; margin: 0 0 6px 0;
}
.feat-desc { font-size: 0.78rem; color: rgba(255,255,255,0.72); line-height: 1.55; margin: 0; }

/* Accent pill */
.pill {
  display: inline-block;
  background: linear-gradient(135deg, #e94560, #c0392b);
  color: #fff; border-radius: 20px;
  padding: 3px 14px; font-size: 0.68rem;
  font-weight: 700; letter-spacing: 0.06em;
  margin-bottom: 10px;
}

/* CTA buttons */
div[data-testid="stButton"] button {
  background: linear-gradient(135deg, #e94560 0%, #c0392b 100%) !important;
  color: #fff !important; border: none !important;
  border-radius: 8px; font-size: 0.78rem;
  font-weight: 700; letter-spacing: 0.07em;
  padding: 10px 0; margin-top: 12px;
  transition: opacity 0.15s !important;
}
div[data-testid="stButton"] button:hover { opacity: 0.85 !important; }

.footer-text {
  text-align: center; color: #444;
  font-size: 0.7rem; letter-spacing: 0.08em;
  text-transform: uppercase; margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-bg"></div>
  <div class="hero-content">
    <div class="pill">Fashion Recommender System</div>
    <h1 class="hero-title">✦ ATELIER</h1>
    <p class="hero-sub">Discover · Style · Inspire</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Feature cards ─────────────────────────────────────────────────
c1, c2, c3 = st.columns(3, gap="medium")

with c1:
    st.markdown("""
    <div class="feat-card">
      <div class="feat-bg" style="background-image:url('https://images.unsplash.com/photo-1490481651871-ab68de25d43d?w=800&q=80');"></div>
      <div class="feat-content">
        <div class="feat-icon">🏠</div>
        <h3 class="feat-title">Discover</h3>
        <p class="feat-desc">Netflix-style personalised feed powered by ALS collaborative filtering and TF-IDF content similarity.</p>
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Go to Discovery →", use_container_width=True, key="btn_home"):
        st.switch_page("pages/1_Home.py")

with c2:
    st.markdown("""
    <div class="feat-card">
      <div class="feat-bg" style="background-image:url('https://images.unsplash.com/photo-1483985988355-763728e1935b?w=800&q=80');"></div>
      <div class="feat-content">
        <div class="feat-icon">🔍</div>
        <h3 class="feat-title">Item Detail</h3>
        <p class="feat-desc">Click any item to explore similar pieces and get a complete-the-look outfit via TF-IDF cosine similarity.</p>
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Browse Items →", use_container_width=True, key="btn_detail"):
        st.switch_page("pages/2_Item_Detail.py")

with c3:
    st.markdown("""
    <div class="feat-card">
      <div class="feat-bg" style="background-image:url('https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=800&q=80');"></div>
      <div class="feat-content">
        <div class="feat-icon">🤖</div>
        <h3 class="feat-title">AI Stylist</h3>
        <p class="feat-desc">Chat with Groq · LLaMA 3.1 to get a fully personalised outfit. Describe your occasion and style. <em>+4 bonus</em></p>
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Chat with Stylist →", use_container_width=True, key="btn_chat"):
        st.switch_page("pages/3_AI_Stylist.py")

st.markdown("""
<p class="footer-text">
  TF-IDF · ALS · BPR · NCF · FAISS + LLaMA 3.1 &nbsp;·&nbsp; 44 K Fashion Items · Kaggle
</p>
""", unsafe_allow_html=True)
