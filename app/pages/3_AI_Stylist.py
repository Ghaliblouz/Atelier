"""
Page 3 — AI Stylist (Chatbot)

Port of the original app.py chatbot.
Your personal AI fashion advisor.

Bonus feature (+4 pts on top of the RS core).
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

st.set_page_config(
    page_title="ATELIER — AI Stylist",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=Inter:wght@400;600;700&display=swap');
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #0d0d0d; }
body, [class*="css"] { font-family: 'Inter', sans-serif; color: #eee; }

/* Chat header banner */
.chat-banner {
  position: relative; border-radius: 16px; overflow: hidden;
  min-height: 140px; margin-bottom: 24px; display: flex;
  align-items: center; justify-content: center;
}
.chat-banner-bg {
  position: absolute; inset: 0;
  background: url('https://images.unsplash.com/photo-1441986300917-64674bd600d8?w=1200&q=80')
              center/cover no-repeat;
  filter: brightness(0.25);
}
.chat-banner-content { position: relative; text-align: center; padding: 30px; }
.chat-title {
  font-family: 'Playfair Display', serif;
  font-size: 2rem; font-weight: 900; color: #fff;
  letter-spacing: 0.1em; margin: 0;
}
.chat-sub { font-size: 0.72rem; color: rgba(255,255,255,0.5); letter-spacing: 0.15em; text-transform: uppercase; margin: 8px 0 0 0; }

/* Outfit card */
.outfit-card {
  background: #1a1a2e; border: 1px solid #2a2a4a;
  border-radius: 12px; padding: 14px;
  text-align: center;
}
.outfit-cat { font-size: 0.62rem; color: #e94560; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 6px; }
.outfit-name { font-size: 0.8rem; color: #fff; font-weight: 600; line-height: 1.3; margin-bottom: 4px; }
.outfit-meta { font-size: 0.68rem; color: #666; }

div[data-testid="stButton"] button {
  background: linear-gradient(135deg,#e94560,#c0392b) !important;
  color: #fff !important; border: none !important;
  border-radius: 8px; font-weight: 700 !important;
  transition: opacity 0.15s !important;
}
div[data-testid="stButton"] button:hover { opacity: 0.8 !important; }

/* Chat input styling */
[data-testid="stChatInputContainer"] { background: #1a1a1a !important; border-radius: 12px !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading AI Stylist…")
def _get_pipeline():
    from src.pipeline import AtelierPipeline
    return AtelierPipeline()


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown("""
<div class="chat-banner">
  <div class="chat-banner-bg"></div>
  <div class="chat-banner-content">
    <h1 class="chat-title">🤖 AI Stylist</h1>
    <p class="chat-sub">Tell me your occasion, style & mood</p>
  </div>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _render_outfit(outfit: dict) -> None:
    """Render a styled outfit grid."""
    st.markdown("<p style='color:#e94560;font-weight:700;font-size:0.78rem;"
                "letter-spacing:0.1em;text-transform:uppercase;margin-bottom:12px;'>"
                "✦ Your Outfit</p>", unsafe_allow_html=True)
    cols = st.columns(len(outfit))
    for col, (cat, item) in zip(cols, outfit.items()):
        with col:
            # Use st.image() — the only reliable way to display external URLs
            if item.get("image"):
                st.image(item["image"], width="stretch")
            else:
                st.markdown(
                    '<div style="aspect-ratio:3/4;background:#1a1a2e;border-radius:8px;'
                    'display:flex;align-items:center;justify-content:center;font-size:2.5rem;">'
                    '👗</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="outfit-card">'
                f'<div class="outfit-cat">{cat}</div>'
                f'<div class="outfit-name">{item.get("name","")}</div>'
                f'<div class="outfit-meta">{item.get("color","")} · {item.get("style","")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------
# Session state initialisation
# ------------------------------------------------------------------
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []


# ------------------------------------------------------------------
# Display chat history
# ------------------------------------------------------------------
for msg in st.session_state["chat_messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("type") == "outfit":
            _render_outfit(msg["content"])
        else:
            st.write(msg["content"])

# ------------------------------------------------------------------
# Greeting on first load
# ------------------------------------------------------------------
if not st.session_state["chat_messages"]:
    greeting = (
        "Hi! I'm your personal stylist. Tell me what you're looking for — "
        "mention the occasion, weather, and whether you're shopping for men or women. "
        "I'll put together the perfect outfit for you! 👗"
    )
    st.session_state["chat_messages"].append(
        {"role": "assistant", "content": greeting}
    )
    with st.chat_message("assistant"):
        st.write(greeting)

# ------------------------------------------------------------------
# Input
# ------------------------------------------------------------------
user_input = st.chat_input("Tell me about your style needs…")

if user_input:
    # Show user message
    st.session_state["chat_messages"].append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.write(user_input)

    # Get response from pipeline
    try:
        pipeline = _get_pipeline()
        # Pass full conversation history so the LLM has context
        result = pipeline.chat(st.session_state["chat_messages"])

        if result["type"] == "question":
            reply = result["content"]
            st.session_state["chat_messages"].append(
                {"role": "assistant", "content": reply}
            )
            with st.chat_message("assistant"):
                st.write(reply)

        elif result["type"] == "outfit":
            # Show any closing remark the LLM added before [READY]
            if result.get("reply"):
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": result["reply"]}
                )
                with st.chat_message("assistant"):
                    st.write(result["reply"])

            outfit = result["content"]
            st.session_state["chat_messages"].append(
                {"role": "assistant", "type": "outfit", "content": outfit}
            )
            with st.chat_message("assistant"):
                _render_outfit(outfit)

    except Exception as exc:
        error_msg = (
            f"Sorry, I ran into an issue: {exc}\n\n"
            "Please make sure the AI Stylist is properly configured."
        )
        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": error_msg}
        )
        with st.chat_message("assistant"):
            st.error(error_msg)

# ------------------------------------------------------------------
# Reset button
# ------------------------------------------------------------------
st.markdown("---")
if st.button("🔄 Start over"):
    st.session_state["chat_messages"] = []
    st.rerun()
