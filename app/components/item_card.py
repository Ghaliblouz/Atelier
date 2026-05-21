"""
Reusable item card renderer — fashion-forward aesthetic.

Card layout (when images enabled):
  ┌──────────────────┐
  │   product image  │  (fetched via SerpApi, persistent disk cache)
  ├──────────────────┤
  │  Product Name    │
  │  [Cat] [Color]   │
  │  [Style] [score] │
  └──────────────────┘
"""

import streamlit as st

from app.components.image_cache import get_image, prefetch_images, is_cached

_TYPE_EMOJI = {
    "Top":       "👕",
    "Bottom":    "👖",
    "Shoe":      "👟",
    "Accessory": "👜",
    "Outerwear": "🧥",
}

_TYPE_COLORS = {
    "Top":       "#2C3E50",
    "Bottom":    "#8E44AD",
    "Shoe":      "#16A085",
    "Accessory": "#C0392B",
    "Outerwear": "#2980B9",
}

_SCORE_THRESHOLDS = [(0.80, "#27ae60"), (0.55, "#e67e22"), (0.0, "#c0392b")]


def _badge(text: str, bg: str, text_color: str = "#fff") -> str:
    return (
        f'<span style="background:{bg};color:{text_color};border-radius:20px;'
        f'padding:2px 9px;font-size:0.68rem;font-weight:600;'
        f'letter-spacing:0.03em;margin-right:4px;display:inline-block;'
        f'margin-bottom:3px;">{text}</span>'
    )


def _score_color(score: float) -> str:
    for threshold, color in _SCORE_THRESHOLDS:
        if score >= threshold:
            return color
    return "#888"


def render_item_card(
    row,
    score: float | None = None,
    score_label: str = "match",
    key: str = "",
    show_images: bool = True,
) -> bool:
    """
    Render one item card. Returns True if the user clicked "View details".
    """
    name         = row.get("name", "Unknown")
    product_type = row.get("product_type", "")
    color        = row.get("color", "")
    style        = row.get("style", "")

    type_color = _TYPE_COLORS.get(product_type, "#555")
    type_emoji = _TYPE_EMOJI.get(product_type, "")

    # Build badge strip
    badges = ""
    if product_type:
        badges += _badge(f"{type_emoji} {product_type}", type_color)
    if color:
        badges += _badge(color, "#555")
    if style:
        badges += _badge(style, "#7f8c8d")
    if score is not None:
        pct = round(score * 100)
        badges += _badge(f"★ {pct}% {score_label}", _score_color(score))

    # ── Image via st.image() — the only reliable way to display external URLs ──
    if show_images:
        gender = row.get("gender", "")
        url = get_image(name, product_type=product_type, color=color, gender=gender)
        if url:
            st.image(url, width="stretch")
        else:
            # Emoji placeholder (no image found / SerpApi unavailable)
            st.markdown(
                f'<div style="background:linear-gradient(135deg,#f5f5f5,#e8e8e8);'
                f'border-radius:8px;padding:28px 0;text-align:center;'
                f'font-size:2.8rem;margin-bottom:4px;">'
                f'{type_emoji or "👗"}</div>',
                unsafe_allow_html=True,
            )

    # ── Text / badge strip ──
    card_html = f"""
<div style="
    border:1px solid #e8e8e8;
    border-radius:0 0 10px 10px;
    background:#ffffff;
    padding:10px 12px 8px 12px;
    margin-bottom:6px;
    box-shadow:0 2px 8px rgba(0,0,0,0.05);
">
  <p style="font-weight:700;font-size:0.8rem;margin:0 0 6px 0;
             line-height:1.35;color:#1a1a1a;
             display:-webkit-box;-webkit-line-clamp:2;
             -webkit-box-orient:vertical;overflow:hidden;">
    {name}
  </p>
  <div style="line-height:1.8;">{badges}</div>
</div>
"""
    st.markdown(card_html, unsafe_allow_html=True)
    clicked = st.button("View details →", key=f"card_btn_{key}",
                        use_container_width=True)
    return clicked


def render_card_grid(
    items,
    score_col: str | None = None,
    score_label: str = "match",
    cols: int = 4,
    page_key: str = "2_Item_Detail",
    id_prefix: str = "grid",
    show_images: bool = True,
) -> None:
    """
    Render a horizontal grid of item cards with parallel image prefetching.

    When a card is clicked, stores the item in session_state and switches pages.
    """
    if hasattr(items, "iterrows"):
        rows = list(items.iterrows())
    else:
        rows = list(enumerate(items))

    if not rows:
        return

    # Prefetch images BEFORE rendering any card — show spinner only for uncached names
    if show_images:
        items_meta = [
            {
                "name":         row.get("name", ""),
                "product_type": row.get("product_type", ""),
                "color":        row.get("color", ""),
                "gender":       row.get("gender", ""),
            }
            for _, row in rows if hasattr(row, "get")
        ]
        uncached = [m for m in items_meta if m["name"] and not is_cached(m["name"])]
        if uncached:
            with st.spinner(f"Loading {len(uncached)} image{'s' if len(uncached)>1 else ''}…"):
                prefetch_images(items_meta)
        elif items_meta:
            prefetch_images(items_meta)  # instant (all cached)

    columns = st.columns(cols)
    for i, (idx, row) in enumerate(rows):
        with columns[i % cols]:
            score = None
            if score_col and hasattr(row, "__getitem__"):
                try:
                    score = float(row[score_col])
                except (KeyError, TypeError, ValueError):
                    score = None

            item_idx = row.get("item_idx", idx) if hasattr(row, "get") else idx
            clicked = render_item_card(
                row,
                score=score,
                score_label=score_label,
                key=f"{id_prefix}_{i}",
                show_images=show_images,
            )
            if clicked:
                st.session_state["selected_item_row"] = dict(row)
                st.session_state["selected_item_idx"] = int(item_idx)
                st.switch_page(f"pages/{page_key}.py")
