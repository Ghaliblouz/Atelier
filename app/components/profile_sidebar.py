"""
Reusable profile selector sidebar.

Call render_profile_sidebar() once per page to get the current profile dict.
"""

import streamlit as st


def render_profile_sidebar() -> dict:
    """
    Render gender / occasion / season selectors in the sidebar.

    Returns:
        {
            "gender":  "Men" | "Women",
            "occasion": str,
            "season":   str,
            "weather":  "cold" | "warm",
        }
    """
    st.sidebar.markdown(
        "<h2 style='font-family:Playfair Display,serif;font-size:1.1rem;"
        "font-weight:700;letter-spacing:0.08em;margin-bottom:4px;'>✦ Your Profile</h2>",
        unsafe_allow_html=True,
    )

    gender = st.sidebar.selectbox(
        "Gender",
        ["Women", "Men"],
        key="sidebar_gender",
    )
    occasion = st.sidebar.selectbox(
        "Occasion",
        ["Casual", "Formal", "Sports", "Ethnic", "Party", "Smart Casual"],
        key="sidebar_occasion",
    )
    season = st.sidebar.selectbox(
        "Season",
        ["Summer", "Winter", "Spring", "Fall"],
        key="sidebar_season",
    )

    weather = "cold" if season in ("Winter", "Fall") else "warm"

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Profile: **{gender}** · **{occasion}** · **{season}**\n\n"
        f"Weather: **{'Cold' if weather == 'cold' else 'Warm'}**"
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Display")
    show_images = st.sidebar.toggle(
        "Show product images",
        value=True,
        key="sidebar_show_images",
        help="Fetches images from Google via SerpApi. Each unique item is cached for the session.",
    )

    return {
        "gender":     gender,
        "occasion":   occasion,
        "season":     season,
        "weather":    weather,
        "show_images": show_images,
    }
