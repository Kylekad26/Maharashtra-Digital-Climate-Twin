# =====================================================
# STYLES.PY — Custom CSS injection
# =====================================================
import streamlit as st


def inject_custom_css():
    """
    Inject minimal, safe global CSS.
    Rules:
     - No data-testid selectors (unreliable across Streamlit versions).
     - No hiding / resizing the native Streamlit header.
     - Theme colours come from config.toml; only supplementary layout CSS here.
    """
    st.markdown("""
<style>
/* ── Global base font bump & root cream background ── */
html, body, .stApp, [class*="css"] {
    font-size: 17px !important;
    background-color: #F5F1E8 !important;
}

/* ── Page chrome & Hide Deploy button ── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stToolbar"] {
    display: none !important;
}

/* Make the native header fully transparent so it never covers the map card.
   This leaves the collapse/expand toggle button floating above the content. */
[data-testid="stHeader"] {
    background: transparent !important;
}
/* Ensure the toggle button itself (if inside header) looks clean and clickable */
[data-testid="stHeader"] button {
    background: #F5F1E8 !important;
    border: 1px solid rgba(17, 17, 17, 0.8) !important;
    border-radius: 8px !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.1) !important;
}

.block-container {
    /* Push content right to the top to sit flush with browser chrome.
       The mode bar will sit here. */
    padding-top: 12px !important;
    padding-bottom: 24px !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
    max-width: 100% !important;
}

/* ── Mode Switcher Buttons ── */
/* Target the row of columns (the mode bar is the first element) 
   and give it left margin to avoid the floating toggle button,
   while raising its z-index above the transparent full-width header so it remains clickable */
.block-container > div > div:first-child {
    margin-left: 40px !important;
    position: relative;
    z-index: 1000000 !important;
}

button[kind="primary"] {
    background: #111111 !important;
    color: #F5F1E8 !important;
    border: 2px solid #111111 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
}
button[kind="secondary"] {
    background: #F5F1E8 !important;
    color: #111111 !important;
    border: 2px solid #111111 !important;
    border-radius: 8px !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05) !important;
}

/* ── Map card ─────────────────────────────────────────────────────────────
   Target the Streamlit container that wraps the iframe directly, OR the placeholder class.
─────────────────────────────────────────────────────────────────────────── */
div:has(> iframe), .map-card-placeholder {
    background: #F5F1E8 !important;
    border: 2px solid #111111 !important;
    border-radius: 12px !important;
    padding: 12px !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15) !important;
    box-sizing: border-box !important;
    margin-top: 8px !important;
    /* Fill viewport height minus a safety margin for browser chrome AND the new mode bar.
       (12px top + 24px bottom + ~50px mode bar + 8px gap + safety gap = ~130px) */
    height: calc(100vh - 130px) !important;
    width: 100% !important;
    /* Explicitly keep map below header toggle z-index */
    z-index: 10;
}

/* Style the iframe inside to fill the card completely */
div:has(> iframe) > iframe {
    border-radius: 8px !important;
    height: 100% !important;
    width: 100% !important;
}

/* ── Sidebar Cards ── */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(17, 17, 17, 0.8) !important;
    border-radius: 10px !important;
    background: #F5F1E8 !important;
    padding: 0px !important;
    margin-bottom: 12px !important;
}

/* Reset margin for stVerticalBlock inside the wrapper so padding looks even */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 12px !important;
}
</style>
""", unsafe_allow_html=True)
