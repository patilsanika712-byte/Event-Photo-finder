import pickle
from pathlib import Path
import numpy as np
import streamlit as st
from deepface import DeepFace

st.set_page_config(
    page_title="FaceFind — Patil Photography & Graphics",
    page_icon="📸",
    layout="centered",
)

# Dark-mode FaceFind UI matching your HTML design
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    #MainMenu, footer, header {visibility: hidden;}
    .stApp {
        background:
            radial-gradient(ellipse at 75% -10%, #25204a 0, transparent 35%),
            radial-gradient(ellipse at 0 45%, #102b38 0, transparent 28%),
            #090b12;
        color: #f5f7ff;
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {
        max-width: 960px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 2.2rem;
        flex-wrap: wrap;
        gap: 12px;
    }
    .brand-name {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.35rem;
        letter-spacing: -0.6px;
        color: #f5f7ff;
    }
    .brand-name span { color: #a99aff; }
    .privacy-pill {
        border: 1px solid #283448;
        background: #111827aa;
        color: #aebbd0;
        border-radius: 99px;
        padding: 7px 14px;
        font-size: 0.78rem;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .privacy-dot {
        width: 7px;
        height: 7px;
        background: #5de0ae;
        border-radius: 50%;
        box-shadow: 0 0 10px #5de0ae;
        display: inline-block;
    }
    .hero {
        text-align: center;
        margin: 0 auto 2rem auto;
        max-width: 700px;
    }
    .eyebrow {
        color: #a99aff;
        text-transform: uppercase;
        letter-spacing: 2.4px;
        font-size: 0.7rem;
        font-weight: 700;
    }
    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.1rem, 5vw, 3.6rem);
        line-height: 1.05;
        letter-spacing: -2px;
        margin: 12px 0;
        color: #f5f7ff;
    }
    .hero h1 em {
        font-style: normal;
        background: linear-gradient(90deg, #a88aff, #5cdaeb);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .hero p {
        color: #929bb0;
        font-size: 0.96rem;
        line-height: 1.65;
    }
    .panel-card {
        background: linear-gradient(145deg, #151b29ed, #101521ed);
        border: 1px solid #252d40;
        border-radius: 20px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1.2rem;
    }
    .step-label {
        font-size: 0.68rem;
        color: #a99aff;
        letter-spacing: 1.4px;
        font-weight: 700;
        text-transform: uppercase;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        justify-content: center;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: #111521;
        border: 1px solid #252d40;
        border-radius: 12px;
        padding: 0.5rem 1.2rem;
        color: #aebbd0;
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(100deg, #a98bff, #65dce8) !important;
        color: #0a1020 !important;
        border-color: transparent !important;
    }
    .dl-btn {
        display: block;
        text-align: center;
        border-radius: 12px;
        padding: 0.55rem 0.9rem;
        margin: 0.45rem 0 1.2rem 0;
        font-weight: 700;
        font-size: 0.85rem;
        text-decoration: none;
        color: #0a1020 !important;
        background: linear-gradient(100deg, #a98bff, #65dce8);
    }
    .dl-btn:hover { filter: brightness(1.08); }
    [data-testid="stImage"] img {
        border-radius: 15px;
        border: 1px solid #252d40;
    }
    .site-footer {
        text-align: center;
        color: #68748a;
        font-size: 0.78rem;
        margin-top: 2.5rem;
        line-height: 1.7;
    }
    .site-footer a { color: #56d8e8; text-decoration: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Top Header Bar
st.markdown(
    """