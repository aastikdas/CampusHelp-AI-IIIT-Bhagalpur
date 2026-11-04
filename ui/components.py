"""
Reusable UI components for CampusHelp AI.
Production-grade academic interface with 16px rounded borders,
light yellow background, proper padding, and clean icons.
"""

import streamlit as st
from config import config


def inject_custom_css() -> None:
    """Injects custom styling: light yellow bg, 16px rounded black borders, and preserved icon fonts."""
    st.markdown(
        """
        <style>
        /* Force light theme colors & clean typography */
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main {
            background-color: #fefee9 !important;
            font-family: Arial, "Helvetica Neue", Helvetica, sans-serif;
            color: #000000 !important;
        }

        /* Sidebar light yellow background & solid black border */
        [data-testid="stSidebar"] {
            background-color: #fbf9d8 !important;
            border-right: 1.5px solid #000000 !important;
        }

        /* CRITICAL: Preserve Streamlit Material Icons font so 'face', 'smart_toy', '_arrow' don't render as raw text */
        [data-testid="stIconMaterial"], .material-symbols-rounded, .material-symbols-outlined, 
        [data-testid="stChatMessageAvatar"] span, [data-testid="stExpanderToggleIcon"] span,
        [data-testid="stExpander"] summary span {
            font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
            font-style: normal !important;
            display: inline-block !important;
            visibility: visible !important;
        }

        /* Chat messages: 16px rounded border, clean padding */
        [data-testid="stChatMessage"] {
            border: 1.5px solid #000000 !important;
            border-radius: 16px !important;
            background-color: #ffffff !important;
            margin-bottom: 16px !important;
            padding: 16px 20px !important;
            box-shadow: none !important;
        }

        /* Avatar styling with proper spacing */
        [data-testid="stChatMessageAvatar"] {
            margin-right: 12px !important;
        }

        /* All expanders: 16px rounded border with proper padding */
        div[data-testid="stExpander"] {
            border: 1.5px solid #000000 !important;
            border-radius: 16px !important;
            background-color: #ffffff !important;
            margin-top: 10px !important;
            margin-bottom: 14px !important;
            overflow: hidden !important;
            box-shadow: none !important;
        }

        details[data-testid="stExpander"] > summary {
            border-bottom: 1px solid #000000 !important;
            background-color: #fbf9d8 !important;
            font-weight: 700 !important;
            color: #000000 !important;
            padding: 10px 16px !important;
            border-radius: 14px 14px 0 0 !important;
        }

        /* Buttons: 16px rounded border, clean padding */
        button, .stButton > button {
            border: 1.5px solid #000000 !important;
            border-radius: 16px !important;
            background-color: #ffffff !important;
            color: #000000 !important;
            font-family: Arial, "Helvetica Neue", Helvetica, sans-serif !important;
            font-weight: 600 !important;
            font-size: 13px !important;
            padding: 8px 18px !important;
            box-shadow: none !important;
            transition: all 0.15s ease-in-out !important;
        }

        button:hover, .stButton > button:hover {
            background-color: #fbf9d8 !important;
            border-color: #000000 !important;
            color: #000000 !important;
        }

        /* Inputs & Textareas: 16px rounded border */
        [data-testid="stChatInput"], [data-testid="stChatInput"] textarea, div[data-baseweb="input"], input, select {
            border: 1.5px solid #000000 !important;
            border-radius: 16px !important;
            background-color: #ffffff !important;
            color: #000000 !important;
            font-family: Arial, "Helvetica Neue", Helvetica, sans-serif !important;
            padding: 10px 16px !important;
            box-shadow: none !important;
        }

        /* Metric cards: 16px rounded border */
        div[data-testid="metric-container"] {
            border: 1.5px solid #000000 !important;
            border-radius: 16px !important;
            padding: 12px 16px !important;
            background-color: #ffffff !important;
            box-shadow: none !important;
        }

        /* Tabs styling */
        button[data-baseweb="tab"] {
            font-family: Arial, "Helvetica Neue", Helvetica, sans-serif !important;
            color: #000000 !important;
            border-bottom: 2px solid transparent !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            border-bottom: 2px solid #000000 !important;
            font-weight: 700 !important;
            color: #000000 !important;
        }

        /* Dataframes & Tables: 16px rounded */
        [data-testid="stDataFrame"] {
            border: 1.5px solid #000000 !important;
            border-radius: 16px !important;
            overflow: hidden !important;
        }

        /* Remove any AI glowing or floating shadows */
        * {
            box-shadow: none !important;
            text-shadow: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Renders the top institutional header banner with 16px rounded border and icons."""
    st.markdown(
        f"""
        <div style="background-color: #ffffff; border: 2px solid #000000; border-radius: 16px; padding: 20px 24px; margin-bottom: 18px;">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;">
                <div>
                    <h1 style="margin: 0; font-size: 22px; font-weight: 700; color: #000000; font-family: Arial, sans-serif;">
                        🏛️ {config.INSTITUTE_NAME} — Campus Helpdesk
                    </h1>
                    <p style="margin: 6px 0 0 0; font-size: 13px; color: #333333; font-family: Arial, sans-serif;">
                        Official Document-Grounded Student Query System &bull; {config.COURSE_CODE}: {config.COURSE_NAME}
                    </p>
                </div>
                <div style="text-align: right; font-size: 12px; color: #000000; border-left: 1.5px solid #000000; padding-left: 18px;">
                    <div><strong>Course:</strong> {config.COURSE_CODE}</div>
                    <div><strong>Team:</strong> {', '.join(config.TEAM_MEMBERS)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Renders the standard academic notice with 16px rounded black border."""
    st.markdown(
        """
        <div style="border: 1.5px solid #000000; border-radius: 16px; background-color: #ffffff; padding: 12px 18px; margin-bottom: 16px; font-size: 13px; color: #000000; font-family: Arial, sans-serif;">
            ℹ️ <strong>Official Notice:</strong> All responses are grounded in verified circulars, ordinances, and curricula from IIIT Bhagalpur (<a href="https://www.iiitbh.ac.in" target="_blank" style="color: #000000; text-decoration: underline;">https://www.iiitbh.ac.in</a>). For administrative inquiries, contact the Academic Section.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(index_loaded: bool = False, total_chunks: int = 0, total_docs: int = 0) -> None:
    """Renders system status in the sidebar with 16px rounded borders and friendly icons."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 System Information")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("Documents", total_docs)
    with col2:
        st.metric("Indexed Chunks", total_chunks)

    if index_loaded:
        st.sidebar.markdown(
            '<div style="border: 1.5px solid #000000; border-radius: 16px; background: #ffffff; padding: 8px 12px; font-size: 12px; font-weight: 600; margin-top: 10px;">🟢 Index Status: Active (FAISS FlatIP)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div style="border: 1.5px solid #000000; border-radius: 16px; background: #ffffff; padding: 8px 12px; font-size: 12px; font-weight: 600; margin-top: 10px;">🟡 Index Status: Ready to Build</div>',
            unsafe_allow_html=True,
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        <div style="font-size: 11px; color: #111111; line-height: 1.6;">
            <strong>⚙️ Configuration Parameters:</strong><br>
            • Embedding: {config.EMBEDDING_MODEL_NAME}<br>
            • Generator: {config.GEMINI_MODEL}<br>
            • Search Depth: {config.TOP_K_RETRIEVAL} passages<br>
            • Threshold: {config.SIMILARITY_THRESHOLD}
        </div>
        """,
        unsafe_allow_html=True,
    )
