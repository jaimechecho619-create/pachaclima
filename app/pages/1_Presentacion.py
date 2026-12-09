"""Página del producto PachaClima dentro de la misma app de Streamlit."""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="PachaClima · presentación", page_icon=str(Path(__file__).resolve().parents[1] / "logo.png"), layout="wide")
html = (Path(__file__).resolve().parents[2] / "docs" / "index.html").read_text(encoding="utf-8")
html = html.replace('<a class="btn" id="lnk-', '<a target="_blank" class="btn" id="lnk-')
html = html.replace('</head>', '<style>.hero{min-height:auto!important}</style></head>', 1)
components.html(html, height=900, scrolling=True)
