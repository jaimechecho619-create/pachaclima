"""PachaClima · punto de entrada de la app (Streamlit Community Cloud: app/app.py)."""
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
st.set_page_config(page_title="PachaClima · heladas a 3 km", page_icon=str(APP / "logo.png"), layout="wide")
nav = st.navigation([
    st.Page(str(APP / "inicio.py"), title="Inicio", default=True),
    st.Page(str(APP / "alertas_app.py"), title="Alertas de helada", url_path="alertas"),
])
nav.run()
