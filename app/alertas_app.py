"""
Qasa Alerta · alertas de helada a 3 km para el Callejón de Huaylas (Áncash).
NoTeX · Hackathon IA PUCP 2026.

    streamlit run app/app.py

GFS actual (Open-Meteo) -> ensamble de U-Nets de downscaling (nuestro modelo de Kaggle) -> mapas de 3 km
-> nivel de riesgo de helada por distrito y cultivo -> mensaje listo para WhatsApp / radio (español y quechua).
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import alertas as A
from motor import Downscaler, P

APP = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- datos y modelo
@st.cache_resource(show_spinner="Cargando el modelo (ensamble de U-Nets)…")
def cargar_modelo(max_redes):
    return Downscaler(max_redes=max_redes)


@st.cache_data(ttl=3 * 3600, show_spinner="Descargando el pronóstico GFS actual de Open-Meteo…")
def gfs_actual(horas):
    from gfs_forecast import get_gfs_forecast
    # 30 h pasadas: el modelo usa rezagos de 1, 2 y 6 h y la corrida de las 00 UTC del día
    X, t = get_gfs_forecast(forecast_hours=horas, past_hours=30, cache_path=str(APP / "gfs_cache.npz"),
                            cache_max_age_h=3)
    return X, t


def gfs_demo():
    d = np.load(APP / "demo_gfs.npz")
    return d["X"], d["times"].astype(str)


@st.cache_data(show_spinner=False)
def correr_modelo(X, times, max_redes, desde, horas):
    ds = cargar_modelo(max_redes)
    t0 = time.time()
    t = pd.to_datetime(times, format="%Y%m%d%H")
    solo = np.flatnonzero(t >= max(pd.Timestamp(desde), t[0] + pd.Timedelta(hours=6)))[:horas]
    Y, tp = ds.predecir(X, times, solo_horas=solo)
    gfs = P.interp(X, ds.static)  # GFS interpolado (sin modelo), para comparar
    idx = np.searchsorted(np.asarray(times), tp)
    return Y, tp, gfs[idx], time.time() - t0, len(ds.redes)


# ----------------------------------------------------------------------------- barra lateral
st.sidebar.image(str(APP / "logo.png"), width=72)
st.sidebar.title("PachaClima")
idioma = st.sidebar.radio("Idioma / Simi", ["Español", "Runasimi (quechua)"], horizontal=True)
QU = idioma.startswith("Runasimi")
st.sidebar.caption("Alertas de helada a 3 km para agricultores del Callejón de Huaylas y Conchucos")
fuente = st.sidebar.radio("Pronóstico de entrada", ["GFS actual (Open-Meteo)", "Demo: ola de frío 17-20 jul 2024"])
horas = st.sidebar.select_slider("Horizonte", options=[24, 48, 72], value=48, format_func=lambda h: f"{h} horas")
cultivo = st.sidebar.selectbox("Cultivo", list(A.CULTIVOS))
umbral = st.sidebar.number_input("Umbral de daño (°C)", value=float(A.CULTIVOS[cultivo]), step=0.5,
                                 help="Temperatura a 2 m desde la que el cultivo sufre daño. Valor referencial: ajústalo.")
n_redes = st.sidebar.slider("Redes del ensamble", 1, 35, 35,
                            help="35 redes = el ensamble del submission de Kaggle (≈1 s por red en CPU). Menos redes = más rápido.")

# ----------------------------------------------------------------------------- correr
en_vivo = fuente.startswith("GFS")
try:
    X, times = gfs_actual(horas) if en_vivo else gfs_demo()
except Exception as e:  # sin internet o límite de la API
    st.warning(f"No se pudo descargar el GFS actual ({type(e).__name__}). Mostrando la demo.")
    X, times = gfs_demo()
    en_vivo = False
times = np.asarray(times).astype(str)
desde = pd.Timestamp.utcnow().tz_localize(None).floor("h") if en_vivo else pd.Timestamp("2000-01-01")
try:
    cargar_modelo(n_redes)
except Exception as e:
    st.error("No se pudieron cargar los pesos del modelo. Copia los archivos unet_*.pt en models/ o publica el dataset "
             f"de Kaggle jaimerios2110/pachaclima-modelo. Detalle: {type(e).__name__}: {e}")
    st.stop()
Y, tp, G, seg, n_usadas = correr_modelo(X, times, n_redes, str(desde), horas)
static = cargar_modelo(n_redes).static
tab = A.tabla_distritos(Y, tp, static, umbral, Ygfs=G)

# ----------------------------------------------------------------------------- encabezado
st.title("PachaClima · ¿Chakraykiman qasa chayamunqachu?" if QU else "PachaClima · ¿Va a helar en mi chacra?")
ini, fin = A.a_lima(tp[0]), A.a_lima(tp[-1])
st.caption(f"Pronóstico del {A.fmt_hora(ini)} al {A.fmt_hora(fin)} (hora de Perú) · cultivo: **{cultivo}** "
           f"(umbral {umbral:+.1f} °C) · {n_usadas} redes · {seg:.0f} s de cálculo")

c = st.columns(4)
en_alerta = tab["Nivel"].isin(["Helada", "Helada fuerte"])
c[0].metric("Distritos con helada", f"{int(en_alerta.sum())} de {len(tab)}")
peor = tab.iloc[0]
c[1].metric("Mínima más baja", f"{tab['Tmin_C'].min():.1f} °C", peor["Distrito"], delta_color="off")
T = Y[..., 1] - 273.15
frio = (T.min(0) < umbral)
c[2].metric("Territorio bajo el umbral", f"{100 * frio.mean():.0f} %")
c[3].metric("Diferencia con el GFS crudo", f"{(tab['Tmin_C'] - tab['Tmin_GFS_C']).mean():+.1f} °C",
            help="Promedio en las capitales de distrito: mínima del modelo a 3 km menos la del GFS interpolado (27 km).")

# ----------------------------------------------------------------------------- mapa
lats, lons = static["wrf_lats"], static["wrf_lons"]
col_mapa, col_tabla = st.columns([1.05, 1])
with col_mapa:
    vista = st.radio("Mapa", ["Mínima a 3 km (nuestro modelo)", "Mínima del GFS crudo (27 km)", "Horas bajo el umbral"],
                     horizontal=True, label_visibility="collapsed")
    if vista.startswith("Horas"):
        z, cs, titulo = (T < umbral).sum(0), "Blues", "horas"
    else:
        z = T.min(0) if "modelo" in vista else G[..., 1].min(0) - 273.15
        cs, titulo = "RdBu_r", "°C"
    fig = go.Figure(go.Heatmap(z=z, x=lons, y=lats, colorscale=cs, colorbar=dict(title=titulo),
                               zmid=umbral if cs == "RdBu_r" else None,
                               hovertemplate="lat %{y:.2f} lon %{x:.2f}<br>%{z:.1f}<extra></extra>"))
    fig.add_contour(z=static["dem"], x=lons, y=lats, showscale=False, contours=dict(coloring="none", start=3000, end=6000, size=1000),
                    line=dict(color="rgba(0,0,0,0.25)", width=1), hoverinfo="skip")
    fig.add_scatter(x=tab["lon"], y=tab["lat"], mode="markers+text", text=tab["Distrito"], textposition="top center",
                    textfont=dict(size=10), marker=dict(size=10, color=[A.color_nivel(n) for n in tab["Nivel"]],
                                                        line=dict(color="white", width=1.5)),
                    customdata=tab[["Nivel", "Tmin_C"]], hovertemplate="%{text}<br>%{customdata[0]} · %{customdata[1]} °C<extra></extra>")
    fig.update_layout(height=760, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(title="Longitud"),
                      yaxis=dict(title="Latitud", scaleanchor="x", scaleratio=1), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Curvas grises: altitud cada 1000 m (3000-6000 m). Puntos: capitales de distrito coloreadas por nivel de riesgo.")

with col_tabla:
    st.subheader("Llaqtakunapa qasa willakuy" if QU else "Riesgo por distrito")
    vis = tab[["Distrito", "Altitud_m", "Nivel", "Tmin_C", "Tmin_GFS_C", "Hora_mas_fria", "Horas_bajo_umbral"]].rename(columns={
        "Altitud_m": "Altitud (m)", "Tmin_C": "Mín. 3 km (°C)", "Tmin_GFS_C": "Mín. GFS (°C)",
        "Hora_mas_fria": "Hora más fría", "Horas_bajo_umbral": "Horas < umbral"})
    colores = vis["Nivel"].map(A.color_nivel).tolist()
    if QU:
        vis = vis.assign(Nivel=vis["Nivel"].map(A.NIVEL_QU))
    st.dataframe(vis.style.apply(lambda s: [f"background-color: {c}; color: white" for c in colores], subset=["Nivel"]),
                 hide_index=True, width="stretch", height=520)
    st.download_button("⬇️ Descargar reporte (CSV)", tab.drop(columns=["i", "j"]).to_csv(index=False).encode("utf-8"),
                       file_name="qasa_alerta_distritos.csv", mime="text/csv")

    st.subheader("Llaqtapaq willakuy" if QU else "Mensaje para el distrito")
    d = st.selectbox("Distrito", tab["Distrito"].tolist())
    fila = tab.set_index("Distrito").loc[d].to_dict() | {"Distrito": d}
    msg_qu, msg_es = A.mensaje_qu(fila, cultivo), A.mensaje_es(fila, cultivo)
    if QU:
        st.text_area("Runasimi (WhatsApp / radio)", msg_qu, height=130)
        st.text_area("Castellano", msg_es, height=110)
    else:
        st.text_area("Español (WhatsApp / radio)", msg_es, height=110)
        st.text_area("Quechua ancashino", msg_qu, height=130)
    st.caption("Runasimi: traducción referencial, por validar con hablantes de Áncash antes de difundir.")

# ----------------------------------------------------------------------------- serie del distrito
st.subheader(f"Hora por hora en {d}")
i, j = int(fila["i"]), int(fila["j"])
hl = [A.a_lima(t) for t in tp]
f2 = go.Figure()
f2.add_scatter(x=hl, y=T[:, i, j], name="Temperatura 3 km (modelo)", line=dict(color="#1d4ed8", width=3))
f2.add_scatter(x=hl, y=G[:, i, j, 1] - 273.15, name="Temperatura GFS crudo", line=dict(color="#94a3b8", dash="dot"))
f2.add_hline(y=umbral, line_dash="dash", line_color="#dc2626", annotation_text=f"umbral {cultivo.lower()}")
f2.add_bar(x=hl, y=np.hypot(Y[:, i, j, 2], Y[:, i, j, 3]), name="Viento (m/s)", yaxis="y2", marker_color="rgba(245,158,11,0.35)")
f2.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(title="°C"),
                 yaxis2=dict(title="m/s", overlaying="y", side="right", showgrid=False), legend=dict(orientation="h"))
st.plotly_chart(f2, width="stretch")

with st.expander("¿Cómo funciona?"):
    st.markdown(f"""
1. **Entrada:** pronóstico GFS 0.25° de Open-Meteo sobre la grilla de la competencia (17×13 puntos), hora por hora.
2. **Modelo:** el mismo ensamble de U-Nets con el que competimos en Kaggle (score público 0.5146) convierte cada hora
   en mapas de 3 km (70×35) de humedad, temperatura y viento, usando el relieve, rezagos de 1-6 h y la corrida de 00 UTC.
3. **Producto:** para cada capital de distrito toma la celda de 3 km, calcula la mínima, la hora más fría y las horas
   bajo el umbral del cultivo, y asigna un nivel: *Helada fuerte* (≥2 °C bajo el umbral), *Helada*, *Vigilancia* (hasta 2 °C sobre el umbral) o *Sin riesgo*.
4. **Por qué 3 km:** el GFS (27 km) promedia valle y cumbre; nuestro modelo recupera el frío de las zonas altas y las quebradas.

Limitaciones: el modelo se entrenó con 4 meses de 2024 (feb-jun) en este dominio; la temperatura es a 2 m sobre el terreno
del modelo WRF, no a nivel de la planta (la helada en la hoja puede ser 1-3 °C más fría). Los umbrales por cultivo son referenciales.
""")
