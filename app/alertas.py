"""Lógica de negocio de Qasa Alerta: distritos, umbrales por cultivo, niveles de riesgo y mensajes."""
from datetime import timedelta

import numpy as np
import pandas as pd

# Capitales de distrito del Callejón de Huaylas y Conchucos dentro del dominio WRF (coordenadas aproximadas)
DISTRITOS = [
    ("Caraz", "Huaylas", -9.048, -77.810), ("Yungay", "Yungay", -9.139, -77.745),
    ("Mancos", "Yungay", -9.190, -77.715), ("Shilla", "Carhuaz", -9.230, -77.620),
    ("Carhuaz", "Carhuaz", -9.282, -77.646), ("Marcará", "Carhuaz", -9.322, -77.598),
    ("Tarica", "Huaraz", -9.393, -77.575), ("Jangas", "Huaraz", -9.400, -77.580),
    ("Huaraz", "Huaraz", -9.527, -77.528), ("Olleros", "Huaraz", -9.667, -77.465),
    ("Recuay", "Recuay", -9.722, -77.455), ("Ticapampa", "Recuay", -9.756, -77.443),
    ("Cátac", "Recuay", -9.802, -77.431), ("Aija", "Aija", -9.783, -77.609),
    ("Pira", "Huaraz", -9.580, -77.700), ("Pariacoto", "Huaraz", -9.557, -77.887),
    ("Chavín de Huántar", "Huari", -9.587, -77.178), ("San Marcos", "Huari", -9.522, -77.159),
    ("Huari", "Huari", -9.348, -77.172), ("Chacas", "Asunción", -9.162, -77.366),
    ("Yanama", "Yungay", -9.020, -77.470), ("Piscobamba", "Mariscal Luzuriaga", -8.862, -77.358),
    ("Pomabamba", "Pomabamba", -8.820, -77.460), ("Chiquián", "Bolognesi", -10.152, -77.157),
]

# Temperatura (°C, a 2 m) desde la que se esperan daños. Valores referenciales de literatura agronómica.
CULTIVOS = {
    "Papa": -2.0, "Maíz": 0.0, "Haba": -3.0, "Quinua (en floración)": -2.0,
    "Hortalizas / almácigos": 0.0, "Alfalfa / pastos": -4.0,
}

NIVELES = [  # (nombre, color, condición sobre margen = Tmin - umbral del cultivo)
    ("Helada fuerte", "#7b2cbf"), ("Helada", "#1d4ed8"), ("Vigilancia", "#f59e0b"), ("Sin riesgo", "#16a34a"),
]


def a_lima(t_utc):
    return pd.to_datetime(str(t_utc), format="%Y%m%d%H") - timedelta(hours=5)


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def fmt_hora(t):
    return f"{DIAS[t.dayofweek]} {t.day:02d}/{t.month:02d} {t.hour:02d}:00"


def celda(static, lat, lon):
    i = int(np.abs(static["wrf_lats"] - lat).argmin())
    j = int(np.abs(static["wrf_lons"] - lon).argmin())
    return i, j


def nivel(tmin, umbral):
    m = tmin - umbral
    if m < -2:
        return "Helada fuerte"
    if m < 0:
        return "Helada"
    if m < 2:
        return "Vigilancia"
    return "Sin riesgo"


def color_nivel(n):
    return dict(NIVELES)[n]


ACCIONES = {
    "Helada fuerte": "Riego ligero por la tarde, cubrir almácigos y cultivos jóvenes, cosechar lo que esté listo y abrigar animales.",
    "Helada": "Riego ligero al atardecer y cubrir almácigos/hortalizas con mantas o paja antes de las 6 p. m.",
    "Vigilancia": "Revisar el pronóstico de la tarde; tener a mano coberturas y agua para riego.",
    "Sin riesgo": "Labores normales.",
}


def tabla_distritos(Y, times, static, umbral, Ygfs=None):
    """Resumen por distrito a partir de los mapas de 3 km del modelo."""
    T = Y[..., 1] - 273.15
    filas = []
    for nombre, prov, lat, lon in DISTRITOS:
        i, j = celda(static, lat, lon)
        serie = T[:, i, j]
        k = int(serie.argmin())
        horas_bajo = int((serie < umbral).sum())
        viento = float(np.hypot(Y[k, i, j, 2], Y[k, i, j, 3]))
        f = dict(Distrito=nombre, Provincia=prov, Altitud_m=int(static["dem"][i, j]),
                 Tmin_C=round(float(serie[k]), 1), Hora_mas_fria=fmt_hora(a_lima(times[k])),
                 Horas_bajo_umbral=horas_bajo, HR_en_Tmin=int(Y[k, i, j, 0]), Viento_en_Tmin=round(viento, 1))
        if Ygfs is not None:
            f["Tmin_GFS_C"] = round(float(Ygfs[:, i, j, 1].min() - 273.15), 1)
        f["Nivel"] = nivel(f["Tmin_C"], umbral)
        f["Que_hacer"] = ACCIONES[f["Nivel"]]
        f["lat"], f["lon"], f["i"], f["j"] = lat, lon, i, j
        filas.append(f)
    orden = {n: k for k, (n, _) in enumerate(NIVELES)}
    return pd.DataFrame(filas).sort_values(["Nivel", "Tmin_C"], key=lambda s: s.map(orden) if s.name == "Nivel" else s)


def mensaje_es(fila, cultivo):
    if fila["Nivel"] == "Sin riesgo":
        return (f"Qasa Alerta · {fila['Distrito']}: sin riesgo de helada para {cultivo.lower()} en los próximos días. "
                f"Mínima esperada {fila['Tmin_C']} °C.")
    return (f"⚠️ Qasa Alerta · {fila['Distrito']} ({fila['Altitud_m']} m): {fila['Nivel'].upper()} para "
            f"{cultivo.lower()}. Mínima {fila['Tmin_C']} °C el {fila['Hora_mas_fria']} (hora de Perú), "
            f"{fila['Horas_bajo_umbral']} h bajo el umbral. Qué hacer: {fila['Que_hacer']}")


NIVEL_QU = {"Helada fuerte": "Sinchi qasa", "Helada": "Qasa", "Vigilancia": "Qawapakuy", "Sin riesgo": "Mana qasa"}
ACCIONES_QU = {
    "Helada fuerte": "Tardinnaw chakrata llapsalla qarpay, almacigokunata, malta tarpuykunata qatay, kallpasqata pallay, uywakunata wasiman qatiy.",
    "Helada": "Tardinnaw chakrata llapsalla qarpay; almacigokunata, yuyukunata frazadawan ichuwan qatay, manaraq 6 tardi kaptin.",
    "Vigilancia": "Tardi willakuyta qaway; qatanakunata yakutapis listuta charay.",
    "Sin riesgo": "Imaypis kaqllam llamkay.",
}


def mensaje_qu(fila, cultivo=""):
    """Willakuy en quechua ancashino (traducción referencial; validar con hablantes locales antes de difundir)."""
    c = cultivo.lower()
    if fila["Nivel"] == "Sin riesgo":
        return (f"PachaClima · Qasa Willakuy · {fila['Distrito']}: kay punchawkunaqa manam qasa kanqatsu {c}paq. "
                f"Aswan chiri: {fila['Tmin_C']} °C.")
    return (f"⚠️ PachaClima · Qasa Willakuy · {fila['Distrito']} ({fila['Altitud_m']} m): "
            f"{NIVEL_QU[fila['Nivel']].upper()} {c}paq. {fila['Hora_mas_fria']} tutapa qasa kanqa "
            f"({fila['Tmin_C']} °C), {fila['Horas_bajo_umbral']} hora chiri. Ima ruranapaq: {ACCIONES_QU[fila['Nivel']]}")
