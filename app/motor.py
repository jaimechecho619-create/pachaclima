"""
Motor de downscaling de NoTeX (Jaime Rios): GFS 0.25° (17x13) -> mapas WRF de 3 km (70x35).

Usa EXACTAMENTE el mismo código de features y la misma red (WeatherUNetV2) que el pipeline
de entrenamiento de Kaggle (train/pipeline_v7.py), con los pesos guardados en models/.

    from motor import Downscaler
    ds = Downscaler()                          # carga pesos y preprocesamiento de models/
    Y, t = ds.predecir(X, times)               # X: (H,17,13,4) de gfs_forecast.py
    # Y: (N,70,35,4) RH %, T K, U m/s, V m/s · fila 0 = sur · t: horas UTC 'YYYYMMDDHH'
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "train"))
import pipeline_v7 as P  # noqa: E402  (mismo código que entrenó el modelo)

DEN = torch.tensor(P.DEN, dtype=torch.float32)[None, :, None, None]
# Calibración final del submission de Kaggle (ajustada en el leaderboard público)
SESGO = np.array([1.2, -0.10, -0.04, 0.0], np.float32)
ESTIRAR_VIENTO = 1.04
# Todas las redes se entrenaron con --sin-dia: las features de día del año valen 0.
# Así el modelo no depende de la estación del entrenamiento (feb-jun) y puede usarse todo el año.
P.SIN_DIA = True


# Pesos publicados en Kaggle (salida del notebook de exportación). Orden: una red por familia primero.
DATASET_PESOS = os.environ.get("PACHACLIMA_PESOS", "jaimerios2110/pachaclima-modelo")
NOTEBOOK_PESOS = "jaimerios2110/notebook5ea2d2de41"
REDES = ["A", "F", "K", "P", "U", "k", "p", "J", "N", "t",
         "B", "G", "L", "Q", "W", "l", "q", "C", "H", "M", "R", "X", "m", "r",
         "D", "I", "O", "S", "Y", "n", "s", "E", "T", "Z", "o"]


def descargar_pesos(carpeta, n):
    """Si models/ no tiene los pesos, los baja del dataset público de Kaggle (sin credenciales)."""
    import kagglehub
    carpeta.mkdir(parents=True, exist_ok=True)
    for r in REDES[:n]:
        nombre = f"unet_notebooks_UNet_{r}.pt"
        destino = carpeta / nombre
        if not destino.exists():
            ruta = f"producto/models/{nombre}"
            try:
                p = kagglehub.dataset_download(DATASET_PESOS, path=ruta)
            except Exception:
                # Respaldo: la salida pública del notebook que exportó los pesos
                p = kagglehub.notebook_output_download(NOTEBOOK_PESOS, path=ruta)
            shutil.copy(p, destino)
    return sorted(carpeta.glob("unet_*.pt"), key=lambda f: REDES.index(f.stem.rsplit("_", 1)[-1]) if f.stem.rsplit("_", 1)[-1] in REDES else 99)


class Downscaler:
    def __init__(self, carpeta_modelos=RAIZ / "models", static_path=None, max_redes=None, device="cpu"):
        carpeta = Path(carpeta_modelos)
        prep = np.load(carpeta / "preprocesamiento.npz")
        self.prep = {k: prep[k] for k in prep.files}
        sp = static_path or (carpeta / "static.npz")
        self.static = {k: v for k, v in np.load(sp).items()}
        self.top, self.grid = P.topo_grid(self.static)   # también fija los gradientes del relieve
        self.device = torch.device(device)
        archivos = sorted(carpeta.glob("unet_*.pt"))
        if len(archivos) < (max_redes or len(REDES)):
            archivos = descargar_pesos(carpeta, max_redes or len(REDES))
        if max_redes:
            archivos = archivos[:max_redes]
        if not archivos:
            raise FileNotFoundError(f"No hay pesos unet_*.pt en {carpeta}")
        self.redes = []
        for f in archivos:
            net = P.WeatherUNetV2(74, 28, self.grid.clone())
            sd = torch.load(f, map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.float() for k, v in sd.items()})
            self.redes.append(net.to(self.device).eval())
        self.nombres = [f.stem for f in archivos]

    def predecir(self, X, times, solo_horas=None, calibrar=True, batch=8, progreso=None):
        """
        X     : (H, 17, 13, 4) GFS horario en unidades físicas (fila 0 = norte), como gfs_forecast.py
        times : (H,) 'YYYYMMDDHH' en UTC
        solo_horas : índices de X a predecir (por defecto, todas las horas con al menos 6 h previas)
        Devuelve (Y, times_pred) con Y (N, 70, 35, 4) en RH %, T K, U, V m/s, fila 0 = sur.
        """
        X = np.asarray(X, np.float32)
        t = pd.DatetimeIndex(pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H", utc=True))
        if solo_horas is None:
            solo_horas = np.flatnonzero(t >= t[0] + pd.Timedelta(hours=6)) if len(t) > 6 else np.arange(len(t))
        solo_horas = np.asarray(solo_horas)
        local = P.interp(X, self.static)
        p = self.prep
        ds = P.WeatherDatasetV2(local, X, t, p["clima_local"], p["clima_regional"], p["clima_wrf"], self.top,
                                indices=solo_horas)
        ds.media_local, ds.std_local = p["media_local"], p["std_local"]
        ds.media_regional, ds.std_regional = p["media_regional"], p["std_regional"]
        loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False)
        suma = None
        den = DEN.to(self.device)
        with torch.no_grad():
            for k, net in enumerate(self.redes):
                out = []
                for l, r, b, h in loader:
                    l, r, b, h = [x.to(self.device) for x in (l, r, b, h)]
                    out.append((b + net(l, r, h) * den).cpu().numpy().transpose(0, 2, 3, 1))
                y = np.concatenate(out)
                suma = y if suma is None else suma + y
                if progreso:
                    progreso((k + 1) / len(self.redes))
        Y = suma / len(self.redes)
        if calibrar:
            Y = Y + SESGO
            for v in (2, 3):
                m = Y[..., v].mean()
                Y[..., v] = m + ESTIRAR_VIENTO * (Y[..., v] - m)
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        return Y.astype(np.float32), np.asarray(times)[solo_horas]
