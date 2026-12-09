# PachaClima · alertas de helada a 3 km para el Callejón de Huaylas

**Equipo NoTeX · Hackathon IA PUCP 2026**

PachaClima convierte el pronóstico global **GFS (≈27 km)** en mapas de **3 km** de humedad, temperatura y viento para la Cordillera Blanca (Áncash) con un ensamble de U-Nets, y los traduce en **alertas de helada por distrito y por cultivo**, con un mensaje listo para WhatsApp o radio en español y quechua.

- **Página del producto:** https://pachaclima.vercel.app (también en https://pachaclima.streamlit.app)
- **App de alertas:** https://pachaclima.streamlit.app/alertas (o en local: `streamlit run app/app.py`)
- **Video pitch:** _pendiente_
- **Integrantes (equipo NoTeX):** Jaime Rios Chiuca, Felix Moises Huaman Llanos, Gabriel Briceño Ypanaque, Astrid Sanchez Gonzales

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

La primera vez, la app baja los pesos de las redes (fp16, ~3.7 MB cada una) del dataset de Kaggle
[`jaimerios2110/pachaclima-modelo`](https://www.kaggle.com/datasets/jaimerios2110/pachaclima-modelo) a `models/`.
También puedes copiarlos a mano en `models/` (`unet_*.pt`). El preprocesamiento (`models/preprocesamiento.npz`) y la grilla (`models/static.npz`) ya están en el repo.

En la barra lateral eliges:
- **Pronóstico de entrada:** GFS actual de Open-Meteo (en vivo) o la demo offline (ola de frío del 17 al 20 de julio de 2024).
- **Cultivo y umbral de daño**, horizonte (24-72 h) y cuántas redes del ensamble usar (≈1 s por red en CPU).

## Estructura

```text
app/      app.py (Streamlit) · motor.py (GFS → 3 km con nuestras redes) · alertas.py (distritos, umbrales, mensajes) · gfs_forecast.py (Open-Meteo)
train/    pipeline_v7.py (features, U-Net, entrenamiento) · submission_notebook.ipynb (ensamble final → submission.csv)
notebooks/ notebooks de Kaggle de entrenamiento de cada familia de redes, análisis y exportación de pesos
models/   preprocesamiento.npz · static.npz · (unet_*.pt se descargan)
web/      página del producto
```

## Modelo en una línea

Ensamble de 35 U-Nets (1.8 M parámetros cada una) que predicen la corrección sobre el GFS interpolado usando relieve, rezagos de 1/2/6 h, la corrida de 00 UTC y climatologías por hora; mezclado con modelos previos del equipo y calibrado. Score público en Kaggle: **0.51492** (45 redes). Detalle en [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md).

## Reproducir el submission

1. Correr en Kaggle los notebooks de `notebooks/` (cada uno entrena 5 U-Nets con `train/pipeline_v7.py`, 3 cortes de validación + modelo final con todo el train, semillas fijas).
2. Correr `notebooks/jaime_rios_analisis12.ipynb` (promedia las redes + Ridge) y `train/submission_notebook.ipynb` (mezcla final y calibración) → `k104_45redes.csv`.
3. `notebooks/jaime_rios_exportar_pesos.ipynb` exporta los pesos fp16 que usa la app y verifica que reproducen las predicciones.
