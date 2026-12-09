# models/

- `preprocesamiento.npz`: climatologías por hora y media/desviación de las features (calculadas con todo el train oficial).
- `static.npz`: grilla y relieve de la competencia.
- `unet_notebooks_UNet_*.pt`: pesos fp16 de las 35 U-Nets (3.7 MB cada una, 132 MB en total). No están en GitHub por tamaño: la app los descarga del dataset de Kaggle `jaimerios2110/pachaclima-modelo` (salida de `notebooks/jaime_rios_exportar_pesos.ipynb`).
