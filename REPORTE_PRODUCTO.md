# Reporte del producto · NoTeX

**Integrantes:** Jaime Rios Chiuca, Felix Moises Huaman Llanos, Gabriel Briceño Ypanaque, Astrid Sanchez Gonzales
**Producto:** PachaClima — https://pachaclima.streamlit.app (página) y https://pachaclima.streamlit.app/alertas (app de alertas)
**Video pitch:** _pendiente_

---

## 1. ¿Qué modelo o arquitectura usaron?

Ensamble de U-Nets residuales (`WeatherUNetV2`, en `train/pipeline_v7.py`). Cada red recibe 74 canales locales en la grilla de 3 km (GFS interpolado de la hora y de 1, 2 y 6 h antes, la corrida de 00 UTC, anomalías respecto a la climatología horaria, 16 features de relieve —altura, pendientes, orientación, rugosidad— y 5 de viento) más 28 canales regionales (la grilla GFS 17×13 completa), y predice la **corrección** sobre una línea base (GFS para RH, climatología para T/U/V) normalizada por el denominador de la métrica. Pérdida: la métrica del reto (RMSE normalizado) o MSE según la familia; promedio de pesos de las últimas 5 épocas. Validación temporal en 3 cortes: 1-15 mayo, 1-15 junio y 24-30 junio (entrenando solo con datos anteriores).

| | |
|---|---|
| Arquitectura | 35-45 U-Nets residuales + Ridge sobre EOFs + mezcla con modelos previos y calibración de sesgo |
| Parámetros / tamaño de los pesos | 1.83 M por red · 3.7 MB en fp16 (132 MB las 35) |
| Score en el leaderboard público | **0.51492** |
| Score en tu validación local | 0.504 (promedio de los 3 cortes; GFS interpolado: −0.08) |
| Tiempo de inferencia (24 h) y hardware | ≈1 s por red en CPU de 2 núcleos (10 redes ≈ 10 s) |

## 2. ¿Para quién es y qué problema le resuelve?

Agricultores de papa, maíz, haba y quinua del Callejón de Huaylas y Conchucos, y las agencias agrarias y municipios que les avisan. Hoy deciden si regar al atardecer, cubrir almácigos o cosechar antes con el pronóstico de la ciudad o del GFS, que promedia en un cuadrado de 27 km el fondo del valle (2 300 m) y la puna (4 500 m). Con PachaClima saben **si va a helar en su distrito, a qué hora y cuántas horas bajo el umbral de su cultivo**.

## 3. ¿Cuál es la propuesta de valor del producto?

Una alerta de helada a la escala de la chacra (3 km, 81 veces más detalle que el GFS), por cultivo, con la acción concreta que hay que tomar y lista para difundir por WhatsApp o radio en español y quechua.

## 4. ¿Por qué tu producto es diferente a algo usual?

Las apps de clima dan un número por ciudad. PachaClima usa un modelo entrenado con simulaciones WRF de alta resolución de este mismo territorio: separa valle, ladera y puna, compara su mínima con la del GFS y la traduce a umbrales agronómicos por cultivo y a un mensaje en el idioma del usuario.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. `app/gfs_forecast.py` baja el GFS 0.25° de Open-Meteo sobre la grilla de la competencia, con 30 h previas (para los rezagos).
2. `app/motor.py` arma exactamente las mismas features del entrenamiento y corre las U-Nets exportadas (`models/`), con la calibración del submission final → mapas horarios de 70×35 celdas de RH, T, U y V.
3. `app/alertas.py` toma la celda de cada capital de distrito: mínima, hora más fría, horas bajo el umbral del cultivo y nivel (Helada fuerte / Helada / Vigilancia / Sin riesgo), y genera el mensaje.
4. La app muestra el mapa de mínimas a 3 km frente al GFS crudo, la tabla por distrito (descargable en CSV) y la serie hora por hora.

## 6. Limitaciones y próximos pasos

- Entrenado con feb-jun 2024: fuera de esa temporada la climatología de referencia es menos representativa (usamos `--sin-dia` para no depender del día del año).
- Temperatura a 2 m sobre el terreno del WRF: la helada en la hoja puede ser 1-3 °C más fría; los umbrales por cultivo son referenciales.
- El texto en quechua es una plantilla que debe validar un hablante local.
- Próximos pasos: envío automático por WhatsApp/SMS, validación con estaciones del SENAMHI, umbrales por fenología y más años de entrenamiento.
