# Pronóstico de contaminación atmosférica en Monterrey con LSTM

Modelo de redes neuronales recurrentes (LSTM) para pronosticar **ozono (O₃)** y **partículas (PM10, PM2.5)** con 1 a 6 horas de anticipación en las estaciones del Sistema Integral de Monitoreo Ambiental (**SIMA**) del Área Metropolitana de Monterrey, a partir de la contaminación y la meteorología de las últimas 24 horas en toda la red de estaciones.

![Pronóstico de O3 a 3 horas en la estación CENTRO, año de prueba 2024](figuras/pronostico_O3_3h.png)

## Resultados principales

Estación CENTRO, año de prueba **2024** (nunca visto durante el entrenamiento ni la selección de modelos). Error medio cuadrático (RMSE) en ppb; el LSTM es el promedio de 3 semillas.

| Horizonte | Persistencia¹ | Misma hora de ayer | Regresión lineal² | **LSTM** | Mejora del LSTM |
|---|---|---|---|---|---|
| 1 h | 8.32 | 15.10 | 5.44 | **5.01** | 40% vs. persistencia |
| 3 h | 18.55 | 15.09 | 9.78 | **9.22** | 39% vs. misma hora de ayer |
| 6 h | 27.60 | 15.11 | 12.09 | **11.44** | 24% vs. misma hora de ayer |

¹ "La próxima hora será igual que la actual". Es difícil de superar a 1 hora, porque el O₃ cambia poco de una hora a otra.
² Regresión ridge con exactamente las mismas entradas que el LSTM. Sirve para comprobar que la complejidad del LSTM se justifica: el LSTM la supera entre 5% y 8%.

## Datos

**Fuente:** datos horarios del SIMA (Gobierno de Nuevo León), 2020–2024: 15 estaciones, 8 contaminantes (CO, NO, NO₂, NOₓ, O₃, PM10, PM2.5, SO₂) y 7 variables meteorológicas (temperatura, humedad, presión, radiación solar, lluvia, velocidad y dirección del viento). En total, unos 650 mil registros estación-hora.

Los archivos originales venían en seis formatos distintos y tenían problemas que no eran evidentes a simple vista. `construir_base.py` los integra en una sola base y corrige:

- **Desfases horarios.** Un archivo traía estaciones corridas ±1 hora, y desde mayo de 2024 hasta 2 horas. Otro estaba desfasado 1 hora desde abril de 2021 y tenía horas duplicadas. Para detectarlo comparé los archivos traslapados entre sí y verifiqué que el máximo diario de radiación solar cayera al mediodía.
- **Horario de verano.** El SIMA registra en hora estándar todo el año, pero el equipo de una estación (Juárez) estuvo en horario de verano en 2020–2022. Lo detecté comparando su temperatura, humedad y O₃ contra el resto de la red, mes por mes.
- **Control de calidad**, con base en las reglas oficiales del SIMA: valores fuera de rango físico y códigos −9999, PM2.5 > PM10, saltos imposibles de temperatura y presión, y sensores "pegados" (el mismo valor durante 24 horas o más).

Resultado: una malla horaria completa por estación, con los faltantes como valores vacíos (no se interpolan), más una columna con la hora de reloj de Monterrey.

![Porcentaje de horas sin dato de O3 por estación y mes](figuras/faltantes_O3.png)

## Metodología

### Preparación de las secuencias (`preparar_datos.py`)
- **Entradas:** 24 horas de historia de la estación objetivo (el contaminante, contaminantes relacionados y meteorología).
- **Variables cíclicas:** hora del día, día de la semana, día del año y dirección del viento, codificadas como seno y coseno, para que las 23:00 y las 0:00, o 359° y 1°, queden cerca.
- **Datos faltantes:** estandarización (con estadísticas solo del periodo de entrenamiento), relleno con 0 (la media) y una columna indicadora por variable que le dice al modelo qué valores son estimados. Las secuencias con más de 10% de entradas faltantes se descartan.
- **Pérdida enmascarada:** las secuencias con algunos objetivos faltantes no se descartan; esos objetivos simplemente no entran al cálculo del error. Así se recupera un **27% más de datos** de entrenamiento sin entrenar nunca con un valor inventado.
- **División temporal:** entrenamiento 2020–2022, validación 2023 (early stopping y selección de configuraciones) y prueba 2024 (se usa una sola vez). Al final se reentrena con 2020–2023.

### Estaciones vecinas como entradas
El O₃ se transporta con el viento entre las zonas de la ciudad, así que lo que miden otras estaciones contiene información sobre lo que llegará. Comparé cinco formas de dárselo al modelo:

| Modo | Descripción |
|---|---|
| `ninguno` | Sin información de vecinos |
| `crudos` | El contaminante en cada una de las otras 13 estaciones |
| **`compactos`** | 6 variables con base física: promedio y dispersión de la red; **O₃ a barlovento** (las estaciones ponderadas por qué tan directamente sopla el viento desde ellas hacia la estación objetivo, y por la inversa de la distancia) y su diferencia con la estación; viento promedio de la red |
| `proyectados` | O₃ de cada estación por la convergencia del viento entre ella y la estación objetivo |
| `flujo` | Balance de entrada y salida de O₃ en la estación (inspirado en la divergencia del flujo) |

**RMSE del LSTM (O₃, ppb) por modo de vecinos**, promedio de 3 semillas:

| Horizonte | ninguno | crudos | **compactos** | proyectados | flujo |
|---|---|---|---|---|---|
| 1 h | 5.68 | 5.40 | **5.01** | 5.74 | 5.63 |
| 3 h | 9.65 | 10.28 | **9.22** | 9.84 | 9.58 |
| 6 h | **11.40** | 13.14 | 11.44 | 11.70 | 11.53 |

**Conclusiones:**
- Las variables **compactas** mejoran el pronóstico un 12% a 1 hora y un 4.5% a 3 horas, y en las 3 semillas.
- Las estaciones **crudas** provocan sobreajuste (26 columnas redundantes) y empeoran los horizontes largos.
- A 6 horas los vecinos ya no aportan: el aire tarda pocas horas en cruzar la ciudad, y a ese horizonte domina el ciclo solar diario.

### Por qué no interpolar los huecos largos
Para decidir cómo tratar los faltantes, escondí valores reales y los rellené con distintos métodos para medir el error de cada uno (`explorar_faltantes.py`). La interpolación lineal solo es confiable para huecos de 1–3 horas, y la mayoría de las horas faltantes están en huecos de días o semanas. Por eso el modelo usa indicadores de faltantes en vez de valores inventados.

![Error de cada método de relleno según la longitud del hueco](figuras/prueba_imputacion.png)

## Estructura del proyecto

| Archivo | Qué hace |
|---|---|
| `construir_base.py` | Integra y limpia los datos crudos del SIMA → `Base de datos/SIMA_2020_2024.xlsx` y `.csv` |
| `explorar_faltantes.py` | Analiza la distribución de los datos faltantes y prueba métodos de relleno |
| `preparar_datos.py` | Construye las secuencias de entrenamiento (objetivo, horizonte, vecinos, pérdida enmascarada) |
| `con.py` | Define, entrena y evalúa el LSTM; grafica el pronóstico |
| `baselines.py` | Modelos de referencia: persistencia, misma hora de ayer, promedio típico, regresión ridge |
| `experimentos.py` | Corre combinaciones de horizonte × vecinos × configuración con varias semillas y resume los resultados |

Cada script empieza con un docstring que describe qué hace, qué genera y cómo correrlo; las opciones de configuración al inicio de cada archivo están comentadas.

## Cómo reproducirlo

```bash
python3.11 -m venv ~/venvs/ml
source ~/venvs/ml/bin/activate
pip install torch pandas numpy matplotlib openpyxl xlsxwriter

python construir_base.py       # 1. arma la base a partir de "Raw Data/"
python baselines.py            # 2. modelos de referencia
python con.py                  # 3. entrena y evalúa un LSTM (configuración en preparar_datos.py)
python experimentos.py         # 4. comparación sistemática (~1 h en una MacBook Air M1)
```

Lo que se predice, el horizonte y el modo de vecinos se eligen en la sección de configuración de `preparar_datos.py` (`TARGET`, `HORIZON`, `MODO_VECINOS`). Los datos crudos no se incluyen en el repositorio; se pueden solicitar al SIMA y colocar en `Raw Data/`.

## Siguientes pasos

- **Control del sobreajuste** (en curso): el modelo alcanza su mejor punto en las primeras 1–3 épocas. Estoy comparando la pérdida solo en el último paso, el ruido en las entradas, un modelo más pequeño, regularización más fuerte y una tasa de aprendizaje menor.
- **Modelo global multi-estación:** un solo modelo entrenado con las 15 estaciones, con unas 14 veces más ejemplos y más variados, que obliga a aprender patrones generales en lugar de memorizar episodios de una estación.
- **Pronóstico multi-tarea:** varios horizontes y contaminantes a la vez desde la misma entrada.
- **Pronósticos meteorológicos como entradas,** para los horizontes de 6–12 horas, donde la información de las estaciones vecinas ya se agotó.

## Herramientas
Python · PyTorch · pandas · NumPy · matplotlib
