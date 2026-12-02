# Forecasting air pollution in Monterrey with an LSTM

*[Versión en español](README.es.md)*

A recurrent neural network (LSTM) that forecasts **ozone (O₃)** and **particulate matter (PM10, PM2.5)** 1 to 6 hours ahead at the stations of **SIMA**, the air quality monitoring network of the Monterrey metropolitan area (Mexico). It uses the pollution and weather of the last 24 hours across the whole network.

![3-hour O3 forecast at station CENTRO, test year 2024](figuras/pronostico_O3_3h.png)

## Main results

Station CENTRO, test year **2024** (never used for training or early stopping). Root mean squared error (RMSE) in ppb; the LSTM figure is the mean over 3 random seeds.

| Horizon | Persistence¹ | Same hour yesterday | Linear regression² | **LSTM** | LSTM improvement |
|---|---|---|---|---|---|
| 1 h | 8.32 | 15.10 | 5.44 | **5.01** | 40% vs. persistence |
| 3 h | 18.55 | 15.09 | 9.78 | **9.22** | 39% vs. same hour yesterday |
| 6 h | 27.60 | 15.11 | 12.09 | **11.44** | 24% vs. same hour yesterday |

¹ "The next hour will be the same as the current one." Hard to beat at 1 hour, because O₃ changes little from one hour to the next.
² Ridge regression with exactly the same inputs as the LSTM. It checks whether the LSTM's extra complexity pays off: the LSTM beats it by 5–8%.

## Data

**Source:** hourly SIMA data (Government of Nuevo León), 2020–2024: 15 stations, 8 pollutants (CO, NO, NO₂, NOₓ, O₃, PM10, PM2.5, SO₂) and 7 weather variables (temperature, humidity, pressure, solar radiation, rainfall, wind speed and wind direction). About 650,000 station-hour records in total.

The original files came in six different formats and had problems that were not visible at first glance. `construir_base.py` merges them into a single dataset and corrects:

- **Time shifts.** One file had stations shifted by ±1 hour, and by up to 2 hours from May 2024. Another was shifted by 1 hour from April 2021 and had duplicated hours. I found these by comparing overlapping files with each other and checking that the daily peak of solar radiation fell at midday.
- **Daylight saving time.** SIMA records standard time all year, but the equipment at one station (Juárez) ran on daylight saving time in 2020–2022. I found it by comparing its temperature, humidity and O₃ against the rest of the network, month by month.
- **Quality control**, based on SIMA's official rules: values outside the physical range and −9999 codes, PM2.5 > PM10, impossible jumps in temperature and pressure, and "stuck" sensors (the same value for 24 hours or more).

Result: a complete hourly grid per station, with missing values left empty (not interpolated), plus a column with Monterrey local clock time.

![Share of hours without an O3 value, by station and month](figuras/faltantes_O3.png)

## Methodology

### Building the sequences (`preparar_datos.py`)
- **Inputs:** 24 hours of history at the target station (the pollutant, related pollutants and weather).
- **Cyclical features:** hour of day, day of week, day of year and wind direction, encoded as sine and cosine, so that 23:00 and 0:00, or 359° and 1°, end up close together.
- **Missing data:** standardization (with statistics from the training period only), filling with 0 (the mean), and one indicator column per variable that tells the model which values are estimates. Sequences with more than 10% missing inputs are discarded.
- **Masked loss:** sequences with some missing targets are not discarded; those targets are simply left out of the error. This recovers **27% more training data** without ever training on an invented value.
- **Time-based split:** training 2020–2022, validation 2023 (early stopping) and test 2024. At the end, the model is retrained on 2020–2023.

### Neighboring stations as inputs
O₃ is carried by the wind between parts of the city, so what other stations measure holds information about what is coming. I compared five ways of giving the model this information:

| Mode | Description |
|---|---|
| `ninguno` | No neighbor information |
| `crudos` | The pollutant at each of the other 13 stations |
| **`compactos`** | 6 physically motivated features: network mean and spread; **upwind O₃** (stations weighted by how directly the wind blows from them toward the target station, and by inverse distance) and its difference from the target station; network-average wind |
| `proyectados` | Each station's O₃ multiplied by the wind convergence between it and the target station |
| `flujo` | O₃ inflow/outflow balance at the station (inspired by flux divergence) |

**LSTM RMSE (O₃, ppb) by neighbor mode**, test year 2024, mean over 3 seeds:

| Horizon | ninguno | crudos | **compactos** | proyectados | flujo |
|---|---|---|---|---|---|
| 1 h | 5.68 | 5.40 | **5.01** | 5.74 | 5.63 |
| 3 h | 9.65 | 10.28 | **9.22** | 9.84 | 9.58 |
| 6 h | **11.40** | 13.14 | 11.44 | 11.70 | 11.53 |

**Conclusions:**
- The **compact** features improve the forecast by 12% at 1 hour and 4.5% at 3 hours, consistently across all 3 seeds.
- The **raw** stations cause overfitting (26 redundant columns) and make the longer horizons worse.
- At 6 hours the neighbors no longer help: air takes only a few hours to cross the city, and at that horizon the daily solar cycle dominates.

### Why long gaps are not interpolated
To decide how to handle missing data, I hid real values, filled them with different methods and measured each method's error (`explorar_faltantes.py`). Linear interpolation is only reliable for gaps of 1–3 hours, and most missing hours sit in gaps lasting days or weeks. That is why the model uses missing-data indicators instead of invented values.

![Error of each filling method by gap length](figuras/prueba_imputacion.png)

## Project structure

| File | What it does |
|---|---|
| `construir_base.py` | Merges and cleans the raw SIMA data → `Base de datos/SIMA_2020_2024.xlsx` and `.csv` |
| `explorar_faltantes.py` | Analyzes how missing data is distributed and tests filling methods |
| `preparar_datos.py` | Builds the training sequences (target, horizon, neighbors, masked loss) |
| `con.py` | Defines, trains and evaluates the LSTM; plots the forecast |
| `baselines.py` | Reference models: persistence, same hour yesterday, typical average, ridge regression |
| `experimentos.py` | Runs combinations of horizon × neighbor mode × configuration over several seeds and summarizes the results |

The code is commented in a tutorial style: each script explains what every step does and why, and the pandas, NumPy, matplotlib and PyTorch commands it uses.

## How to reproduce

```bash
python3.11 -m venv ~/venvs/ml
source ~/venvs/ml/bin/activate
pip install torch pandas numpy matplotlib openpyxl xlsxwriter

python construir_base.py       # 1. builds the dataset from "Raw Data/"
python baselines.py            # 2. reference models
python con.py                  # 3. trains and evaluates one LSTM (settings in preparar_datos.py)
python experimentos.py         # 4. systematic comparison (~1 h on a MacBook Air M1)
```

The variable to predict, the horizon and the neighbor mode are set in the configuration section of `preparar_datos.py` (`TARGET`, `HORIZON`, `MODO_VECINOS`). The raw data is not included in the repository; it can be requested from SIMA and placed in `Raw Data/`.

## Next steps

- **Controlling overfitting** (in progress): the model reaches its best point within the first 1–3 epochs. I am comparing a loss on the last step only, input noise, a smaller model, stronger regularization and a lower learning rate.
- **Global multi-station model:** a single model trained on all 15 stations, with about 14 times more (and more varied) examples, which forces it to learn general patterns instead of memorizing one station's episodes.
- **Multi-task forecasting:** several horizons and pollutants at once from the same input.
- **Weather forecasts as inputs,** for the 6–12 hour horizons, where the information from neighboring stations has run out.

## Tools
Python · PyTorch · pandas · NumPy · matplotlib
