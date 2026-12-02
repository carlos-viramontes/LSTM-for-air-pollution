"""
=====================================================================================
 preparar_datos.py  -  Turns the SIMA base into training sequences for the LSTM
=====================================================================================

WHAT IT DOES
    0. The variable to predict is set by TARGET (O3, PM10 or PM2.5) and how far ahead by
       HORIZON (in hours). The inputs are chosen to match the target (EXTRA_POR_OBJETIVO).
    1. Loads one station from 'Base de datos/SIMA_2020_2024_largo.csv'.
    2. Replaces wind direction (degrees) by its sine and cosine.
    3. Splits it by DATE into train (2020-2022), validation (2023) and test (2024).
    4. Standardizes every measured variable using the TRAIN mean and standard deviation.
    5. Adds one indicator column per variable: 1 = the value was missing, 0 = real.
    6. Fills the missing values with 0 (= the average, after standardizing).
    7. Adds time features (hour of day, day of week, day of year) as sine/cosine pairs.
    8. Cuts the series into 24-hour sequences and keeps only the good ones:
         - at most 10% of the main station's input values may be missing (filled), and
         - with MASKED_LOSS = False: all 24 target values must be real;
           with MASKED_LOSS = True : only the LAST target (the actual forecast) must be
           real; missing targets inside the sequence stay as NaN and con.py leaves them
           out of the error (see "THE MASKED LOSS" below).
         Either way, we never train or grade on a filled value.

HOW TO USE IT
    It's a module: con.py and baselines.py import it.
        from preparar_datos import preparar
        datos = preparar()                                  # uses the settings below
        datos = preparar(target="PM10 (ug/m3)", horizon=12) # or override them
    You can also run it alone to see a summary of the sequences it builds:
        python preparar_datos.py

WHY STANDARDIZE BEFORE FILLING WITH 0?
    In raw units 0 is a real, extreme value: 0 ppb of O3 happens; 0 mmHg of pressure
    would be absurd next to the real ~714. After standardizing, z = (x - mean) / std,
    every variable is centered at 0 with a spread of 1, so 0 means "the average value":
    a neutral guess. The indicator column then tells the model "this one is a guess".
    (LSTMs also train much better when all inputs have a similar scale.)

WHY THREE PERIODS: TRAIN, VALIDATION, TEST
    * train (2020-2022): the model learns its weights from these years.
    * validation (2023): checked after every epoch to decide WHEN TO STOP training and
      to compare settings. Since we make decisions with it, it slowly stops being
      "unseen" data.
    * test (2024): used ONCE, at the very end, for the honest final score. If we chose
      the epoch or the settings by looking at 2024, its score would be optimistic.

WHY THE SPLIT HAPPENS FIRST
    The mean and std must come ONLY from the training years. If they included 2023 or
    2024, information from those periods would leak into training, and their scores
    would look better than they really are. For the same reason, sequences never cross
    the boundaries between periods.

WHY SINE AND COSINE FOR PERIODIC THINGS (hours, days, wind direction)
    Hour 23 and hour 0 are 1 hour apart, but as plain numbers they look 23 apart.
    The fix: place each value on a circle. For a cycle of length P (24 hours, 7 days,
    365.25 days, 360 degrees), the angle is  2*pi * value / P, and we feed the model
    two numbers: sin(angle) and cos(angle). Neighbors on the circle get similar pairs:
        hour 23 -> (sin, cos) = (-0.26, 0.97)      hour 0 -> (0.00, 1.00)
    Why two numbers and not just the sine? Because sine alone repeats: hour 3 and
    hour 9 give the same sine. The (sin, cos) pair is unique for every point on the circle.

THE MASKED LOSS
    Each sequence has 24 targets (the value H hours after each of its 24 input hours).
    Requiring all 24 to be real throws away the whole sequence when even one is missing:
    about 30% of the sequences, and with them ~23 real targets each.
    With the masked loss we keep those sequences. Missing targets are stored as NaN, and
    con.py computes the error only over the real ones:
        error = sum over REAL targets of (prediction - real)^2  /  number of real targets
    Missing targets contribute exactly 0, so the model still never learns from an
    invented value; it just stops wasting the real ones. The last target is always real,
    so the 2024 evaluation (last step) is unchanged and comparable with earlier runs.

ABOUT THE TIME USED
    Time features are computed from "Fecha y hora", which is fixed UTC-6 (no daylight
    saving). That follows the sun, which is what drives O3 most. (Traffic follows the
    clock, which was 1 h ahead in the summers of 2020-2022; a possible later refinement.)
"""

import os

import numpy as np
import pandas as pd
# sliding_window_view builds every "window" of consecutive rows of an array WITHOUT
# copying the data (it's a different view of the same memory), so it's fast and light.
from numpy.lib.stride_tricks import sliding_window_view

# =====================================================================================
# SETTINGS
# =====================================================================================
BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "Base de datos", "SIMA_2020_2024_largo.csv")

STATION = "CENTRO"
# What we want to predict. Options prepared below: "O3 (ppb)", "PM10 (ug/m3)", "PM2.5 (ug/m3)".
TARGET = "PM10 (ug/m3)"
# How many hours ahead to predict. 1 = next hour. 12 = the value 12 hours after the last
# input hour (e.g. with data up to 8:00, predict 20:00).
HORIZON = 1

# Measured inputs = the target itself (its own past is very informative) + other
# pollutants that help for that target + meteorology.
# The target goes FIRST: the persistence baseline relies on it being column 0.
# Extra pollutants per target:
#   O3    -> none (kept as before, so results stay comparable).
#   PM10  -> PM2.5 (correlation 0.64 at CENTRO), NO2 (0.45, traffic) and CO (traffic).
#   PM2.5 -> PM10, NO2 and CO, for the same reasons.
# Each extra input also adds its own missing values, so a few more sequences get
# discarded by the 10% rule. That's the price of the extra information.
EXTRA_POR_OBJETIVO = {
    "O3 (ppb)": [],
    "PM10 (ug/m3)": ["PM2.5 (ug/m3)", "NO2 (ppb)", "CO (ppm)"],
    "PM2.5 (ug/m3)": ["PM10 (ug/m3)", "NO2 (ppb)", "CO (ppm)"],
}
# RAINF (rain) is NOT included: at CENTRO it is exactly 0 in every hour of 2020-2023
# (the sensor wasn't reporting) but has values in 2024. In training it would be a constant
# column (useless), and in the test year it would suddenly show values the model never saw.
METEO = ["PRS (mmHg)", "RH (%)", "SR (kW/m2)", "TOUT (ºC)", "WSR (km/h)", "WDR (azimutal)"]
WIND_DIR = "WDR (azimutal)"    # this one is replaced by its sine and cosine

LOOKBACK = 24                  # hours in each input sequence (a full daily cycle)
MAX_MISSING = 0.10             # max fraction of filled values allowed in an input sequence
MASKED_LOSS = True             # keep sequences with some missing targets (see docstring)
VAL_START = "2023-01-01"       # validation period starts here (train = everything before)
TEST_START = "2024-01-01"      # test period starts here (validation = until the day before)
# Which calendar cycles to give the model, each as a (sin, cos) pair. Remove names from the
# tuple to test whether a feature helps or hurts. Watch out: "dia_anio" + "dia_semana"
# together almost identify a specific date in the training years (May 30 fell on a
# different weekday each year), which can let the model memorize dates (overfitting).
TIME_FEATURES = ("hora", "dia_semana", "dia_anio")


# ---- Other stations as inputs ----------------------------------------------------------
# Pollution travels with the wind, so what other stations measure now tells the model
# what may arrive later. Three ways to give that information to the model:
#
#   "ninguno"   -> no neighbor information.
#   "crudos"    -> the target pollutant at every other station, one column each, plus its
#                  missing indicator (26 columns for O3). Best at 1 h ahead, but so many
#                  redundant columns make models overfit at longer horizons.
#   "compactos" -> 6 summary columns built with some physics (see vecinos_compactos()):
#                  network average and spread of the pollutant, the pollutant UPWIND of the
#                  station (weighted by wind direction and distance), that value minus the
#                  station's own, and the network's average wind. In tests with a linear
#                  model it was never worse than "ninguno" and better from 1 to 6 h ahead.
#   "proyectados" -> one column per neighbor station i (plus its missing indicator):
#                  pollutant_i x [(wind at the main station - wind at i) . r_i], where r_i
#                  is the unit vector from the main station toward station i. The bracket
#                  is how fast the air at the two stations approaches along the line
#                  joining them (convergence > 0, divergence < 0). See vecinos_proyectados().
#   "flujo"     -> 3 columns inspired by divergence: how much of the pollutant flows INTO
#                  the station from its neighbors, how much flows OUT of it, and the net
#                  balance (in - out > 0 = accumulating). See vecinos_flujo().
MODO_VECINOS = "compactos"
# A station is used only if it has data for at least this fraction of the TRAINING hours.
# Otherwise (e.g. NOROESTE3, which started in Dec-2022) it would be an all-filled column in
# training and suddenly real in the test: the same problem as the rain sensor.
COBERTURA_MINIMA_VECINOS = 0.50
# Upwind O3 is left empty when the total upwind weight is below this (almost no station
# with data is upwind). 0.02 ~ the lowest 2% of hours in the data.
PESO_MINIMO_BARLOVENTO = 0.02

# Station coordinates (latitude, longitude), from the SIMA station list.
COORDENADAS = {
    "CENTRO": (25.67602, -100.335847), "NORESTE": (25.74543, -100.25502),
    "NORESTE2": (25.77722, -100.188055), "NORESTE3": (25.791343, -100.078176),
    "NOROESTE": (25.75712, -100.365974), "NOROESTE2": (25.783331, -100.585833),
    "NOROESTE3": (25.785307, -100.463958), "NORTE": (25.80194, -100.343056),
    "NORTE2": (25.729787, -100.310028), "SUR": (25.575383, -100.249371),
    "SURESTE": (25.66827, -100.24958), "SURESTE2": (25.64611, -100.095555),
    "SURESTE3": (25.60087, -99.995334), "SUROESTE": (25.675356, -100.460037),
    "SUROESTE2": (25.66528, -100.412778),
}


def features_para(target):
    """List of measured input columns of the main station for a target (target first)."""
    return [target] + EXTRA_POR_OBJETIVO[target] + METEO


FEATURES = features_para(TARGET)    # inputs for the default target


# =====================================================================================
# 1. LOAD ONE STATION AND TRANSFORM WIND DIRECTION
# =====================================================================================
def cargar_estacion(station=STATION, features=FEATURES):
    """Returns a DataFrame for one station: rows = hours (DatetimeIndex), columns = features."""
    # usecols reads only the columns we need: faster and lighter than reading everything.
    d = pd.read_csv(CSV, usecols=["Estacion", "Fecha y hora"] + features,
                    parse_dates=["Fecha y hora"])
    df = d[d["Estacion"] == station].set_index("Fecha y hora")[features]
    # The base already has every hour (missing hours are NaN rows), but sorting and
    # .asfreq("h") guarantee it: asfreq re-indexes to one row per hour and inserts NaN
    # rows if any hour were absent. Sequences must be made of CONSECUTIVE hours.
    return df.sort_index().asfreq("h")


def cargar_red(target):
    """The target pollutant, wind direction and wind speed at EVERY station, as three wide
    tables (one row per hour, one column per station).

    df.pivot(index, columns, values) turns the long table (one row per station-hour) into a
    wide one. .sort_index().asfreq("h") guarantees one row per consecutive hour.
    """
    cols = [target, "WDR (azimutal)", "WSR (km/h)"]
    d = pd.read_csv(CSV, usecols=["Estacion", "Fecha y hora"] + cols,
                    parse_dates=["Fecha y hora"])
    def ancha(v):
        return d.pivot(index="Fecha y hora", columns="Estacion", values=v).sort_index().asfreq("h")
    return ancha(target), ancha("WDR (azimutal)"), ancha("WSR (km/h)")


def vecinos_con_cobertura(C, station, val_start=VAL_START, cobertura=COBERTURA_MINIMA_VECINOS):
    """Other stations with enough training data. Returns (their table, excluded names).
    Coverage = fraction of training hours with data: .notna().mean() per column."""
    V = C.drop(columns=station)
    cov = V.loc[:pd.Timestamp(val_start) - pd.Timedelta(hours=1)].notna().mean()
    excluidas = sorted(cov[cov < cobertura].index)
    return V.drop(columns=excluidas), excluidas


def rumbo(desde, hacia):
    """Compass bearing (degrees from North, clockwise) from one station to another.

    Standard great-circle formula. 0 = the other station is due North, 90 = due East.
    np.arctan2(x, y) gives the angle of the vector (x, y) in radians, in the right quadrant.
    """
    (la1, lo1), (la2, lo2) = COORDENADAS[desde], COORDENADAS[hacia]
    la1, la2, dlo = np.radians(la1), np.radians(la2), np.radians(lo2 - lo1)
    x = np.sin(dlo) * np.cos(la2)
    y = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dlo)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def distancia_km(a, b):
    """Distance in km between two stations (haversine formula, Earth radius 6371 km)."""
    (la1, lo1), (la2, lo2) = COORDENADAS[a], COORDENADAS[b]
    la1, la2, dla, dlo = map(np.radians, (la1, la2, la2 - la1, lo2 - lo1))
    h = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def componentes(direccion_grados, velocidad=1.0):
    """Wind as (east, north) components of the direction it comes FROM.

    An angle can't be averaged directly (the mean of 350 and 10 degrees is 180, the exact
    opposite). Averaging the components and converting back gives the right answer (0).
    """
    r = np.radians(direccion_grados)
    return velocidad * np.sin(r), velocidad * np.cos(r)


def vecinos_compactos(station, target, C, WD, WS, V):
    """The 6 "compact" neighbor features, for every hour.

    C, WD, WS : target pollutant / wind direction / wind speed at every station
    V         : target pollutant at the neighbor stations kept (enough coverage)

    1. red_media  : mean of the pollutant over the neighbors with data that hour
                    (missing stations are ignored: DataFrame.mean skips NaN).
    2. red_std    : its spread across stations. Low = uniform regional situation;
                    high = local plumes.
    3. barlovento : the pollutant UPWIND of the station. Each neighbor i gets a weight
                       w_i = max(0, cos(wind - bearing_i))^2 / distance_i
                    where bearing_i is the compass direction from the station to i, and
                    "wind" is the direction the wind comes FROM, averaged (as components)
                    between neighbor i and the main station: a rough approximation of the
                    air's path between them. If i has no wind data, the main station's wind
                    is used. w_i = 1/distance when the wind blows straight from i, falls as
                    the angle grows and is 0 at 90 degrees or more (crosswind or downwind).
                    Upwind value = sum(w_i * value_i) / sum(w_i), over neighbors with data;
                    empty if sum(w_i) < PESO_MINIMO_BARLOVENTO.
    4. barlovento_menos_propio : upwind value minus the station's own value now.
                    Positive = more polluted air upwind, so the value will tend to rise.
    5-6. viento_red_u / viento_red_v : the network's average wind (east / north components,
                    weighted by speed) over all other stations: the regional flow.
    Column names carry " @ " so they are treated as neighbor information (they don't count
    for the 10% rule and get no missing indicators).
    """
    propio = C[station]
    u_st, v_st = componentes(WD[station])
    num = pd.Series(0.0, index=C.index)
    den = pd.Series(0.0, index=C.index)
    for s in V.columns:
        # Wind between neighbor s and the station: average of their unit vectors.
        # .fillna(WD[station]) -> if s has no wind that hour, use the station's own wind.
        u_s, v_s = componentes(WD[s].fillna(WD[station]))
        u, v = u_s + u_st, v_s + v_st
        viento = np.degrees(np.arctan2(u, v))
        b = np.radians(rumbo(station, s))
        # .clip(lower=0) replaces negatives with 0 (crosswind/downwind stations weigh 0).
        w = np.cos(np.radians(viento) - b).clip(lower=0) ** 2 / distancia_km(station, s)
        ok = V[s].notna() & w.notna()
        # .where(ok, 0) keeps values where ok is True and puts 0 elsewhere.
        num += (V[s].fillna(0) * w).where(ok, 0)
        den += w.where(ok, 0)
    barlovento = (num / den).where(den > PESO_MINIMO_BARLOVENTO)

    # Network average wind, weighted by speed, over all stations except the main one.
    u_red, v_red = componentes(WD.drop(columns=station), WS.drop(columns=station))
    return pd.DataFrame({
        f"{target} @ red_media": V.mean(axis=1),
        f"{target} @ red_std": V.std(axis=1),
        f"{target} @ barlovento": barlovento,
        f"{target} @ barlovento_menos_propio": barlovento - propio,
        f"{target} @ viento_red_u": u_red.mean(axis=1),
        f"{target} @ viento_red_v": v_red.mean(axis=1),
    })


def vecinos_proyectados(station, target, WD, WS, V):
    """One column per neighbor i: pollutant_i x [(wind_station - wind_i) . r_i].

    Conventions (the sign of a dot product depends on them):
      * wind vector = where the air MOVES TO, scaled by speed. WDR says where the wind
        comes FROM, so the velocity points the opposite way:
            east  u = -speed * sin(WDR)        north  v = -speed * cos(WDR)
      * r_i = unit vector from the main station toward station i:
            (sin(bearing_i), cos(bearing_i)) in (east, north) components.
      * a . b (dot product) = a_east * b_east + a_north * b_north: the part of a that
        points along b.
    (wind_station - wind_i) . r_i is the relative velocity of the two air parcels along
    the line joining the stations: positive = they approach each other (convergence, e.g.
    air at i moving toward the station), negative = they separate (divergence).
    If the wind or the pollutant is missing at either station, the feature is missing
    (NaN): it then gets filled with 0 and its indicator column says so. We don't fall
    back to the main station's wind, because then the difference would always be 0.
    """
    u_st, v_st = componentes(WD[station], WS[station])
    u_st, v_st = -u_st, -v_st              # "from" components -> velocity components
    cols = {}
    for s in V.columns:
        u_i, v_i = componentes(WD[s], WS[s])
        u_i, v_i = -u_i, -v_i
        b = np.radians(rumbo(station, s))
        convergencia = (u_st - u_i) * np.sin(b) + (v_st - v_i) * np.cos(b)
        cols[f"{target} @ {s} proy"] = V[s] * convergencia
    return pd.DataFrame(cols)


def vecinos_flujo(station, target, C, WD, WS, V):
    """Pollutant budget of the station, inspired by divergence: in, out and net flux.

    The flux of a pollutant is concentration x wind velocity (how much of it the air
    carries per unit time). For every neighbor i, with r_i = unit vector from the station
    toward i and velocity vectors (where the air MOVES TO, scaled by speed):
      inflow_i  = value_i       * max(0, -wind_i . r_i)
                  the air at i moving TOWARD the station brings value_i with it
                  (-r_i points from i to the station)
      outflow_i = value_station * max(0,  wind_station . r_i)
                  the station's air moving toward i takes value_station away
    Each neighbor is weighted by 1/distance (closer neighbors describe the station's
    immediate surroundings better), and the weighted average is taken over the
    neighbors with data that hour (weights renormalized, so a missing station doesn't
    pull the average down):
      flujo_entrada = sum(w_i * inflow_i)  / sum(w_i)
      flujo_salida  = sum(w_i * outflow_i) / sum(w_i)
      flujo_neto    = flujo_entrada - flujo_salida   (> 0: accumulating; < 0: ventilated)
    flujo_neto is a discrete version of -div(value * velocity) at the station.
    """
    u_st, v_st = componentes(WD[station], WS[station])
    u_st, v_st = -u_st, -v_st                  # "from" components -> velocity components
    num_in = pd.Series(0.0, index=C.index)
    num_out = pd.Series(0.0, index=C.index)
    den = pd.Series(0.0, index=C.index)
    for s in V.columns:
        u_i, v_i = componentes(WD[s], WS[s])
        u_i, v_i = -u_i, -v_i
        b = np.radians(rumbo(station, s))
        rx, ry = np.sin(b), np.cos(b)          # r_i in (east, north) components
        entrada = V[s] * (-(u_i * rx + v_i * ry)).clip(lower=0)
        salida = C[station] * (u_st * rx + v_st * ry).clip(lower=0)
        w = 1.0 / distancia_km(station, s)
        ok = entrada.notna()                   # neighbor's value and wind available
        num_in += (entrada * w).where(ok, 0)
        num_out += (salida * w).where(ok, 0)
        den += pd.Series(w, index=C.index).where(ok, 0)
    entrada = (num_in / den).where(den > 0)
    # Outflow needs the station's own value and wind; NaN there propagates through salida.
    salida = (num_out / den).where(den > 0)
    return pd.DataFrame({
        f"{target} @ flujo_entrada": entrada,
        f"{target} @ flujo_salida": salida,
        f"{target} @ flujo_neto": entrada - salida,
    })


def viento_seno_coseno(df):
    """Replaces wind direction in degrees by two columns: its sine and cosine.

    np.deg2rad converts degrees to radians (numpy's sin/cos expect radians).
    0 deg (from the North) -> (sin, cos) = (0, 1);  90 deg (East) -> (1, 0);
    359 deg -> (-0.02, 1.00), almost the same as 0 deg, as it should be.
    A missing direction (NaN) gives NaN in both columns, so it's still detected as missing.
    """
    df = df.copy()
    rad = np.deg2rad(df[WIND_DIR])
    # df.columns.get_loc(name) = position of a column; df.insert(position, name, values)
    # puts each new column there, so the wind columns stay where the old one was.
    pos = df.columns.get_loc(WIND_DIR)
    df.insert(pos, "WDR_sin", np.sin(rad))
    df.insert(pos + 1, "WDR_cos", np.cos(rad))
    return df.drop(columns=WIND_DIR)


# =====================================================================================
# 2. STANDARDIZE + MISSING INDICATORS + FILL WITH 0 + TIME FEATURES
# =====================================================================================
def estandarizar(train, *otros):
    """Standardizes train and any other periods with the TRAIN mean/std.

    Returns (standardized train, [standardized other periods...], mean, std).
    DataFrame.mean() / .std() work column by column and SKIP NaN by default,
    so missing values don't distort the statistics.
    """
    mean = train.mean()
    std = train.std()
    # Safety: a column that never changes (std = 0) or has no data (std = NaN) would
    # cause a division by zero; dividing by 1 leaves it centered but unscaled.
    std = std.replace(0, 1).fillna(1)
    # (df - mean) / std is applied column by column automatically: pandas aligns the
    # Series `mean` and `std` with the DataFrame's columns by name.
    return (train - mean) / std, [(o - mean) / std for o in otros], mean, std


def indicadores_faltantes(z):
    """One '<variable>_faltante' column per MEASURED variable (1.0 = was missing).

    z.isna() -> True/False table; .astype("float32") -> 1.0/0.0 (the model needs numbers);
    .add_suffix("_faltante") renames every column, e.g. "O3 (ppb)" -> "O3 (ppb)_faltante".
    Wind sine and cosine are always missing together (they come from the same
    measurement), so we keep ONE indicator for wind instead of two identical columns.
    """
    ind = z.isna().astype("float32").add_suffix("_faltante")
    ind = ind.drop(columns="WDR_cos_faltante")
    return ind.rename(columns={"WDR_sin_faltante": "WDR_faltante"})


def variables_de_tiempo(index, features=TIME_FEATURES):
    """Hour of day, day of week and day of year, each as a (sine, cosine) pair.
    Only the cycles listed in `features` are included (see TIME_FEATURES).

    A DatetimeIndex knows the calendar of every row:
      index.hour         -> 0..23
      index.day_of_week  -> 0 (Monday) .. 6 (Sunday)
      index.day_of_year  -> 1..365 (366 in leap years)
    These are never missing, so they need no indicator, and they already live in [-1, 1],
    so they're left unstandardized.
    """
    def ciclo(valores, periodo):
        ang = 2 * np.pi * np.asarray(valores, dtype="float64") / periodo
        return np.sin(ang), np.cos(ang)

    # (values, period) of each available cycle.
    # day_of_year - 1 -> 0..365, so January 1 sits exactly at angle 0.
    # 365.25 = average year length, so leap years don't shift the cycle.
    ciclos = {"hora": (index.hour, 24),
              "dia_semana": (index.day_of_week, 7),
              "dia_anio": (index.day_of_year - 1, 365.25)}
    cols = {}
    for nombre in features:
        valores, periodo = ciclos[nombre]
        cols[f"{nombre}_sin"], cols[f"{nombre}_cos"] = ciclo(valores, periodo)
    # pd.DataFrame(dict, index=...) builds the table with the same row labels (hours).
    # If the dict is empty (no time features), we still get an empty table with that index.
    return pd.DataFrame(cols, index=index, dtype="float32")


def armar_entradas(z, time_features=TIME_FEATURES):
    """Everything the model sees, side by side (pd.concat(..., axis=1) = more columns):

        [standardized variables, NaN -> 0] + [missing indicators] + [time features]

    Order matters: the indicators must be computed BEFORE filling with 0, otherwise
    there would be no NaN left to detect. Returns the table and the indicator names.
    """
    ind = indicadores_faltantes(z)
    X = pd.concat([z.fillna(0.0), ind, variables_de_tiempo(z.index, time_features)], axis=1)
    return X, list(ind.columns)


# =====================================================================================
# 3. BUILD THE SEQUENCES
# =====================================================================================
def construir_secuencias(z_original, X, ind_cols, target, lookback=LOOKBACK,
                         horizon=HORIZON, max_missing=MAX_MISSING, masked=MASKED_LOSS):
    # ind_cols: indicator columns used for the 10% rule. preparar() passes only the MAIN
    # station's indicators: neighbor stations may be missing (filled + flagged) without
    # discarding the sequence; otherwise their long outages would discard most sequences.
    """Cuts the series into (input, target) pairs and keeps only the valid ones.

    For a window that starts at hour i, with H = horizon:
        input  = all columns at hours  i     ... i+lookback-1
        target = the target at hours   i+H   ... i+lookback-1+H
    i.e. every input hour is paired with the value H hours later. With H = 1 this is
    "each hour predicts the next". The LAST step is the real forecast: after seeing the
    whole window, the value H hours after its last hour.

    z_original : standardized data WITH NaN (to know which target values are real)
    X          : what the model sees (filled data + indicators + time features)
    ind_cols   : names of the indicator columns in X (to count filled values)
    """
    n_hours = len(X)
    # Number of possible windows: the last target hour (i + lookback - 1 + horizon)
    # must exist, i.e. i + lookback - 1 + horizon <= n_hours - 1.
    n = n_hours - lookback - horizon + 1
    if n <= 0:
        raise ValueError("Not enough hours for even one sequence.")

    # ---- Input windows ----
    # sliding_window_view(array, window_shape=L, axis=0) on a (hours, columns) array gives
    # shape (hours-L+1, columns, L): one window per starting hour, with the window
    # dimension added at the END. We keep the first n windows and move the axes to the
    # usual (sequences, time steps, columns) with .transpose(0, 2, 1).
    X_arr = X.to_numpy(dtype="float32")
    X_seq = sliding_window_view(X_arr, lookback, axis=0)[:n].transpose(0, 2, 1)

    # ---- Fraction of filled values in each input window ----
    # Computed from the indicator columns (one per measured variable, wind counted once).
    # .mean(axis=(1, 2)) averages over the indicator columns AND the time steps: for each
    # window, the fraction of its measured values that were filled.
    M_arr = X[ind_cols].to_numpy()
    frac_missing = sliding_window_view(M_arr, lookback, axis=0)[:n].mean(axis=(1, 2))

    # ---- Target windows (shifted `horizon` hours ahead) ----
    # The target window of input window i is the window starting at i + horizon, so we
    # take windows horizon ... horizon + n - 1.
    y = z_original[target].to_numpy(dtype="float32")
    y_seq = sliding_window_view(y, lookback)[horizon:horizon + n]
    # Which targets are real:
    #   all_real  -> np.isnan(...).any(axis=1) is True if ANY target in the window is
    #                missing, so ~ of it = "all 24 targets are real"
    #   last_real -> only the last target (the actual forecast, column -1) is real
    all_real = ~np.isnan(y_seq).any(axis=1)
    last_real = ~np.isnan(y_seq[:, -1])
    target_real = last_real if masked else all_real
    input_ok = frac_missing <= max_missing

    # ---- Keep only the valid windows ----
    keep = input_ok & target_real

    # Timestamp of the LAST target of each window (the hour being forecast):
    # i + lookback - 1 + horizon, for i = 0 ... n-1.
    first = lookback - 1 + horizon
    times = X.index[first:first + n]

    resumen = {
        "posibles": int(n),
        "descartadas_objetivo_faltante": int((~target_real).sum()),
        "descartadas_>10%_faltante": int((target_real & (frac_missing > max_missing)).sum()),
        "conservadas": int(keep.sum()),
        "con_algun_relleno": int((keep & (frac_missing > 0)).sum()),
        # Only non-zero with the masked loss: kept sequences with some NaN targets inside.
        "con_objetivos_faltantes_dentro": int((keep & ~all_real).sum()),
    }
    # [keep] with a boolean array selects the windows where keep is True.
    # y_seq[..., None] adds a last axis of size 1: (sequences, time steps, 1), the shape
    # the model's output will have (one predicted value per time step).
    # .copy(): sliding_window_view returns a read-only VIEW of y; selecting with [keep]
    # already copies, but being explicit avoids surprises if someone later modifies y.
    return X_seq[keep], y_seq[keep][..., None].copy(), times[keep], resumen


# =====================================================================================
# 4. EVERYTHING TOGETHER
# =====================================================================================
PARTES = ("train", "val", "test")


def preparar(station=STATION, target=TARGET, horizon=HORIZON, lookback=LOOKBACK,
             max_missing=MAX_MISSING, val_start=VAL_START, test_start=TEST_START,
             time_features=TIME_FEATURES, modo_vecinos=MODO_VECINOS, masked=MASKED_LOSS):
    """Runs the whole pipeline. Returns a dictionary with numpy arrays and info.
    For each period p in ("train", "val", "test"):

        X_p, y_p, t_p     : inputs, targets and target timestamps
        resumen_p         : how many sequences were kept / discarded and why
    Plus:
        columns                 : names of the input columns (in order)
        target_mean, target_std : to convert predictions back to real units
        target, horizon         : what was predicted and how far ahead
        vecinos, excluidas      : neighbor stations used / left out for low coverage
        modo_vecinos            : "ninguno", "crudos", "compactos", "proyectados" or "flujo"
        masked                  : whether y may contain NaN (masked loss)
    """
    df = viento_seno_coseno(cargar_estacion(station, features_para(target)))
    vecinos, excluidas = [], []
    if modo_vecinos != "ninguno":
        C, WD, WS = cargar_red(target)
        V, excluidas = vecinos_con_cobertura(C, station, val_start)
        vecinos = list(V.columns)
        if modo_vecinos == "crudos":
            # "NORTE" -> "O3 (ppb) @ NORTE", so names stay unique and mark neighbor data.
            extra = V.set_axis([f"{target} @ {c}" for c in V.columns], axis=1)
        elif modo_vecinos == "compactos":
            extra = vecinos_compactos(station, target, C, WD, WS, V)
        elif modo_vecinos == "proyectados":
            extra = vecinos_proyectados(station, target, WD, WS, V)
        elif modo_vecinos == "flujo":
            extra = vecinos_flujo(station, target, C, WD, WS, V)
        else:
            raise ValueError(f"Unknown MODO_VECINOS: {modo_vecinos!r}")
        # df.join(extra) adds the columns, matching rows by their index (the hour).
        df = df.join(extra)
    una_hora = pd.Timedelta(hours=1)
    # Slicing a DatetimeIndex with dates: df.loc[a:b] = from a to b, BOTH included.
    # So each period ends one hour before the next one starts (no overlap).
    periodos = {
        "train": df.loc[:pd.Timestamp(val_start) - una_hora],
        "val": df.loc[val_start:pd.Timestamp(test_start) - una_hora],
        "test": df.loc[test_start:],
    }
    z_train, (z_val, z_test), mean, std = estandarizar(periodos["train"],
                                                       periodos["val"], periodos["test"])
    z = {"train": z_train, "val": z_val, "test": z_test}

    datos = {"target_mean": float(mean[target]), "target_std": float(std[target]),
             "target": target, "horizon": horizon, "vecinos": vecinos, "excluidas": excluidas,
             "modo_vecinos": modo_vecinos, "masked": masked}
    for p in PARTES:
        X_df, ind_cols = armar_entradas(z[p], time_features)
        # Only the main station's indicators count for the 10% rule (" @ " marks neighbors).
        ind_propios = [c for c in ind_cols if " @ " not in c]
        if modo_vecinos in ("compactos", "flujo"):
            # These summary features combine many stations, so their indicator columns
            # are nearly all zeros: dropped.
            X_df = X_df.drop(columns=[c for c in ind_cols if " @ " in c])
        X, y, t, r = construir_secuencias(z[p], X_df, ind_propios, target, lookback,
                                          horizon, max_missing, masked)
        datos.update({f"X_{p}": X, f"y_{p}": y, f"t_{p}": t, f"resumen_{p}": r})
        datos["columns"] = list(X_df.columns)
    return datos


# Running this file directly prints a summary (useful to check the data before training).
if __name__ == "__main__":
    datos = preparar()
    print(f"Station: {STATION}   Target: {TARGET}   Horizon: {HORIZON} h   "
          f"Lookback: {LOOKBACK} h   Max missing per input sequence: {MAX_MISSING:.0%}   "
          f"Masked loss: {MASKED_LOSS}")
    print(f"Input columns ({len(datos['columns'])}):", datos["columns"])
    print(f"Neighbor mode: {MODO_VECINOS}   "
          f"stations used ({len(datos['vecinos'])}): {datos['vecinos']}")
    print(f"Excluded for low training coverage: {datos['excluidas']}")
    for parte in PARTES:
        r = datos[f"resumen_{parte}"]
        print(f"\n{parte.upper()}  (X: {datos['X_' + parte].shape}, y: {datos['y_' + parte].shape})")
        for k, v in r.items():
            print(f"  {k:32s} {v:6d}  ({v / r['posibles']:.1%})")
    print(f"\nTo convert predictions back to real units: value = z * {datos['target_std']:.2f} "
          f"+ {datos['target_mean']:.2f}")
