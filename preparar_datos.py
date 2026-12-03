"""
Build train/validation/test sequences for the LSTM from the SIMA database.

Pipeline: load one station (+ optional neighbor-station features) -> encode wind
direction as sin/cos -> split by date (train 2020-2022, validation 2023, test 2024)
-> standardize with training statistics -> add missing-value indicators and fill gaps
with 0 -> add cyclic time features -> cut 24-hour sequences.

A sequence is kept if at most MAX_MISSING of the station's own inputs are filled and
its target is real. With MASKED_LOSS, missing targets inside a sequence are kept as NaN
and excluded from the loss, so the model never trains on imputed values.

Neighbor modes (MODO_VECINOS): "ninguno", "crudos", "compactos", "proyectados", "flujo".

Usage:
    from preparar_datos import preparar
    datos = preparar(target="O3 (ppb)", horizon=3, modo_vecinos="compactos")
Run directly to print a summary of the sequences.
"""

import os

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# =====================================================================================
# SETTINGS
# =====================================================================================
BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "Base de datos", "SIMA_2020_2024_largo.csv")

# Station to forecast.
STATION = "CENTRO"
# Variable to forecast: "O3 (ppb)", "PM10 (ug/m3)" or "PM2.5 (ug/m3)".
TARGET = "PM10 (ug/m3)"
# Hours ahead (1 = next hour).
HORIZON = 1

# Extra pollutant inputs for each target.
EXTRA_POR_OBJETIVO = {
    "O3 (ppb)": [],
    "PM10 (ug/m3)": ["PM2.5 (ug/m3)", "NO2 (ppb)", "CO (ppm)"],
    "PM2.5 (ug/m3)": ["PM10 (ug/m3)", "NO2 (ppb)", "CO (ppm)"],
}
# Weather inputs (rain is excluded: always 0 at CENTRO in 2020-2023).
METEO = ["PRS (mmHg)", "RH (%)", "SR (kW/m2)", "TOUT (ºC)", "WSR (km/h)", "WDR (azimutal)"]
WIND_DIR = "WDR (azimutal)"    # this one is replaced by its sine and cosine

LOOKBACK = 24                  # hours in each input sequence (a full daily cycle)
MAX_MISSING = 0.10             # max fraction of filled values allowed in an input sequence
MASKED_LOSS = True             # keep sequences with some missing targets (see docstring)
VAL_START = "2023-01-01"       # validation period starts here (train = everything before)
TEST_START = "2024-01-01"      # test period starts here (validation = until the day before)
# Cyclic calendar features, each encoded as (sin, cos).
TIME_FEATURES = ("hora", "dia_semana", "dia_anio")


# ---- Other stations as inputs ----------------------------------------------------------
# How neighbor stations are used: "ninguno", "crudos", "compactos", "proyectados" or
# "flujo".
MODO_VECINOS = "compactos"
# A neighbor is used only if it has data for at least this fraction of the training hours.
COBERTURA_MINIMA_VECINOS = 0.50
# Below this total upwind weight, the upwind value is left empty.
PESO_MINIMO_BARLOVENTO = 0.02

# Station coordinates (latitude, longitude).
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
    """Returns a DataFrame for one station: rows = hours (DatetimeIndex), columns =
    features."""
    d = pd.read_csv(CSV, usecols=["Estacion", "Fecha y hora"] + features,
                    parse_dates=["Fecha y hora"])
    df = d[d["Estacion"] == station].set_index("Fecha y hora")[features]
    return df.sort_index().asfreq("h")


def cargar_red(target):
    """Target pollutant, wind direction and wind speed at every station (wide tables)."""
    cols = [target, "WDR (azimutal)", "WSR (km/h)"]
    d = pd.read_csv(CSV, usecols=["Estacion", "Fecha y hora"] + cols,
                    parse_dates=["Fecha y hora"])
    def ancha(v):
        return d.pivot(index="Fecha y hora", columns="Estacion", values=v).sort_index().asfreq("h")
    return ancha(target), ancha("WDR (azimutal)"), ancha("WSR (km/h)")


def vecinos_con_cobertura(C, station, val_start=VAL_START, cobertura=COBERTURA_MINIMA_VECINOS):
    """Other stations with enough training data."""
    V = C.drop(columns=station)
    cov = V.loc[:pd.Timestamp(val_start) - pd.Timedelta(hours=1)].notna().mean()
    excluidas = sorted(cov[cov < cobertura].index)
    return V.drop(columns=excluidas), excluidas


def rumbo(desde, hacia):
    """Compass bearing (degrees from North, clockwise) from one station to another."""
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
    """Wind as (east, north) components of the direction it comes FROM."""
    r = np.radians(direccion_grados)
    return velocidad * np.sin(r), velocidad * np.cos(r)


def vecinos_compactos(station, target, C, WD, WS, V):
    """Six compact neighbor features: network mean and spread, upwind value (weighted by
    wind direction and 1/distance), upwind minus own value, and the network's mean wind."""
    propio = C[station]
    u_st, v_st = componentes(WD[station])
    num = pd.Series(0.0, index=C.index)
    den = pd.Series(0.0, index=C.index)
    for s in V.columns:
        u_s, v_s = componentes(WD[s].fillna(WD[station]))
        u, v = u_s + u_st, v_s + v_st
        viento = np.degrees(np.arctan2(u, v))
        b = np.radians(rumbo(station, s))
        w = np.cos(np.radians(viento) - b).clip(lower=0) ** 2 / distancia_km(station, s)
        ok = V[s].notna() & w.notna()
        num += (V[s].fillna(0) * w).where(ok, 0)
        den += w.where(ok, 0)
    barlovento = (num / den).where(den > PESO_MINIMO_BARLOVENTO)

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
    """One column per neighbor: its value times the convergence of the wind along the line
    joining it to the station."""
    u_st, v_st = componentes(WD[station], WS[station])
    u_st, v_st = -u_st, -v_st
    cols = {}
    for s in V.columns:
        u_i, v_i = componentes(WD[s], WS[s])
        u_i, v_i = -u_i, -v_i
        b = np.radians(rumbo(station, s))
        convergencia = (u_st - u_i) * np.sin(b) + (v_st - v_i) * np.cos(b)
        cols[f"{target} @ {s} proy"] = V[s] * convergencia
    return pd.DataFrame(cols)


def vecinos_flujo(station, target, C, WD, WS, V):
    """Pollutant budget of the station: inflow from neighbors, outflow, and net flux (a
    discrete -div(c*v))."""
    u_st, v_st = componentes(WD[station], WS[station])
    u_st, v_st = -u_st, -v_st
    num_in = pd.Series(0.0, index=C.index)
    num_out = pd.Series(0.0, index=C.index)
    den = pd.Series(0.0, index=C.index)
    for s in V.columns:
        u_i, v_i = componentes(WD[s], WS[s])
        u_i, v_i = -u_i, -v_i
        b = np.radians(rumbo(station, s))
        rx, ry = np.sin(b), np.cos(b)
        entrada = V[s] * (-(u_i * rx + v_i * ry)).clip(lower=0)
        salida = C[station] * (u_st * rx + v_st * ry).clip(lower=0)
        w = 1.0 / distancia_km(station, s)
        ok = entrada.notna()
        num_in += (entrada * w).where(ok, 0)
        num_out += (salida * w).where(ok, 0)
        den += pd.Series(w, index=C.index).where(ok, 0)
    entrada = (num_in / den).where(den > 0)
    salida = (num_out / den).where(den > 0)
    return pd.DataFrame({
        f"{target} @ flujo_entrada": entrada,
        f"{target} @ flujo_salida": salida,
        f"{target} @ flujo_neto": entrada - salida,
    })


def viento_seno_coseno(df):
    """Replaces wind direction in degrees by two columns: its sine and cosine."""
    df = df.copy()
    rad = np.deg2rad(df[WIND_DIR])
    pos = df.columns.get_loc(WIND_DIR)
    df.insert(pos, "WDR_sin", np.sin(rad))
    df.insert(pos + 1, "WDR_cos", np.cos(rad))
    return df.drop(columns=WIND_DIR)


# =====================================================================================
# 2. STANDARDIZE + MISSING INDICATORS + FILL WITH 0 + TIME FEATURES
# =====================================================================================
def estandarizar(train, *otros):
    """Standardizes train and any other periods with the TRAIN mean/std."""
    mean = train.mean()
    std = train.std()
    std = std.replace(0, 1).fillna(1)
    return (train - mean) / std, [(o - mean) / std for o in otros], mean, std


def indicadores_faltantes(z):
    """One '<variable>_faltante' column per MEASURED variable (1.0 = was missing)."""
    ind = z.isna().astype("float32").add_suffix("_faltante")
    ind = ind.drop(columns="WDR_cos_faltante")
    return ind.rename(columns={"WDR_sin_faltante": "WDR_faltante"})


def variables_de_tiempo(index, features=TIME_FEATURES):
    """Hour of day, day of week and day of year, each as a (sine, cosine) pair."""
    def ciclo(valores, periodo):
        ang = 2 * np.pi * np.asarray(valores, dtype="float64") / periodo
        return np.sin(ang), np.cos(ang)

    ciclos = {"hora": (index.hour, 24),
              "dia_semana": (index.day_of_week, 7),
              "dia_anio": (index.day_of_year - 1, 365.25)}
    cols = {}
    for nombre in features:
        valores, periodo = ciclos[nombre]
        cols[f"{nombre}_sin"], cols[f"{nombre}_cos"] = ciclo(valores, periodo)
    return pd.DataFrame(cols, index=index, dtype="float32")


def armar_entradas(z, time_features=TIME_FEATURES):
    """Model inputs: filled standardized variables + missing indicators + time features."""
    ind = indicadores_faltantes(z)
    X = pd.concat([z.fillna(0.0), ind, variables_de_tiempo(z.index, time_features)], axis=1)
    return X, list(ind.columns)


# =====================================================================================
# 3. BUILD THE SEQUENCES
# =====================================================================================
def construir_secuencias(z_original, X, ind_cols, target, lookback=LOOKBACK,
                         horizon=HORIZON, max_missing=MAX_MISSING, masked=MASKED_LOSS):
    """Cuts the series into (input, target) pairs and keeps only the valid ones."""
    n_hours = len(X)
    n = n_hours - lookback - horizon + 1
    if n <= 0:
        raise ValueError("Not enough hours for even one sequence.")

    # ---- Input windows ----
    X_arr = X.to_numpy(dtype="float32")
    X_seq = sliding_window_view(X_arr, lookback, axis=0)[:n].transpose(0, 2, 1)

    # ---- Fraction of filled values in each input window ----
    M_arr = X[ind_cols].to_numpy()
    frac_missing = sliding_window_view(M_arr, lookback, axis=0)[:n].mean(axis=(1, 2))

    # ---- Target windows (shifted `horizon` hours ahead) ----
    y = z_original[target].to_numpy(dtype="float32")
    y_seq = sliding_window_view(y, lookback)[horizon:horizon + n]
    all_real = ~np.isnan(y_seq).any(axis=1)
    last_real = ~np.isnan(y_seq[:, -1])
    target_real = last_real if masked else all_real
    input_ok = frac_missing <= max_missing

    # ---- Keep only the valid windows ----
    keep = input_ok & target_real

    first = lookback - 1 + horizon
    times = X.index[first:first + n]

    resumen = {
        "posibles": int(n),
        "descartadas_objetivo_faltante": int((~target_real).sum()),
        "descartadas_>10%_faltante": int((target_real & (frac_missing > max_missing)).sum()),
        "conservadas": int(keep.sum()),
        "con_algun_relleno": int((keep & (frac_missing > 0)).sum()),
        "con_objetivos_faltantes_dentro": int((keep & ~all_real).sum()),
    }
    return X_seq[keep], y_seq[keep][..., None].copy(), times[keep], resumen


# =====================================================================================
# 4. EVERYTHING TOGETHER
# =====================================================================================
PARTES = ("train", "val", "test")


def preparar(station=STATION, target=TARGET, horizon=HORIZON, lookback=LOOKBACK,
             max_missing=MAX_MISSING, val_start=VAL_START, test_start=TEST_START,
             time_features=TIME_FEATURES, modo_vecinos=MODO_VECINOS, masked=MASKED_LOSS):
    """Run the whole pipeline; return a dict with the sequences of each period and metadata."""
    df = viento_seno_coseno(cargar_estacion(station, features_para(target)))
    vecinos, excluidas = [], []
    if modo_vecinos != "ninguno":
        C, WD, WS = cargar_red(target)
        V, excluidas = vecinos_con_cobertura(C, station, val_start)
        vecinos = list(V.columns)
        if modo_vecinos == "crudos":
            extra = V.set_axis([f"{target} @ {c}" for c in V.columns], axis=1)
        elif modo_vecinos == "compactos":
            extra = vecinos_compactos(station, target, C, WD, WS, V)
        elif modo_vecinos == "proyectados":
            extra = vecinos_proyectados(station, target, WD, WS, V)
        elif modo_vecinos == "flujo":
            extra = vecinos_flujo(station, target, C, WD, WS, V)
        else:
            raise ValueError(f"Unknown MODO_VECINOS: {modo_vecinos!r}")
        df = df.join(extra)
    una_hora = pd.Timedelta(hours=1)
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
        ind_propios = [c for c in ind_cols if " @ " not in c]
        if modo_vecinos in ("compactos", "flujo"):
            X_df = X_df.drop(columns=[c for c in ind_cols if " @ " in c])
        X, y, t, r = construir_secuencias(z[p], X_df, ind_propios, target, lookback,
                                          horizon, max_missing, masked)
        datos.update({f"X_{p}": X, f"y_{p}": y, f"t_{p}": t, f"resumen_{p}": r})
        datos["columns"] = list(X_df.columns)
    return datos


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
