"""
=====================================================================================
 baselines.py  -  Reference models: how good does a forecast have to be to be "good"?
=====================================================================================

WHAT IT DOES
    For each forecast horizon in HORIZONS, evaluates simple reference models on EXACTLY
    the same 2024 test hours the LSTM is graded on (the last step of each sequence built
    by preparar_datos.py), and prints a table:

      1. Persistence             -> "it will be the same as now"
      2. Same hour yesterday     -> "it will be like 24 h before the target hour"
      3. Typical value           -> the average for that month and hour of the day
      4. Linear regression       -> a straight-line model on the SAME 24 h x all-columns
                                    input the LSTM gets (the decisive comparison)

    Then you run con.py with the same TARGET and HORIZON and put the LSTM in the table.

HOW TO READ THE TABLE
    * RMSE  : root mean squared error (punishes big misses more).
    * MAE   : mean absolute error (the typical miss, in real units).
    * Skill : 1 - RMSE_model / RMSE_persistence. 0% = no better than persistence;
              30% = 30% less error. Negative = worse than persistence.
    * RMSE on peaks : error only on the hours with the highest real values (top 10% of
              the test year). These are the hours that matter for health alerts, and
              smooth models tend to underestimate them.
    The LSTM is worth its complexity only if it clearly beats the LINEAR REGRESSION,
    which sees exactly the same information but can only combine it in straight lines.

HOW TO RUN (inside your virtual environment, from the ML folder)
    python baselines.py
"""

import numpy as np
import pandas as pd

import preparar_datos as P

# =====================================================================================
# SETTINGS
# =====================================================================================
TARGET = P.TARGET            # same target as preparar_datos.py ("O3 (ppb)" by default)
HORIZONS = [1, 12]           # forecast horizons to evaluate, in hours
PEAK_QUANTILE = 0.90         # "peak" hours = real value above this quantile of the test year
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 1e4, 1e5]   # candidate regularization strengths (see below)


# =====================================================================================
# 1. METRICS
# =====================================================================================
def metricas(pred, real, peak_mask, pers_rmse=None):
    """RMSE, MAE, skill vs persistence and RMSE on peak hours, all in real units."""
    err = pred - real
    rmse = float(np.sqrt(np.mean(err ** 2)))
    out = {
        "RMSE": rmse,
        "MAE": float(np.mean(np.abs(err))),
        # peak_mask is a True/False array; err[peak_mask] keeps only the peak hours.
        "RMSE on peaks": float(np.sqrt(np.mean(err[peak_mask] ** 2))),
    }
    out["Skill vs persistence"] = np.nan if pers_rmse is None else 1 - rmse / pers_rmse
    return out


# =====================================================================================
# 2. LINEAR REGRESSION (ridge), written with numpy only
# =====================================================================================
def aplanar(X):
    """(sequences, 24 steps, columns) -> (sequences, 24*columns) + a column of ones.

    A linear model needs one flat row of numbers per example, so the 24 x columns window
    is unrolled into one long row: X.reshape(len(X), -1) keeps the first dimension and
    merges the rest (-1 = "whatever size makes it fit").
    np.c_[A, b] glues columns side by side; the column of ones lets the model learn an
    intercept (a constant term), like the "b" in y = a*x + b.
    """
    return np.c_[X.reshape(len(X), -1), np.ones(len(X))]


def ajustar_ridge(X, y, alpha):
    """Least-squares fit with a penalty on big weights ("ridge regression").

    Plain least squares finds weights w minimizing sum((A w - y)^2). With 24 x 21 = 504
    highly correlated inputs that can give huge, unstable weights, so ridge adds
    alpha * sum(w^2) to the quantity being minimized. The solution has a closed form:
        w = (A^T A + alpha * I)^-1  A^T y
    np.linalg.solve(M, v) solves M w = v, which is faster and more accurate than
    computing the inverse explicitly. The intercept (last weight) is not penalized.
    """
    A = aplanar(X)
    penal = alpha * np.eye(A.shape[1])
    penal[-1, -1] = 0.0
    return np.linalg.solve(A.T @ A + penal, A.T @ y)


def predecir_ridge(X, w):
    return aplanar(X) @ w        # @ = matrix multiplication


def regresion_lineal(d):
    """Ridge regression on the same input as the LSTM, trained like the LSTM's final model.

    d : the dictionary returned by preparar_datos.preparar()
    Returns (2024 test predictions of the last step in real units, chosen alpha).
      Step a: choose alpha on VALIDATION (fit on 2020-2022, score on 2023).
      Step b: refit on 2020-2023 with that alpha (same as the LSTM's final retraining),
              then predict 2024 once.
    The targets used are the LAST step of each sequence, which is always a real value
    (also with the masked loss).
    """
    y_tr, y_va = d["y_train"][:, -1, 0], d["y_val"][:, -1, 0]
    errores_val = {}
    for alpha in RIDGE_ALPHAS:
        w = ajustar_ridge(d["X_train"], y_tr, alpha)
        errores_val[alpha] = np.sqrt(np.mean((predecir_ridge(d["X_val"], w) - y_va) ** 2))
    # min(dict, key=dict.get) -> the key with the smallest value
    best_alpha = min(errores_val, key=errores_val.get)
    w = ajustar_ridge(np.concatenate([d["X_train"], d["X_val"]]),
                      np.concatenate([y_tr, y_va]), best_alpha)
    pred = predecir_ridge(d["X_test"], w) * d["target_std"] + d["target_mean"]
    return pred, best_alpha


# =====================================================================================
# 3. EVALUATE ONE HORIZON
# =====================================================================================
def evaluar(horizon):
    d = P.preparar(target=TARGET, horizon=horizon)
    s, m = d["target_std"], d["target_mean"]

    def a_real(z):
        """Standardized -> real units (ppb or ug/m3)."""
        return z * s + m

    # The forecast being graded: LAST step of each test sequence, in real units.
    real = a_real(d["y_test"][:, -1, 0])
    t = d["t_test"]                                   # timestamp of each forecast hour
    peak = real >= np.quantile(real, PEAK_QUANTILE)   # top 10% of real values

    preds = {}
    # 1. Persistence: the target's value at the last input hour (column 0, last step).
    preds["Persistence"] = a_real(d["X_test"][:, -1, 0])

    # 2. Same hour yesterday: the value 24 h before the forecast hour.
    #    Input hours are i ... i+23, the forecast hour is i+23+H, so 24 h earlier is i+H-1,
    #    which is step H-1 of the window (it exists only if H <= 24).
    #    (If that hour was missing it holds the filled value, i.e. the average.)
    if horizon <= 24:
        preds["Same hour yesterday"] = a_real(d["X_test"][:, horizon - 1, 0])

    # 3. Typical value: average of the target for each (month, hour of day) over the years
    #    the final LSTM trains on (2020-2023). groupby([month, hour]).mean() gives a table
    #    indexed by (month, hour) pairs; we look up each forecast hour in it.
    raw = P.cargar_estacion(P.STATION, P.features_para(TARGET))[TARGET]
    hist = raw.loc[:pd.Timestamp(P.TEST_START) - pd.Timedelta(hours=1)]
    clim = hist.groupby([hist.index.month, hist.index.hour]).mean()
    # pd.MultiIndex.from_arrays builds (month, hour) keys for every forecast hour;
    # clim.reindex(keys) returns the average for each, in the same order.
    keys = pd.MultiIndex.from_arrays([t.month, t.hour])
    preds["Typical value (month x hour)"] = clim.reindex(keys).to_numpy()

    # 4. Linear regression on the same input as the LSTM (see regresion_lineal()).
    pred_lineal, best_alpha = regresion_lineal(d)
    preds[f"Linear regression (ridge, alpha={best_alpha:g})"] = pred_lineal

    # ---- Table ----
    pers_rmse = metricas(preds["Persistence"], real, peak)["RMSE"]
    filas = {nombre: metricas(p, real, peak, pers_rmse) for nombre, p in preds.items()}
    # pd.DataFrame(dict_of_dicts).T -> one row per model, one column per metric.
    tabla = pd.DataFrame(filas).T.sort_values("RMSE", ascending=False)
    return tabla, len(real), float(np.quantile(real, PEAK_QUANTILE))


# =====================================================================================
# MAIN
# =====================================================================================
if __name__ == "__main__":
    unidad = TARGET.split("(")[1].rstrip(")")
    for h in HORIZONS:
        tabla, n, umbral = evaluar(h)
        print(f"\n=== {TARGET}, {h} h ahead | test 2024: {n} forecasts | "
              f"peaks = real >= {umbral:.0f} {unidad} ===")
        # .style is for notebooks; for the terminal we format the numbers by hand.
        fmt = tabla.copy()
        for c in ["RMSE", "MAE", "RMSE on peaks"]:
            fmt[c] = fmt[c].map(lambda v: f"{v:.2f}")
        fmt["Skill vs persistence"] = tabla["Skill vs persistence"].map(lambda v: f"{v:+.0%}")
        print(fmt.to_string())
        print(f"-> Run con.py with HORIZON = {h} and compare its TEST line with this table.")
