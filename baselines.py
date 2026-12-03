"""
Reference models, evaluated on the same test hours as the LSTM.

  * Persistence: the value at the last input hour.
  * Same hour yesterday: the value 24 h before the forecast hour.
  * Typical value: average for that month and hour of the day.
  * Ridge regression on the same 24-hour input as the LSTM.

Reports RMSE, MAE, skill vs persistence and RMSE on peak hours (top 10%).

Usage: python baselines.py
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
        "RMSE on peaks": float(np.sqrt(np.mean(err[peak_mask] ** 2))),
    }
    out["Skill vs persistence"] = np.nan if pers_rmse is None else 1 - rmse / pers_rmse
    return out


# =====================================================================================
# 2. LINEAR REGRESSION (ridge), written with numpy only
# =====================================================================================
def aplanar(X):
    """(sequences, 24 steps, columns) -> (sequences, 24*columns) + a column of ones."""
    return np.c_[X.reshape(len(X), -1), np.ones(len(X))]


def ajustar_ridge(X, y, alpha):
    """Least-squares fit with a penalty on big weights ("ridge regression")."""
    A = aplanar(X)
    penal = alpha * np.eye(A.shape[1])
    penal[-1, -1] = 0.0
    return np.linalg.solve(A.T @ A + penal, A.T @ y)


def predecir_ridge(X, w):
    return aplanar(X) @ w


def regresion_lineal(d):
    """Ridge regression on the same input as the LSTM, trained like the LSTM's final model."""
    y_tr, y_va = d["y_train"][:, -1, 0], d["y_val"][:, -1, 0]
    errores_val = {}
    for alpha in RIDGE_ALPHAS:
        w = ajustar_ridge(d["X_train"], y_tr, alpha)
        errores_val[alpha] = np.sqrt(np.mean((predecir_ridge(d["X_val"], w) - y_va) ** 2))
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

    real = a_real(d["y_test"][:, -1, 0])
    t = d["t_test"]
    peak = real >= np.quantile(real, PEAK_QUANTILE)

    preds = {}
    preds["Persistence"] = a_real(d["X_test"][:, -1, 0])

    if horizon <= 24:
        preds["Same hour yesterday"] = a_real(d["X_test"][:, horizon - 1, 0])

    raw = P.cargar_estacion(P.STATION, P.features_para(TARGET))[TARGET]
    hist = raw.loc[:pd.Timestamp(P.TEST_START) - pd.Timedelta(hours=1)]
    clim = hist.groupby([hist.index.month, hist.index.hour]).mean()
    keys = pd.MultiIndex.from_arrays([t.month, t.hour])
    preds["Typical value (month x hour)"] = clim.reindex(keys).to_numpy()

    pred_lineal, best_alpha = regresion_lineal(d)
    preds[f"Linear regression (ridge, alpha={best_alpha:g})"] = pred_lineal

    # ---- Table ----
    pers_rmse = metricas(preds["Persistence"], real, peak)["RMSE"]
    filas = {nombre: metricas(p, real, peak, pers_rmse) for nombre, p in preds.items()}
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
        fmt = tabla.copy()
        for c in ["RMSE", "MAE", "RMSE on peaks"]:
            fmt[c] = fmt[c].map(lambda v: f"{v:.2f}")
        fmt["Skill vs persistence"] = tabla["Skill vs persistence"].map(lambda v: f"{v:+.0%}")
        print(fmt.to_string())
        print(f"-> Run con.py with HORIZON = {h} and compare its TEST line with this table.")
