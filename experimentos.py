"""
Run every combination of target x horizon x neighbor mode x training configuration,
with several seeds, and summarize the results.

Each result is appended to 'Base de datos/experimentos_<EXPERIMENTO>.csv' as soon as it
is ready; finished runs are skipped when the script is restarted. The summary compares
each configuration with "base" seed by seed (negative = less error).

Usage:
    python experimentos.py             # run what is missing, then summarize
    python experimentos.py --resumen   # summarize the existing CSV only
"""

import os
import sys
import time

import numpy as np
import pandas as pd

import preparar_datos as P
from baselines import regresion_lineal
from con import entrenar_y_evaluar, metricas_test, device

# =====================================================================================
# SETTINGS
# =====================================================================================
EXPERIMENTO = "regularizacion"          # name of this experiment (used in the CSV name)
# Targets to evaluate.
TARGETS = ["O3 (ppb)", "PM10 (ug/m3)"]
HORIZONTES = [3]                        # hours ahead
MODOS = ["compactos"]                   # neighbor modes (see preparar_datos.py)
SEMILLAS = [0, 1]                    # one LSTM run per seed
# Training configurations: changes to con.CONFIG_BASE ("time_features" changes the input
# data instead).
CONFIGS = {
    "base": {},
    "solo_ultimo": {"pasos_loss": "ultimo"},
    "pequeno": {"hidden_size": 32},
    "regularizado": {"dropout": 0.4, "weight_decay": 1e-4},
    "ruido": {"ruido_entradas": 0.1},
    "lr_bajo": {"learning_rate": 3e-4},
    "sin_dia_semana": {"time_features": ("hora", "dia_anio")},
}

# Results file.
CSV_OUT = os.path.join(P.BASE, "Base de datos", f"experimentos_{EXPERIMENTO}.csv")
# Columns that identify one result (used to skip finished runs).
CLAVE = ["target", "horizonte", "modo_vecinos", "config", "modelo", "semilla"]


# =====================================================================================
# HELPERS
# =====================================================================================
def separar_config(cfg):
    """Splits a configuration into (data settings, training settings)."""
    tf = cfg.get("time_features", P.TIME_FEATURES)
    entrenamiento = {k: v for k, v in cfg.items() if k != "time_features"}
    return tuple(tf), entrenamiento


def ya_hechos():
    """Set of result keys (see CLAVE) already saved in the CSV, to skip them."""
    if not os.path.exists(CSV_OUT):
        return set()
    df = pd.read_csv(CSV_OUT)
    return set(df[CLAVE].itertuples(index=False, name=None))


def guardar(fila):
    """Appends one result row to the CSV (creates it with a header the first time)."""
    pd.DataFrame([fila]).to_csv(CSV_OUT, mode="a", index=False,
                                header=not os.path.exists(CSV_OUT))


def referencias(datos):
    """Test metrics of the deterministic references: linear regression, persistence and same
    hour yesterday."""
    std, mean, h = datos["target_std"], datos["target_mean"], datos["horizon"]
    real = datos["y_test"][:, -1, 0] * std + mean
    pred, _ = regresion_lineal(datos)
    out = {"Lineal": metricas_test(pred, real),
           "Persistencia": metricas_test(datos["X_test"][:, -1, 0] * std + mean, real)}
    if h <= 24:
        out["Ayer_misma_hora"] = metricas_test(datos["X_test"][:, h - 1, 0] * std + mean, real)
    return out


# =====================================================================================
# SUMMARY
# =====================================================================================
def resumen():
    df = pd.read_csv(CSV_OUT)
    grupo = ["target", "horizonte", "modo_vecinos"]
    lstm = df[df["modelo"] == "LSTM"]
    g = lstm.groupby(grupo + ["config"]).agg(
        LSTM=("RMSE", "mean"), spread=("RMSE", "std"), peaks=("RMSE_picos", "mean"),
        best_epoch=("mejor_epoca", "mean"), seeds=("semilla", "count"))

    # ---- Seed-by-seed difference with "base" ----
    t = lstm.pivot_table(index=grupo + ["semilla"], columns="config", values="RMSE")
    if "base" in t.columns:
        dif = t.sub(t["base"], axis=0)
        dif = dif.stack().rename("dif").reset_index()
        d = dif.groupby(grupo + ["config"])["dif"].agg(["mean", "min", "max"])
        g["vs_base"] = d["mean"]
        g["vs_base_range"] = ("[" + d["min"].map("{:+.2f}".format) + ", "
                              + d["max"].map("{:+.2f}".format) + "]")

    # ---- References (linear, persistence): their own rows per data variant ----
    refs = df[df["modelo"] != "LSTM"]

    def ref(modelo, fila_idx):
        obj, h, modo, cfg = fila_idx
        r = refs[(refs["modelo"] == modelo) & (refs["target"] == obj) &
                 (refs["horizonte"] == h) & (refs["modo_vecinos"] == modo)]
        rc = r[r["config"] == cfg]
        r = rc if len(rc) else r[r["config"] == "base"]
        return r["RMSE"].iloc[0] if len(r) else np.nan

    g["Linear"] = [ref("Lineal", i) for i in g.index]
    g["Persistence"] = [ref("Persistencia", i) for i in g.index]

    cols = ["Persistence", "Linear", "LSTM", "spread", "vs_base", "vs_base_range",
            "peaks", "best_epoch", "seeds"]
    g = g[[c for c in cols if c in g.columns]]
    fmt = g.copy()
    for c in ["Persistence", "Linear", "LSTM", "spread", "peaks", "best_epoch"]:
        fmt[c] = g[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    if "vs_base" in g.columns:
        fmt["vs_base"] = g["vs_base"].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}")
    print(f"\n=== Experiment '{EXPERIMENTO}' at {P.STATION}, test 2024 "
          f"(RMSE in real units; LSTM = mean over seeds; vs_base: negative = better) ===")
    print(fmt.to_string())
    return g


# =====================================================================================
# MAIN
# =====================================================================================
def main():
    hechos = ya_hechos()
    total = len(TARGETS) * len(HORIZONTES) * len(MODOS) * len(CONFIGS) * len(SEMILLAS)
    n, t0 = 0, time.time()
    print(f"Experiment '{EXPERIMENTO}'   Device: {device}   Results file: {CSV_OUT}")
    for target in TARGETS:
        for h in HORIZONTES:
            for modo in MODOS:
                cache = {}
                for nombre, cfg in CONFIGS.items():
                    tf, cfg_entrenamiento = separar_config(cfg)
                    base_key = (target, h, modo, nombre)
                    pendientes = [s for s in SEMILLAS if base_key + ("LSTM", s) not in hechos]
                    cfg_ref = nombre if tf != tuple(P.TIME_FEATURES) else "base"
                    falta_ref = (target, h, modo, cfg_ref, "Lineal", -1) not in hechos
                    n += len(SEMILLAS) - len(pendientes)
                    if not pendientes and not falta_ref:
                        continue
                    if tf not in cache:
                        cache[tf] = P.preparar(target=target, horizon=h, modo_vecinos=modo,
                                               time_features=tf)
                    datos = cache[tf]
                    info = {"target": target, "horizonte": h, "modo_vecinos": modo,
                            "n_columnas": datos["X_train"].shape[2],
                            "n_test": len(datos["X_test"])}
                    if falta_ref:
                        for modelo, met in referencias(datos).items():
                            guardar({**info, "config": cfg_ref, "modelo": modelo,
                                     "semilla": -1, "mejor_epoca": np.nan, **met})
                        hechos.add((target, h, modo, cfg_ref, "Lineal", -1))
                    for s in pendientes:
                        n += 1
                        print(f"[{n}/{total}] {target.split()[0]}, {h} h, '{modo}', "
                              f"config '{nombre}', seed {s} ... ", end="", flush=True)
                        res = entrenar_y_evaluar(datos, seed=s, verbose=False,
                                                 config=cfg_entrenamiento)
                        guardar({**info, "config": nombre, "modelo": "LSTM", "semilla": s,
                                 "mejor_epoca": res["mejor_epoca"], **res["LSTM"]})
                        minutos = (time.time() - t0) / 60
                        print(f"RMSE {res['LSTM']['RMSE']:.2f} (best epoch "
                              f"{res['mejor_epoca']}) [{minutos:.0f} min elapsed]")
    resumen()


if __name__ == "__main__":
    if "--resumen" in sys.argv:
        resumen()
    else:
        main()
