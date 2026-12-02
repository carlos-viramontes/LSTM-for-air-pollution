"""
=====================================================================================
 experimentos.py  -  Runs every combination of target x horizon x neighbor mode x
                     training configuration, with several seeds
=====================================================================================

WHAT IT DOES
    For every target in TARGETS, horizon in HORIZONTES, neighbor mode in MODOS and
    training configuration in CONFIGS:
      1. Builds the sequences with preparar_datos.preparar(...).
      2. Fits the linear regression (baselines.regresion_lineal) once per dataset: it
         has no randomness and doesn't depend on the LSTM's training settings.
      3. Trains and tests the LSTM once per seed in SEMILLAS (con.entrenar_y_evaluar,
         with that configuration).
    Every result is appended to a CSV as soon as it's ready, and a summary table is
    printed at the end.

THE CONFIGURATIONS (CONFIGS below)
    Each one is a dictionary of changes to con.CONFIG_BASE (the training settings), plus
    optionally "time_features", which changes the INPUT data instead (which calendar
    cycles the model gets; see preparar_datos.TIME_FEATURES). Current list, aimed at the
    overfitting problem:
      base           -> no changes (the reference)
      solo_ultimo    -> loss on the last step only (each target trained once per epoch,
                        not up to 24 times)
      pequeno        -> smaller memory: hidden_size 32 (less capacity to memorize)
      regularizado   -> stronger brakes: dropout 0.4, weight_decay 1e-4
      ruido          -> random noise (sigma 0.1) added to the measured inputs while training
      lr_bajo        -> learning_rate 3e-4 (slower learning, so early stopping can catch
                        a better point)
      sin_dia_semana -> no day-of-week features (with day of year, they form a "date
                        fingerprint" that makes memorizing easy)

WHY SEVERAL SEEDS, AND THE "vs base" COLUMNS
    The seed decides the LSTM's initial weights, the order of the batches, which
    connections dropout switches off and the input noise. Different seeds give somewhat
    different models. The fairest comparison of two configurations is seed by seed
    (same seed = same starting point), so the summary shows, for each configuration, the
    average difference with "base" over the seeds and its range [best, worst].
    Negative = less error than base. If the range includes 0, the difference isn't clear.

RESUMING
    If the script is interrupted, run it again: runs already in the CSV are skipped.
    Delete the CSV (or change EXPERIMENTO) to start from scratch.

HOW TO RUN (inside your virtual environment, from the ML folder)
    python experimentos.py               -> runs what's missing, then prints the summary
    python experimentos.py --resumen     -> only prints the summary of the existing CSV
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
TARGETS = ["O3 (ppb)", "PM10 (ug/m3)"]
HORIZONTES = [3]                        # hours ahead
MODOS = ["compactos"]                   # neighbor modes (see preparar_datos.py)
SEMILLAS = [0, 1]                    # one LSTM run per seed
CONFIGS = {
    "base": {},
    "solo_ultimo": {"pasos_loss": "ultimo"},
    "pequeno": {"hidden_size": 32},
    "regularizado": {"dropout": 0.4, "weight_decay": 1e-4},
    "ruido": {"ruido_entradas": 0.1},
    "lr_bajo": {"learning_rate": 3e-4},
    "sin_dia_semana": {"time_features": ("hora", "dia_anio")},
}

CSV_OUT = os.path.join(P.BASE, "Base de datos", f"experimentos_{EXPERIMENTO}.csv")
CLAVE = ["target", "horizonte", "modo_vecinos", "config", "modelo", "semilla"]


# =====================================================================================
# HELPERS
# =====================================================================================
def separar_config(cfg):
    """Splits a configuration into (data settings, training settings).
    "time_features" changes the input data (preparar); everything else goes to con.py.
    {k: v for k, v in d.items() if ...} is a dict comprehension that filters keys."""
    tf = cfg.get("time_features", P.TIME_FEATURES)
    entrenamiento = {k: v for k, v in cfg.items() if k != "time_features"}
    return tuple(tf), entrenamiento


def ya_hechos():
    """Set of result keys (see CLAVE) already saved in the CSV, to skip them."""
    if not os.path.exists(CSV_OUT):
        return set()
    df = pd.read_csv(CSV_OUT)
    # df[CLAVE].itertuples(index=False, name=None) yields each row as a plain tuple.
    return set(df[CLAVE].itertuples(index=False, name=None))


def guardar(fila):
    """Appends one result row to the CSV (creates it with a header the first time).
    mode="a" = append; header only if the file doesn't exist yet."""
    pd.DataFrame([fila]).to_csv(CSV_OUT, mode="a", index=False,
                                header=not os.path.exists(CSV_OUT))


def referencias(datos):
    """Test metrics of the deterministic references: linear regression, persistence and
    same hour yesterday. Returns {model name: metrics dict}."""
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
    # groupby(...).agg(...) computes several summaries per group at once:
    #   new_name=(column, function). "count" = how many seeds were run.
    g = lstm.groupby(grupo + ["config"]).agg(
        LSTM=("RMSE", "mean"), spread=("RMSE", "std"), peaks=("RMSE_picos", "mean"),
        best_epoch=("mejor_epoca", "mean"), seeds=("semilla", "count"))

    # ---- Seed-by-seed difference with "base" ----
    # pivot_table: rows = (target, horizon, mode, seed), columns = config, cells = RMSE.
    t = lstm.pivot_table(index=grupo + ["semilla"], columns="config", values="RMSE")
    if "base" in t.columns:
        # t.sub(t["base"], axis=0) subtracts the base column from every column, row by row.
        dif = t.sub(t["base"], axis=0)
        # .stack() turns the config columns back into rows; then summarize per group.
        dif = dif.stack().rename("dif").reset_index()
        d = dif.groupby(grupo + ["config"])["dif"].agg(["mean", "min", "max"])
        g["vs_base"] = d["mean"]
        g["vs_base_range"] = ("[" + d["min"].map("{:+.2f}".format) + ", "
                              + d["max"].map("{:+.2f}".format) + "]")

    # ---- References (linear, persistence): their own rows per data variant ----
    # The linear model only depends on the input data, so configurations that don't
    # change the data use the row saved under "base".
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
                cache = {}       # datasets by time-feature variant, built only if needed
                for nombre, cfg in CONFIGS.items():
                    tf, cfg_entrenamiento = separar_config(cfg)
                    base_key = (target, h, modo, nombre)
                    pendientes = [s for s in SEMILLAS if base_key + ("LSTM", s) not in hechos]
                    # References are saved under "base", and also under configurations
                    # that change the input data (their linear model differs).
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
                            # Seed -1 marks "no seed" for the deterministic references.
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
    # sys.argv = the words typed after "python": ["experimentos.py", "--resumen"]
    if "--resumen" in sys.argv:
        resumen()
    else:
        main()
