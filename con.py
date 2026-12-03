"""
LSTM that forecasts a pollutant at one station H hours ahead.

Training uses early stopping on the validation year (2023) and then, optionally,
retrains on 2020-2023 for the best number of epochs. The model is evaluated once on
2024 against persistence and same-hour-yesterday. Training settings live in
CONFIG_BASE and can be overridden per run (e.g. loss on the last step only, input noise).

Usage:
    python con.py   # one run with the settings of preparar_datos.py, plus a plot
experimentos.py imports entrenar_y_evaluar() to run many configurations.
"""

import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as dta     # Dataset / DataLoader utilities

from preparar_datos import preparar, STATION

# =====================================================================================
# 0. SETTINGS
# =====================================================================================
# Base training configuration (experimentos.py overrides settings per run).
CONFIG_BASE = {
    "hidden_size": 50,         # size of the LSTM's internal memory (numbers per time step)
    "num_layers": 2,           # LSTMs stacked: the 2nd one reads the outputs of the 1st
    "dropout": 0.2,            # fraction of connections randomly switched off between layers
    "learning_rate": 0.001,    # how big each weight update is
    "weight_decay": 1e-5,      # small penalty on big weights (see nuevo_modelo)
    "max_epochs": 50,          # upper limit; early stopping usually ends much sooner
    "patience": 5,             # stop after this many epochs without improving on validation
    "batch_size": 64,          # sequences per weight update
    "pasos_loss": "todos",     # "todos" = all 24 steps in the loss; "ultimo" = last step only
    "ruido_entradas": 0.0,     # std of the noise added to measured inputs while training
}
REENTRENAR_CON_VALIDACION = True   # retrain on 2020-2023 before testing
SEED = 0

# Apple GPU (MPS) if available, otherwise CPU.
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def completar_config(config=None):
    """Base configuration with the given changes applied."""
    cfg = dict(CONFIG_BASE)
    for k, v in (config or {}).items():
        if k not in CONFIG_BASE:
            raise KeyError(f"Unknown training setting: {k!r}. Valid: {list(CONFIG_BASE)}")
        cfg[k] = v
    return cfg


# =====================================================================================
# 1. MODEL
# =====================================================================================
class LSTM(nn.Module):
    """LSTM layers followed by a Linear layer that turns the memory into one number."""

    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, h0=None, c0=None):
        if h0 is None or c0 is None:
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out)


def nuevo_modelo(input_size, seed, cfg):
    """A fresh, untrained model and its optimizer, built from configuration `cfg`."""
    torch.manual_seed(seed)
    m = LSTM(input_size, cfg["hidden_size"], cfg["num_layers"], output_size=1,
             dropout=cfg["dropout"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    return m, opt


# =====================================================================================
# 2. DATA HELPERS
# =====================================================================================
def objetivo_y_mascara(y):
    """Split targets with NaN into (targets with NaN -> 0, mask of real targets)."""
    return (torch.from_numpy(np.nan_to_num(y, nan=0.0)),
            torch.from_numpy((~np.isnan(y)).astype("float32")))


def columnas_con_ruido(columnas):
    """Mask of the input columns that receive noise (measured variables only)."""
    marca = [0.0 if (c.endswith("_faltante") or c.startswith(("hora_", "dia_"))) else 1.0
             for c in columnas]
    return torch.tensor(marca, dtype=torch.float32, device=device)


def hacer_loader(x, y, m, batch_size):
    """Shuffled DataLoader over (inputs, targets, mask)."""
    return dta.DataLoader(dta.TensorDataset(x, y, m), shuffle=True, batch_size=batch_size)


# =====================================================================================
# 3. TRAINING AND PREDICTION HELPERS
# =====================================================================================
def loss_fn(pred, y, mask):
    """Masked mean squared error: the average of (prediction - target)^2 over REAL targets."""
    err = (pred - y) * mask
    return (err ** 2).sum() / mask.sum().clamp(min=1)


def entrenar_una_epoca(model, optimizer, loader, cfg, marca_ruido):
    """One pass over all the training batches, following configuration `cfg`."""
    model.train()
    for X_batch, y_batch, m_batch in loader:
        X_batch, y_batch, m_batch = X_batch.to(device), y_batch.to(device), m_batch.to(device)
        if cfg["ruido_entradas"] > 0:
            X_batch = X_batch + torch.randn_like(X_batch) * cfg["ruido_entradas"] * marca_ruido
        y_pred = model(X_batch)
        if cfg["pasos_loss"] == "ultimo":
            y_pred, y_batch, m_batch = y_pred[:, -1:], y_batch[:, -1:], m_batch[:, -1:]
        loss = loss_fn(y_pred, y_batch, m_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def predict(model, x, batch=4096):
    """Model predictions for many sequences, in chunks (to keep memory use low)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append(model(x[i:i + batch].to(device)).cpu().numpy())
    return np.concatenate(outs)


def rmse_z(pred, y, std):
    """Root mean squared error of standardized values, converted to real units."""
    return float(np.sqrt(np.nanmean((pred - y) ** 2)) * std)


def metricas_test(pred_real, real):
    """RMSE, MAE and RMSE on peak hours (top 10% of real values), in real units."""
    e = pred_real - real
    peak = real >= np.quantile(real, 0.90)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "RMSE_picos": float(np.sqrt(np.mean(e[peak] ** 2)))}


# =====================================================================================
# 4. THE WHOLE PROCESS FOR ONE DATASET
# =====================================================================================
def entrenar_y_evaluar(datos, seed=SEED, verbose=True, config=None):
    """Trains with early stopping, optionally retrains on 2020-2023, tests on 2024."""
    cfg = completar_config(config)
    unidad = datos["target"].split("(")[1].rstrip(")")
    std, mean = datos["target_std"], datos["target_mean"]
    H = datos["horizon"]

    x_train = torch.from_numpy(datos["X_train"])
    y_train, m_train = objetivo_y_mascara(datos["y_train"])
    x_val = torch.from_numpy(datos["X_val"])
    y_val, m_val = objetivo_y_mascara(datos["y_val"])
    x_test = torch.from_numpy(datos["X_test"])
    input_size = x_train.shape[2]
    marca_ruido = columnas_con_ruido(datos["columns"])

    pers_val = rmse_z(datos["X_val"][:, :, :1], datos["y_val"], std)
    pers_val_last = rmse_z(datos["X_val"][:, -1, :1], datos["y_val"][:, -1], std)
    if verbose:
        cambios = {k: v for k, v in cfg.items() if CONFIG_BASE[k] != v}
        print(f"Training settings: {cambios if cambios else 'base'}")
        print(f"Masked loss: {datos['masked']}  (real training targets: "
              f"{int(m_train.sum()):,} of {m_train.numel():,})")
        print(f"Persistence on validation (2023): all steps {pers_val:.2f}, "
              f"last step {pers_val_last:.2f} {unidad}")

    # ---------------- Training with early stopping (train 2020-2022, watch 2023) -------
    model, optimizer = nuevo_modelo(input_size, seed, cfg)
    loader = hacer_loader(x_train, y_train, m_train, cfg["batch_size"])
    best_val, best_state, best_epoch, sin_mejora = float("inf"), None, -1, 0

    for epoch in range(cfg["max_epochs"]):
        entrenar_una_epoca(model, optimizer, loader, cfg, marca_ruido)
        pred_val = predict(model, x_val)
        val_rmse = rmse_z(pred_val, datos["y_val"], std)
        val_rmse_last = rmse_z(pred_val[:, -1], datos["y_val"][:, -1], std)
        criterio = val_rmse_last if cfg["pasos_loss"] == "ultimo" else val_rmse

        mark = ""
        if criterio < best_val:
            best_val, best_epoch, sin_mejora = criterio, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            mark = "  <- best so far"
        else:
            sin_mejora += 1
        if verbose:
            train_rmse = rmse_z(predict(model, x_train), datos["y_train"], std)
            print(f"Epoch {epoch:2d}: train {train_rmse:.2f} | validation all steps "
                  f"{val_rmse:.2f} (pers. {pers_val:.2f}) | validation last step "
                  f"{val_rmse_last:.2f} (pers. {pers_val_last:.2f}) {unidad}{mark}")
        if sin_mejora >= cfg["patience"]:
            if verbose:
                print(f"Stopping: validation hasn't improved for {cfg['patience']} epochs.")
            break

    n_epocas = best_epoch + 1
    if verbose:
        print(f"\nBest: epoch {best_epoch} (validation RMSE {best_val:.2f} {unidad}) "
              f"-> {n_epocas} epochs")

    # ---------------- Final model --------------------------------------------------------
    if REENTRENAR_CON_VALIDACION:
        if verbose:
            print(f"Retraining a fresh model on 2020-2023 for {n_epocas} epochs...")
        model, optimizer = nuevo_modelo(input_size, seed, cfg)
        loader_completo = hacer_loader(torch.cat([x_train, x_val]), torch.cat([y_train, y_val]),
                                       torch.cat([m_train, m_val]), cfg["batch_size"])
        for _ in range(n_epocas):
            entrenar_una_epoca(model, optimizer, loader_completo, cfg, marca_ruido)
    else:
        model.load_state_dict(best_state)

    # ---------------- Test (2024, used only once) ----------------------------------------
    pred_test = predict(model, x_test)[:, -1, 0] * std + mean
    real = datos["y_test"][:, -1, 0] * std + mean
    res = {
        "LSTM": metricas_test(pred_test, real),
        "Persistencia": metricas_test(datos["X_test"][:, -1, 0] * std + mean, real),
        "mejor_epoca": best_epoch,
        "val_rmse": best_val,
        "pred": pred_test, "real": real, "times": datos["t_test"],
    }
    if H <= 24:
        res["Ayer_misma_hora"] = metricas_test(datos["X_test"][:, H - 1, 0] * std + mean, real)

    if verbose:
        l, p = res["LSTM"], res["Persistencia"]
        print(f"\nTEST 2024, {H} h ahead ({len(real)} forecasts):")
        print(f"  LSTM        RMSE {l['RMSE']:.2f} | MAE {l['MAE']:.2f} | "
              f"RMSE on peaks {l['RMSE_picos']:.2f} {unidad}")
        print(f"  Persistence RMSE {p['RMSE']:.2f} | MAE {p['MAE']:.2f} | "
              f"RMSE on peaks {p['RMSE_picos']:.2f} {unidad}"
              f"   -> LSTM skill vs persistence {1 - l['RMSE'] / p['RMSE']:+.0%}")
        if "Ayer_misma_hora" in res:
            a = res["Ayer_misma_hora"]
            print(f"  Same hour yesterday RMSE {a['RMSE']:.2f}   "
                  f"-> LSTM skill vs it {1 - l['RMSE'] / a['RMSE']:+.0%}")
        print("  Compare with the linear regression row of baselines.py (same hours, same metrics).")
    return res


# =====================================================================================
# 5. PLOT
# =====================================================================================
def graficar(datos, res):
    """Real vs predicted values for 2024: the whole year and a two-week zoom."""
    import matplotlib.pyplot as plt
    target, H = datos["target"], datos["horizon"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))
    for ax in (ax1, ax2):
        ax.plot(res["times"], res["real"], color="#257de0", linewidth=1, label="Real")
        ax.plot(res["times"], res["pred"], color="#f47230", linewidth=1, label="LSTM prediction")
        ax.set_ylabel(target)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.set_title(f"{STATION}: {target} forecast {H} h ahead, test year 2024",
                  loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")
    ax2.set_xlim(np.datetime64("2024-05-01"), np.datetime64("2024-05-15"))
    ax2.set_title("Zoom: May 1-15, 2024", loc="left", fontweight="bold")
    fig.tight_layout()
    nombre = target.split()[0]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Base de datos",
                       f"resultados_lstm_{nombre}_{H}h_{datos['modo_vecinos']}.png")
    fig.savefig(out, dpi=150)
    print("Plot saved to:", out)
    plt.show()


# =====================================================================================
# RUN ONCE WITH THE BASE SETTINGS AND THOSE OF preparar_datos.py
# =====================================================================================
if __name__ == "__main__":
    datos = preparar()
    print(f"Target: {datos['target']} at {STATION}, {datos['horizon']} h ahead, "
          f"neighbors: {datos['modo_vecinos']}   Device: {device}")
    for p in ("train", "val", "test"):
        print(f"{p:5s} sequences: {datos['X_' + p].shape}")
    res = entrenar_y_evaluar(datos)
    graficar(datos, res)
