"""
=====================================================================================
 con.py  -  LSTM to forecast a pollutant at one SIMA station, H hours ahead
=====================================================================================

WHAT IT DOES
    1. Gets train / validation / test sequences from preparar_datos.py
       (train 2020-2022, validation 2023, test 2024). What to predict (TARGET), how far
       ahead (HORIZON), how neighbor stations are used (MODO_VECINOS) and the masked loss
       (MASKED_LOSS) are all set in preparar_datos.py.
    2. Trains an LSTM that, at every hour of the input sequence, predicts the value
       HORIZON hours later. With MASKED_LOSS, sequences may contain missing targets;
       the loss and the error reports simply leave those hours out.
    3. After every epoch, measures the error on 2023 (validation). Keeps the weights of the
       best epoch and stops when 2023 hasn't improved for `patience` epochs (early stopping).
    4. (Optional, REENTRENAR_CON_VALIDACION) Trains a fresh model on 2020-2023 for the
       number of epochs that worked best, so the validation year isn't wasted.
    5. Evaluates ONCE on 2024 (test) against persistence and "same hour yesterday".
    6. Saves a plot of real vs predicted values for 2024.

HOW TO RUN (inside your virtual environment, from the ML folder)
    python con.py            -> one run with the settings below + those of preparar_datos.py
    experimentos.py imports entrenar_y_evaluar() from here to run many combinations,
    passing a `config` dictionary to change the training settings of each run.

THE TRAINING CONFIGURATION
    All training settings live in one dictionary (CONFIG_BASE, below). A run can change
    any of them by passing config={"setting": value, ...}; the rest keep their base value.
    Two settings are techniques against overfitting that deserve an explanation:

    * pasos_loss = "todos" | "ultimo"
      Each sequence has 24 targets, and neighboring sequences overlap by 23 hours, so with
      "todos" (all steps) every target is trained up to 24 times per epoch, in different
      positions: one epoch is really ~24 passes over the data, which makes memorizing easy
      (and explains why the best epoch is usually 0-2). With "ultimo" only the last step
      enters the loss: each target is trained once per epoch, and the model learns exactly
      the task it's graded on (the forecast after seeing the whole window).
    * ruido_entradas = sigma (0 = off)
      During training only, adds random noise with standard deviation sigma (in
      standardized units: 0.1 = a tenth of the variable's typical spread) to the measured
      inputs. The model never sees exactly the same numbers twice, so it can't memorize
      specific values and has to rely on robust patterns. Missing indicators and time
      features get no noise (they are exact by nature).

HOW THIS SCRIPT FIGHTS OVERFITTING
    Overfitting = the model memorizes the training years instead of learning patterns
    that carry over to new data. Symptom: train error keeps falling while new-data error
    rises. Defenses: early stopping on a validation year (the most important one),
    dropout + weight decay, a small learning rate, and the two settings above.

WHY RETRAIN ON TRAIN + VALIDATION AT THE END
    The validation year has one job: telling us HOW LONG to train (and which settings
    to use). Once we know that, holding 2023 out of training just wastes a year of data.
    So we train a new model from scratch on 2020-2023 for that same number of epochs.
    We can't early-stop this second run (there's no validation data left to watch),
    which is why we reuse the epoch count found in the first run. 2024 stays untouched
    until the very end either way.

PYTORCH IN 6 IDEAS (the rest of the comments assume these)
    * Tensor: PyTorch's array. Like a numpy array, but it can live on the GPU and it
      remembers the operations done on it, so it can compute gradients.
    * nn.Module: the base class for models. You define the layers in __init__ and the
      computation in forward(); calling model(x) runs forward(x).
    * Loss: a number saying how wrong the predictions are (here, mean squared error).
    * loss.backward(): computes the gradient of the loss with respect to every weight
      (how much each weight should change to reduce the loss).
    * Optimizer: uses those gradients to update the weights (optimizer.step()).
    * Epoch: one full pass over the training data, in small groups called batches.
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
# Base training configuration. experimentos.py overrides some of these per run.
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
REENTRENAR_CON_VALIDACION = True   # retrain on 2020-2023 before testing (see above)
SEED = 0

# Where the math runs. "mps" = the GPU of Apple Silicon Macs (your M1);
# torch.backends.mps.is_available() checks it's usable. Otherwise the CPU is used.
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def completar_config(config=None):
    """Base configuration with the given changes applied.

    dict(CONFIG_BASE) makes a COPY (changing it won't touch CONFIG_BASE);
    .update(other) overwrites the keys present in `other`.
    An unknown key is almost always a typo, so it stops the program instead of being
    silently ignored.
    """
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
        # super().__init__() runs nn.Module's own setup; required in every PyTorch model.
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # nn.LSTM reads a sequence step by step, updating an internal memory.
        #   input_size  -> columns per time step
        #   hidden_size -> size of the memory / output at each step
        #   num_layers  -> stacked LSTMs
        #   batch_first=True -> tensors are shaped (batch, time, columns). Without it,
        #                       PyTorch expects (time, batch, columns).
        #   dropout     -> during training, randomly zeroes this fraction of the values
        #                  passed from one LSTM layer to the next. The model can't rely on
        #                  any single connection, so it can't memorize fine details as
        #                  easily. It is automatically OFF in model.eval() mode.
        #                  It acts only BETWEEN layers, so with 1 layer it must be 0
        #                  (PyTorch would warn otherwise).
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        # nn.Linear(hidden, 1): output = weights . input + bias. Applied to a
        # (batch, time, hidden) tensor, it acts on the LAST dimension, so we get one
        # prediction per time step.
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, h0=None, c0=None):
        # An LSTM keeps two memories: h (hidden state, also its output) and c (cell state).
        # We start every sequence from zeros. torch.zeros(layers, batch, hidden) has that
        # shape because each layer keeps its own memory for each sequence in the batch.
        # .to(x.device) puts them on the same device as the data (CPU or GPU).
        if h0 is None or c0 is None:
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        # self.lstm returns (output at every step, (final h, final c)). We only need the
        # outputs at every step, shape (batch, time, hidden); "_" discards the rest.
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out)          # (batch, time, 1): value H hours later, for every step


def nuevo_modelo(input_size, seed, cfg):
    """A fresh, untrained model and its optimizer, built from configuration `cfg`.

    torch.manual_seed fixes PyTorch's random numbers (initial weights, shuffling,
    dropout, input noise), so every call with the same seed starts from the same initial
    weights: runs are reproducible, and the retrained model starts like the first one did.
    Adam: a popular optimizer that adapts the step size of every weight automatically.
      model.parameters() -> all the weights it is allowed to change
      weight_decay       -> at every step, shrinks every weight slightly toward 0. Big
                            weights are what let a network fit tiny quirks of the training
                            data, so this nudges it toward simpler, smoother solutions.
    """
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
    """Splits targets that may contain NaN (masked loss) into two tensors:

      y_filled : the targets with NaN replaced by 0 (any number would do: it gets ignored)
      mask     : 1.0 where the target is real, 0.0 where it was missing

    Why not keep the NaN and skip them inside the loss? Because NaN poisons arithmetic:
    NaN * 0 is still NaN, and even a NaN in an unused position can turn the gradients
    into NaN and wreck training. Replacing them up front and multiplying the errors by the
    mask is the safe way. Without the masked loss, y has no NaN and the mask is all ones.
    np.nan_to_num(y, nan=0.0) replaces NaN; ~np.isnan(y) is True where y is real.
    """
    return (torch.from_numpy(np.nan_to_num(y, nan=0.0)),
            torch.from_numpy((~np.isnan(y)).astype("float32")))


def columnas_con_ruido(columnas):
    """1.0 for the measured inputs (which may get noise), 0.0 for missing indicators and
    time features (exact by nature). Returned as a tensor of shape (columns,), which
    PyTorch "broadcasts" over (batch, time, columns): it multiplies every column of every
    time step of every sequence by its own 1 or 0."""
    marca = [0.0 if (c.endswith("_faltante") or c.startswith(("hora_", "dia_"))) else 1.0
             for c in columnas]
    return torch.tensor(marca, dtype=torch.float32, device=device)


def hacer_loader(x, y, m, batch_size):
    """TensorDataset groups tensors of the same length: dataset[i] -> (x[i], y[i], m[i]).
    DataLoader serves that dataset in batches:
      batch_size -> sequences per weight update
      shuffle=True -> a new random order every epoch, so the model doesn't learn the
                      order of the data. (Each SEQUENCE keeps its hours in order; only
                      the sequences are shuffled among themselves.)"""
    return dta.DataLoader(dta.TensorDataset(x, y, m), shuffle=True, batch_size=batch_size)


# =====================================================================================
# 3. TRAINING AND PREDICTION HELPERS
# =====================================================================================
def loss_fn(pred, y, mask):
    """Masked mean squared error: the average of (prediction - target)^2 over REAL targets.

    (pred - y) * mask   -> errors at missing targets become exactly 0 (and so does their
                           gradient: the model is never pushed toward an invented value)
    ** 2, .sum()        -> sum of squared errors of the real targets
    / mask.sum()        -> divided by HOW MANY real targets there are (not by all of them)
    .clamp(min=1)       -> never divide by 0 (a batch with no real targets at all)
    With no missing targets the mask is all ones and this equals nn.MSELoss().
    Squaring punishes big errors more than small ones.
    """
    err = (pred - y) * mask
    return (err ** 2).sum() / mask.sum().clamp(min=1)


def entrenar_una_epoca(model, optimizer, loader, cfg, marca_ruido):
    """One pass over all the training batches, following configuration `cfg`."""
    model.train()            # training mode: dropout ON
    for X_batch, y_batch, m_batch in loader:
        X_batch, y_batch, m_batch = X_batch.to(device), y_batch.to(device), m_batch.to(device)
        if cfg["ruido_entradas"] > 0:
            # torch.randn_like(X) = random numbers with the same shape as X, drawn from a
            # normal distribution (mean 0, std 1). Scaled by sigma and multiplied by the
            # 1/0 mark, so only measured inputs get noise. A new draw every batch.
            X_batch = X_batch + torch.randn_like(X_batch) * cfg["ruido_entradas"] * marca_ruido
        y_pred = model(X_batch)                   # forward pass: (batch, time, 1)
        if cfg["pasos_loss"] == "ultimo":
            # [:, -1:] keeps only the last time step, but as a slice (-1:) instead of an
            # index (-1), so the shape stays (batch, 1, 1) and loss_fn works unchanged.
            y_pred, y_batch, m_batch = y_pred[:, -1:], y_batch[:, -1:], m_batch[:, -1:]
        loss = loss_fn(y_pred, y_batch, m_batch)  # how wrong (real targets only), as one number
        # The 3 lines that make the model learn:
        optimizer.zero_grad()   # clear the gradients of the previous batch (they ACCUMULATE otherwise)
        loss.backward()         # compute the gradient of the loss w.r.t. every weight
        optimizer.step()        # move every weight a little in the direction that lowers the loss


def predict(model, x, batch=4096):
    """Model predictions for many sequences, in chunks (to keep memory use low).

    model.eval()      -> evaluation mode: switches dropout OFF, so predictions use the
                         whole network and are deterministic. (Input noise is only added
                         inside entrenar_una_epoca, so predictions never get it.)
    torch.no_grad()   -> don't record operations for gradients: faster, less memory.
                         We only need gradients while training.
    .cpu().numpy()    -> bring the result back from the GPU and convert to numpy.
    """
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append(model(x[i:i + batch].to(device)).cpu().numpy())
    return np.concatenate(outs)


def rmse_z(pred, y, std):
    """Root mean squared error of standardized values, converted to real units.

    The data is standardized (z = (value - mean) / std), so an error of 1 in z units is
    an error of `std` real units. np.nanmean ignores NaN: with the masked loss, missing
    targets inside the sequences are simply left out of the average, as in the loss.
    """
    return float(np.sqrt(np.nanmean((pred - y) ** 2)) * std)


def metricas_test(pred_real, real):
    """RMSE, MAE and RMSE on peak hours (top 10% of real values), in real units.
    Same metrics and same "peak" definition as baselines.py."""
    e = pred_real - real
    peak = real >= np.quantile(real, 0.90)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "RMSE_picos": float(np.sqrt(np.mean(e[peak] ** 2)))}


# =====================================================================================
# 4. THE WHOLE PROCESS FOR ONE DATASET
# =====================================================================================
def entrenar_y_evaluar(datos, seed=SEED, verbose=True, config=None):
    """Trains with early stopping, optionally retrains on 2020-2023, tests on 2024.

    datos  : the dictionary returned by preparar() (any target / horizon / neighbor mode)
    config : changes to CONFIG_BASE for this run, e.g. {"pasos_loss": "ultimo"}
    Returns a dictionary with the test metrics of the LSTM and of the simple references,
    the best epoch, and the 2024 predictions (for plotting).
    """
    cfg = completar_config(config)
    unidad = datos["target"].split("(")[1].rstrip(")")
    std, mean = datos["target_std"], datos["target_mean"]
    H = datos["horizon"]

    # torch.from_numpy(array) creates a tensor that SHARES memory with the numpy array
    # (no copy). Shapes: X = (sequences, time steps, columns), y/mask = (sequences, steps, 1).
    x_train = torch.from_numpy(datos["X_train"])
    y_train, m_train = objetivo_y_mascara(datos["y_train"])
    x_val = torch.from_numpy(datos["X_val"])
    y_val, m_val = objetivo_y_mascara(datos["y_val"])
    x_test = torch.from_numpy(datos["X_test"])
    input_size = x_train.shape[2]       # number of input columns, read from the data
    marca_ruido = columnas_con_ruido(datos["columns"])

    # Persistence on validation (column 0 of X = the target at each input hour), all steps
    # and last step only (the same metric as the final test).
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
        # Two validation numbers:
        #   val_rmse      -> all steps (matches the "todos" training loss; less noisy
        #                    because it averages more predictions)
        #   val_rmse_last -> only the last step, the SAME metric as the final test
        pred_val = predict(model, x_val)
        val_rmse = rmse_z(pred_val, datos["y_val"], std)
        val_rmse_last = rmse_z(pred_val[:, -1], datos["y_val"][:, -1], std)
        # Early stopping watches the error the model is trained for: all steps with
        # "todos", the last step with "ultimo".
        criterio = val_rmse_last if cfg["pasos_loss"] == "ultimo" else val_rmse

        mark = ""
        if criterio < best_val:
            best_val, best_epoch, sin_mejora = criterio, epoch, 0
            # model.state_dict() = a dictionary with all the weights (tensors).
            # copy.deepcopy makes a real, independent copy. Without it we'd only keep a
            # reference, and the next training steps would overwrite our "best" weights.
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

    n_epocas = best_epoch + 1    # epochs are numbered from 0, so best epoch 3 = 4 epochs
    if verbose:
        print(f"\nBest: epoch {best_epoch} (validation RMSE {best_val:.2f} {unidad}) "
              f"-> {n_epocas} epochs")

    # ---------------- Final model --------------------------------------------------------
    if REENTRENAR_CON_VALIDACION:
        # torch.cat([a, b]) joins tensors along the first dimension: train sequences
        # followed by validation sequences. Same normalization as before (computed on
        # 2020-2022 only), which is fine: the model just gets more examples.
        if verbose:
            print(f"Retraining a fresh model on 2020-2023 for {n_epocas} epochs...")
        model, optimizer = nuevo_modelo(input_size, seed, cfg)
        loader_completo = hacer_loader(torch.cat([x_train, x_val]), torch.cat([y_train, y_val]),
                                       torch.cat([m_train, m_val]), cfg["batch_size"])
        for _ in range(n_epocas):
            entrenar_una_epoca(model, optimizer, loader_completo, cfg, marca_ruido)
    else:
        # model.load_state_dict(...) copies the saved weights of the best epoch into the model.
        model.load_state_dict(best_state)

    # ---------------- Test (2024, used only once) ----------------------------------------
    # The LAST step of each sequence: the forecast made after seeing the whole window,
    # which is how you'd use the model in practice. Back to real units: z * std + mean.
    pred_test = predict(model, x_test)[:, -1, 0] * std + mean
    real = datos["y_test"][:, -1, 0] * std + mean
    res = {
        "LSTM": metricas_test(pred_test, real),
        # Persistence: the target's value at the last input hour.
        "Persistencia": metricas_test(datos["X_test"][:, -1, 0] * std + mean, real),
        "mejor_epoca": best_epoch,
        "val_rmse": best_val,
        "pred": pred_test, "real": real, "times": datos["t_test"],
    }
    if H <= 24:
        # Same hour yesterday: step H-1 of the window is 24 h before the forecast hour.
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
    """Real vs predicted values for 2024: the whole year and a two-week zoom.
    Gaps in the lines are hours whose sequence was dropped."""
    import matplotlib.pyplot as plt     # imported here: experimentos.py doesn't need it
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
    # ax.set_xlim(start, end) zooms the x axis: here, the first two weeks of May.
    ax2.set_xlim(np.datetime64("2024-05-01"), np.datetime64("2024-05-15"))
    ax2.set_title("Zoom: May 1-15, 2024", loc="left", fontweight="bold")
    fig.tight_layout()
    nombre = target.split()[0]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Base de datos",
                       f"resultados_lstm_{nombre}_{H}h_{datos['modo_vecinos']}.png")
    fig.savefig(out, dpi=150)
    print("Plot saved to:", out)
    plt.show()     # opens a window with the plot (close it to end the script)


# =====================================================================================
# RUN ONCE WITH THE BASE SETTINGS AND THOSE OF preparar_datos.py
# =====================================================================================
if __name__ == "__main__":
    datos = preparar()
    print(f"Target: {datos['target']} at {STATION}, {datos['horizon']} h ahead, "
          f"neighbors: {datos['modo_vecinos']}   Device: {device}")
    for p in ("train", "val", "test"):
        print(f"{p:5s} sequences: {datos['X_' + p].shape}")
    # To try a different configuration in a single run, pass e.g.
    #   entrenar_y_evaluar(datos, config={"pasos_loss": "ultimo", "ruido_entradas": 0.1})
    res = entrenar_y_evaluar(datos)
    graficar(datos, res)
