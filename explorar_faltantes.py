"""
Explore missing data and test gap-filling methods.

Prints the share of missing hours per station and variable, and saves to
'Base de datos/faltantes/':
  01_heatmap_<var>.png    missing data per station and month
  02_barcode_<st>.png     missing hours of one station, all variables
  03_gaps_<var>.png       missing hours split by gap length
  04_imputation_test.png  error of each filling method vs gap length

The imputation test hides real values, fills them with each method and measures the
error against the hidden truth.

Usage: python explorar_faltantes.py
"""

# =====================================================================================
# PART 0. IMPORTS AND SETTINGS
# =====================================================================================
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                # the usual plotting interface ("plt")
from matplotlib.colors import ListedColormap  # build a colormap from a list of colors

# ---- Settings you can change ----------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))          # folder of this script
CSV = os.path.join(BASE, "Base de datos", "SIMA_2020_2024_largo.csv")
OUT = os.path.join(BASE, "Base de datos", "faltantes")      # where figures are saved
HEATMAP_VAR = "O3 (ppb)"          # variable for figures 1 and 3
BARCODE_STATION = "CENTRO"        # station for figure 2
TEST_STATION = "CENTRO"           # station for the imputation test (figure 4)
# Variables used in the imputation test.
TEST_VARS = ["O3 (ppb)", "PM10 (ug/m3)", "TOUT (ºC)"]
GAP_LENGTHS = [1, 3, 6, 12, 24, 72, 168]   # gap lengths to test, in hours (168 h = 1 week)

# ---- Chart style ------------------------------------------------------------------------
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 150,
})


# =====================================================================================
# PART 1. LOAD AND RESHAPE
# =====================================================================================
def load():
    """Reads the long CSV produced by construir_base.py."""
    d = pd.read_csv(CSV, parse_dates=["Fecha y hora"])
    variables = [c for c in d.columns if "(" in c and "reloj" not in c]
    return d, variables


def wide(d, var):
    """Long -> wide for ONE variable: one row per hour, one column per station."""
    return d.pivot(index="Fecha y hora", columns="Estacion", values=var)


# =====================================================================================
# PART 2. SUMMARY TABLE: % missing per station and variable
# =====================================================================================
def summary_table(d, variables):
    t = d.groupby("Estacion")[variables].apply(lambda g: g.isna().mean() * 100).round(0)
    print("\n% of missing hours, 2020-2024\n")
    print(t.to_string())
    return t


# =====================================================================================
# PART 3. FIGURES 1-3
# =====================================================================================
# ---- Figure 1: heatmap, % missing per station x month ---------------------------------
def fig_heatmap(d, var):
    W = wide(d, var)
    monthly = W.isna().resample("MS").mean().mul(100).T

    fig, ax = plt.subplots(figsize=(11, 4.6))

    im = ax.imshow(monthly.values, aspect="auto", cmap=ListedColormap(SEQ),
                   vmin=0, vmax=100, interpolation="nearest")

    ax.set_yticks(range(len(monthly.index)), monthly.index)
    jan = [i for i, m in enumerate(monthly.columns) if m.month == 1]
    ax.set_xticks(jan, [monthly.columns[i].year for i in jan])
    ax.set_title(f"Missing {var}: % of hours per month (darker = more missing)", loc="left")

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% missing")
    cb.outline.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.tight_layout()
    path = os.path.join(OUT, f"01_heatmap_{var.split()[0]}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ---- Figure 2: "barcode" of one station: every missing hour, every variable -----------
def fig_barcode(d, variables, station):
    g = d[d["Estacion"] == station].set_index("Fecha y hora")[variables]
    M = g.isna().T.values.astype(int)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["#f3f3f3", SEQ[5]]),
              interpolation="nearest")
    ax.set_yticks(range(len(variables)), [v.split()[0] for v in variables])
    years = g.index.year
    starts = [i for i in range(len(years)) if i == 0 or years[i] != years[i - 1]]
    ax.set_xticks(starts, [years[i] for i in starts])
    ax.set_title(f"{station}: each dark mark is a missing hour", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    path = os.path.join(OUT, f"02_barcode_{station}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ---- Figure 3: are the holes short or long? ---------------------------------------------
def gap_lengths(s):
    """Length (in hours) of every run of consecutive missing values in a Series."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    runs = isna.groupby(run_id).agg(["first", "size"])
    return runs.loc[runs["first"], "size"].values


# Gap-length buckets: (min hours, max hours, label).
BUCKETS = [(1, 1, "1 h"), (2, 6, "2-6 h"), (7, 24, "7-24 h"), (25, 168, "1-7 days"),
           (169, 10**9, "> 7 days")]


def fig_gaps(d, var):
    W = wide(d, var)
    rows = {}
    for st in W.columns:
        G = gap_lengths(W[st])
        rows[st] = [G[(G >= lo) & (G <= hi)].sum() / len(W) * 100 for lo, hi, _ in BUCKETS]
    t = pd.DataFrame(rows, index=[b[2] for b in BUCKETS]).T
    t = t.loc[t.sum(axis=1).sort_values().index]

    ramp = [SEQ[1], SEQ[2], SEQ[3], SEQ[5], SEQ[6]]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    left = np.zeros(len(t))
    for j, col in enumerate(t.columns):
        ax.barh(t.index, t[col], left=left, color=ramp[j], label=col,
                edgecolor="white", linewidth=1.5, height=0.7)
        left += t[col].values
    for y, total in enumerate(left):
        ax.text(total + 0.6, y, f"{total:.0f}%", va="center", color=TEXT2, fontsize=9)
    ax.set_xlabel("% of all hours that are missing")
    ax.set_title(f"Missing {var}, split by the length of the gap", loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(title="Gap length", frameon=False, loc="lower right")
    fig.tight_layout()
    path = os.path.join(OUT, f"03_gaps_{var.split()[0]}.png")
    fig.savefig(path)
    plt.close(fig)
    return path, t


# =====================================================================================
# PART 4. THE FOUR FILLING METHODS
# =====================================================================================

def fill_linear(y):
    """Straight line between the last real value before a gap and the first one after it."""
    return y.interpolate(method="time", limit_area="inside")


def fill_neighbors(W, station, train_rows):
    """Estimate a station from the OTHER stations at the same hour."""
    y = W[station]
    preds, weights = [], []
    for nb in W.columns:
        if nb == station:
            continue
        x = W[nb]
        ok = train_rows & y.notna() & x.notna()
        if ok.sum() < 2000:
            continue
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        if not np.isfinite(r) or r < 0.5:
            continue
        b, a = np.polyfit(x[ok], y[ok], 1)
        preds.append(a + b * x)
        weights.append(r ** 4)
    if not preds:
        return pd.Series(np.nan, index=y.index)

    P = pd.concat(preds, axis=1)
    w = np.array(weights)
    num = (P.fillna(0) * w).sum(axis=1)
    den = (P.notna() * w).sum(axis=1)
    return (num / den).where(den > 0)


def fill_neighbors_adjusted(y_masked, neighbor_estimate):
    """Neighbors + a correction so the filled stretch joins the real data smoothly."""
    error = (y_masked - neighbor_estimate).interpolate(method="time", limit_area="inside")
    return neighbor_estimate + error


def fill_climatology(y):
    """The 'typical' value: average of that station for that month and hour of the day."""
    return y.groupby([y.index.month, y.index.hour]).transform("mean")


# =====================================================================================
# PART 5. IMPUTATION TEST AND FIGURE 4
# =====================================================================================
def imputation_test(d, station, variables, gap_lengths_h, n_gaps=300, seed=0):
    """Hide real values, fill them with each method and measure the error (MAE)."""
    rng = np.random.default_rng(seed)
    results = []
    for var in variables:
        W = wide(d, var)
        y = W[station]
        observed = y.notna().values

        for L in gap_lengths_h:
            window_ok = pd.Series(observed).rolling(L + 2).sum().values == L + 2
            ends = np.where(window_ok)[0]
            starts = ends - L
            pick = rng.choice(starts, size=min(n_gaps, len(starts)), replace=False)
            hide = np.zeros(len(y), dtype=bool)
            for s in pick:
                hide[s:s + L] = True

            y_masked = y.copy()
            y_masked[hide] = np.nan
            W_masked = W.copy()
            W_masked[station] = y_masked
            train_rows = pd.Series(~hide, index=y.index)

            nb = fill_neighbors(W_masked, station, train_rows)
            methods = {
                "Linear interpolation": fill_linear(y_masked),
                "Neighbor stations": nb,
                "Neighbors + edge adjustment": fill_neighbors_adjusted(y_masked, nb),
                "Monthly-hourly average": fill_climatology(y_masked),
            }
            truth = y[hide]
            for name, est in methods.items():
                mae = (est[hide] - truth).abs().mean()
                results.append((var, L, name, mae, y.std()))
    return pd.DataFrame(results, columns=["variable", "gap_h", "method", "MAE", "std"])


def fig_imputation(res, station):
    variables = list(res["variable"].unique())
    fig, axes = plt.subplots(1, len(variables), figsize=(12, 4.2), sharex=True)
    names = list(res["method"].unique())
    for ax, var in zip(axes, variables):
        r = res[res["variable"] == var]
        for i, name in enumerate(names):
            rr = r[r["method"] == name]
            ax.plot(rr["gap_h"], rr["MAE"], color=SERIES[i], linewidth=2,
                    marker="o", markersize=5, label=name)
        std = r["std"].iloc[0]
        ax.axhline(std, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(1, std, " spread of the data (1 std)", color=TEXT2, fontsize=8, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks(GAP_LENGTHS, ["1h", "3h", "6h", "12h", "1d", "3d", "1w"])
        ax.minorticks_off()
        ax.set_title(var, loc="left")
        ax.set_xlabel("Length of the gap")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Mean absolute error (variable units)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"{station}: how wrong is each filling method? (lower is better)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = os.path.join(OUT, "04_imputation_test.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# =====================================================================================
# MAIN
# =====================================================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    d, variables = load()
    summary_table(d, variables)
    print("\nSaved:", fig_heatmap(d, HEATMAP_VAR))
    print("Saved:", fig_barcode(d, variables, BARCODE_STATION))
    path, t = fig_gaps(d, HEATMAP_VAR)
    print("Saved:", path)
    print("\nRunning the imputation test...")
    res = imputation_test(d, TEST_STATION, TEST_VARS, GAP_LENGTHS)
    print("Saved:", fig_imputation(res, TEST_STATION))
    table = res.pivot_table(index=["variable", "gap_h"], columns="method", values="MAE").round(2)
    print("\nMean absolute error by method and gap length:\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
