"""
=====================================================================================
 explorar_faltantes.py  -  How much data is missing, where, and how to fill it safely
=====================================================================================

WHAT THIS SCRIPT DOES
    1. Prints a table with the % of missing hours per station and variable.
    2. Saves 4 figures to 'Base de datos/faltantes/':
         01_heatmap_<var>.png   -> % missing per station and month (where/when are the holes?)
         02_barcode_<st>.png    -> every missing hour of one station, all variables
         03_gaps_<var>.png      -> are the holes many short ones or a few huge ones?
         04_imputation_test.png -> how wrong is each filling method, by gap length?
    3. Prints the numbers behind figure 4.

HOW TO RUN (inside your virtual environment, from the ML folder)
    python explorar_faltantes.py

THE IDEA BEHIND FIGURE 4 (the important one)
    You can't measure the error of a filled value where the truth is unknown.
    So we do the opposite: take hours where we DO know the value, hide them,
    fill them with each method, and compare against the real value we hid.
    This tells you, for each gap length, which method to trust and how much.

HOW THE FILE IS ORGANIZED
    PART 0. Imports and settings
    PART 1. Loading the data and reshaping it
    PART 2. Summary table
    PART 3. Figures 1-3 (where the data is missing and how long the gaps are)
    PART 4. The four filling methods
    PART 5. The imputation test and figure 4
    main()  runs everything in order

TWO PANDAS IDEAS USED EVERYWHERE HERE
    * "Long" vs "wide" tables. The CSV is LONG: one row per (station, hour), with a
      column saying which station it is. For comparing stations hour by hour it's
      easier to have it WIDE: one row per hour and one COLUMN per station.
      df.pivot(...) converts long -> wide (see wide() below).
    * A DatetimeIndex. When the row labels (the index) are dates, pandas can do
      time-aware things: group by month (resample), pick the month or hour of each
      row (index.month, index.hour), interpolate using real time distances, etc.
"""

# =====================================================================================
# PART 0. IMPORTS AND SETTINGS
# =====================================================================================
import os

import numpy as np
import pandas as pd
import matplotlib
# matplotlib can draw to a window or to files. "Agg" is the files-only backend: it works
# even without a screen (e.g. on a server) and avoids windows popping up. It must be
# chosen BEFORE importing pyplot.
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
TEST_VARS = ["O3 (ppb)", "PM10 (ug/m3)", "TOUT (ºC)"]
GAP_LENGTHS = [1, 3, 6, 12, 24, 72, 168]   # gap lengths to test, in hours (168 h = 1 week)

# ---- Chart style ------------------------------------------------------------------------
# Colors come from a palette checked for color-blind safety:
#   SERIES = 4 distinct hues, always used in this order (one per filling method).
#   SEQ    = one blue from light to dark, for "more/less" (heatmap and gap lengths).
# Text uses neutral grays, never the series colors, so it stays readable.
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# plt.rcParams is matplotlib's global settings dictionary. Changing it once here
# styles every figure the script makes (font size, colors, which axis borders to show...).
#   axes.spines.top/right = False -> hide the top and right borders of each plot (less clutter)
#   figure.dpi = 150              -> resolution of the saved PNGs (dots per inch)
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
    # parse_dates=[col] converts that column from text to real datetimes while reading.
    # Without it, '2020-01-01 00:00:00' would just be a string and we couldn't group by month.
    d = pd.read_csv(CSV, parse_dates=["Fecha y hora"])
    # The measurement columns are the ones with units in parentheses, e.g. "O3 (ppb)".
    # "Hora de reloj (Monterrey)" also has parentheses but is a date, so we exclude it.
    variables = [c for c in d.columns if "(" in c and "reloj" not in c]
    return d, variables


def wide(d, var):
    """Long -> wide for ONE variable: one row per hour, one column per station.

    d.pivot(index=..., columns=..., values=...):
      index   -> what becomes the rows        (each hour)
      columns -> what becomes the columns     (each station)
      values  -> what goes in the cells       (the measurement of `var`)
    Result: a table where W['CENTRO'] is CENTRO's series and W.loc[some_hour] is
    that hour at every station. The index is a DatetimeIndex (the hours).
    """
    return d.pivot(index="Fecha y hora", columns="Estacion", values=var)


# =====================================================================================
# PART 2. SUMMARY TABLE: % missing per station and variable
# =====================================================================================
def summary_table(d, variables):
    # d.groupby('Estacion') splits the table into one piece per station.
    # [variables] keeps only the measurement columns.
    # .apply(f) runs f on each piece and stacks the results into a table:
    #   g.isna()         -> same shape as g, True where a value is missing
    #   .mean()          -> per column, the mean of True/False = fraction of True
    #   * 100            -> as a percentage
    # .round(0) rounds to whole numbers for readability.
    t = d.groupby("Estacion")[variables].apply(lambda g: g.isna().mean() * 100).round(0)
    print("\n% of missing hours, 2020-2024\n")
    print(t.to_string())   # to_string() prints the whole table instead of a shortened view
    return t


# =====================================================================================
# PART 3. FIGURES 1-3
# =====================================================================================
# ---- Figure 1: heatmap, % missing per station x month ---------------------------------
def fig_heatmap(d, var):
    W = wide(d, var)
    # W.isna()              -> True/False table (rows = hours, columns = stations)
    # .resample("MS")       -> group the ROWS by calendar month. Works only because the
    #                          index is a DatetimeIndex. "MS" = "month start" (each group
    #                          is labeled with the 1st of the month). Others: "D" day, "W" week.
    # .mean()               -> per month and station: fraction of hours that are missing
    # .mul(100)             -> same as * 100, written as a method so it chains nicely
    # .T                    -> transpose: now rows = stations, columns = months (for the image)
    monthly = W.isna().resample("MS").mean().mul(100).T

    # plt.subplots(figsize=(width, height)) creates a figure (the canvas) and one "axes"
    # (the plotting area). We draw on `ax` and save `fig`. Sizes are in inches.
    fig, ax = plt.subplots(figsize=(11, 4.6))

    # ax.imshow(matrix) draws a 2D array as an image: each cell becomes a colored square.
    #   aspect="auto"           -> stretch cells to fill the plot (otherwise squares)
    #   cmap                    -> the colormap: which color represents which value
    #   vmin/vmax               -> the values mapped to the lightest/darkest color (0%-100%)
    #   interpolation="nearest" -> sharp cells, no blurring between them
    im = ax.imshow(monthly.values, aspect="auto", cmap=ListedColormap(SEQ),
                   vmin=0, vmax=100, interpolation="nearest")

    # Tick labels: set_yticks(positions, labels). The image's rows are numbered 0..n-1,
    # so we put a station name at each row number.
    ax.set_yticks(range(len(monthly.index)), monthly.index)
    # For the x axis, a label on every month would be unreadable: label only Januaries.
    jan = [i for i, m in enumerate(monthly.columns) if m.month == 1]
    ax.set_xticks(jan, [monthly.columns[i].year for i in jan])
    ax.set_title(f"Missing {var}: % of hours per month (darker = more missing)", loc="left")

    # fig.colorbar(im, ...) adds the color scale next to the image.
    #   fraction / pad -> width of the bar and its distance from the plot
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% missing")
    cb.outline.set_visible(False)
    for s in ax.spines.values():         # spines = the 4 borders of the plot; hide them
        s.set_visible(False)

    fig.tight_layout()                   # adjusts margins so labels don't get cut off
    path = os.path.join(OUT, f"01_heatmap_{var.split()[0]}.png")
    fig.savefig(path)                    # writes the PNG
    plt.close(fig)                       # frees memory (important when making many figures)
    return path


# ---- Figure 2: "barcode" of one station: every missing hour, every variable -----------
def fig_barcode(d, variables, station):
    # Filter one station, use the date as index, keep the measurement columns.
    g = d[d["Estacion"] == station].set_index("Fecha y hora")[variables]
    # .isna().T  -> rows = variables, columns = hours
    # .values    -> the underlying numpy array (imshow wants an array, not a DataFrame)
    # .astype(int) -> True/False becomes 1/0, so the 2-color colormap can paint it
    M = g.isna().T.values.astype(int)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    # A colormap with only 2 colors: 0 (present) = light gray, 1 (missing) = dark blue.
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["#f3f3f3", SEQ[5]]),
              interpolation="nearest")
    ax.set_yticks(range(len(variables)), [v.split()[0] for v in variables])
    # One x label at the first hour of each year: the positions where the year changes.
    years = g.index.year                 # .year works on a DatetimeIndex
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
    """Length (in hours) of every run of consecutive missing values in a Series.

    Example: s = [5, NaN, NaN, 7, NaN, 3]
      isna           = [F, T, T, F, T, F]
      isna.shift()   = [NaN, F, T, T, F, T]  the same series moved down one row
      isna != shift  = [T, T, F, T, T, T]    True where a new run STARTS
      .cumsum()      = [1, 2, 2, 3, 4, 5]    running total = a run number for each row
    Then we group rows by run number and, for each run, ask:
      "first" -> is this run made of missing values? (all rows in a run are equal)
      "size"  -> how many rows does it have?
    Keeping only the missing runs gives their lengths: [2, 1].
    """
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    # .agg(["first", "size"]) computes several summaries per group at once and returns
    # a small table with one column per summary.
    runs = isna.groupby(run_id).agg(["first", "size"])
    # runs.loc[rows, column]: rows where "first" is True (missing runs), column "size".
    return runs.loc[runs["first"], "size"].values


# (min hours, max hours, label) for each gap-length bucket
BUCKETS = [(1, 1, "1 h"), (2, 6, "2-6 h"), (7, 24, "7-24 h"), (25, 168, "1-7 days"),
           (169, 10**9, "> 7 days")]


def fig_gaps(d, var):
    W = wide(d, var)
    rows = {}
    for st in W.columns:
        G = gap_lengths(W[st])           # numpy array with the length of each gap
        # For each bucket: total missing hours in gaps of that length, as a % of ALL
        # hours. G[(G >= lo) & (G <= hi)] is a numpy boolean mask (same idea as in pandas).
        rows[st] = [G[(G >= lo) & (G <= hi)].sum() / len(W) * 100 for lo, hi, _ in BUCKETS]
    # Build a table: rows = buckets, columns = stations; .T flips it to stations x buckets.
    t = pd.DataFrame(rows, index=[b[2] for b in BUCKETS]).T
    # Sort stations by total % missing (t.sum(axis=1) = sum across each row).
    # With barh, the first row is drawn at the bottom, so the worst station ends up on top.
    t = t.loc[t.sum(axis=1).sort_values().index]

    ramp = [SEQ[1], SEQ[2], SEQ[3], SEQ[5], SEQ[6]]   # short gaps light -> long gaps dark
    fig, ax = plt.subplots(figsize=(9, 5.2))
    # A STACKED horizontal bar chart: draw one bucket at a time, each starting where the
    # previous one ended. `left` keeps track of where each bar currently ends.
    left = np.zeros(len(t))
    for j, col in enumerate(t.columns):
        # ax.barh(y, width, left=start) draws horizontal bars.
        #   edgecolor="white", linewidth -> a thin white gap between stacked segments
        ax.barh(t.index, t[col], left=left, color=ramp[j], label=col,
                edgecolor="white", linewidth=1.5, height=0.7)
        left += t[col].values
    # ax.text(x, y, text) writes the total at the end of each bar.
    for y, total in enumerate(left):
        ax.text(total + 0.6, y, f"{total:.0f}%", va="center", color=TEXT2, fontsize=9)
    ax.set_xlabel("% of all hours that are missing")
    ax.set_title(f"Missing {var}, split by the length of the gap", loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)   # light vertical guide lines
    ax.set_axisbelow(True)                         # grid behind the bars, not on top
    ax.legend(title="Gap length", frameon=False, loc="lower right")
    fig.tight_layout()
    path = os.path.join(OUT, f"03_gaps_{var.split()[0]}.png")
    fig.savefig(path)
    plt.close(fig)
    return path, t


# =====================================================================================
# PART 4. THE FOUR FILLING METHODS
# =====================================================================================
# Each one receives series with holes (NaN) and returns an estimate for every hour.
# We only care about the estimate inside the holes.

def fill_linear(y):
    """Straight line between the last real value before a gap and the first one after it.

    y.interpolate(method="time") fills NaNs with a straight line, using the real time
    distance between rows (method="linear" would just count rows; the same here since our
    rows are evenly spaced every hour, but "time" is the safer habit).
    limit_area="inside" -> only fill holes that have real data on BOTH sides
    (it won't invent values at the very start or end of the series).
    Other useful option: limit=N -> fill at most N consecutive NaNs.
    """
    return y.interpolate(method="time", limit_area="inside")


def fill_neighbors(W, station, train_rows):
    """Estimate a station from the OTHER stations at the same hour.

    For each other station (neighbor), fit a straight line  y = a + b*x
    (x = neighbor's value, y = target station's value) using only training rows.
    Neighbors with correlation < 0.5 are ignored (they don't help).
    The final estimate is a weighted average of what each AVAILABLE neighbor predicts;
    better correlated neighbors weigh more (weight = r^4, so 0.9 counts ~2.6x more than 0.7).
    """
    y = W[station]
    preds, weights = [], []
    for nb in W.columns:
        if nb == station:
            continue
        x = W[nb]
        # Rows usable to fit the line: training rows where both stations have data.
        ok = train_rows & y.notna() & x.notna()
        if ok.sum() < 2000:              # too little overlap to trust the fit
            continue
        # np.corrcoef(a, b) returns a 2x2 correlation matrix; [0, 1] is corr(a, b).
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        if not np.isfinite(r) or r < 0.5:
            continue
        # np.polyfit(x, y, 1) fits a polynomial of degree 1 (a line) by least squares and
        # returns its coefficients from the highest power down: [slope, intercept].
        b, a = np.polyfit(x[ok], y[ok], 1)
        preds.append(a + b * x)          # this neighbor's prediction for EVERY hour
        weights.append(r ** 4)
    if not preds:
        return pd.Series(np.nan, index=y.index)

    # pd.concat(list, axis=1) puts the Series side by side as columns:
    # P has one column per neighbor, one row per hour.
    P = pd.concat(preds, axis=1)
    w = np.array(weights)
    # Weighted average that IGNORES neighbors missing at that hour:
    #   numerator   = sum of (prediction * weight), treating missing predictions as 0
    #   denominator = sum of the weights of the neighbors that DO have data that hour
    # (P.fillna(0) * w) multiplies each column by its weight (numpy broadcasting:
    #  the 1D array w is applied column by column). .sum(axis=1) sums across each row.
    num = (P.fillna(0) * w).sum(axis=1)
    den = (P.notna() * w).sum(axis=1)
    # .where(cond) keeps values where cond is True and puts NaN elsewhere:
    # if no neighbor had data (den == 0), we return NaN instead of dividing by zero.
    return (num / den).where(den > 0)


def fill_neighbors_adjusted(y_masked, neighbor_estimate):
    """Neighbors + a correction so the filled stretch joins the real data smoothly.

    The neighbor estimate is usually a bit off in a consistent way (e.g. 3 ppb too high
    that day). We compute that error where we know the truth (just before and after the
    gap), interpolate it linearly across the gap, and add it back. So the fill follows the
    neighbors' SHAPE but starts and ends exactly at the real values.
    """
    error = (y_masked - neighbor_estimate).interpolate(method="time", limit_area="inside")
    return neighbor_estimate + error


def fill_climatology(y):
    """The 'typical' value: average of that station for that month and hour of the day.

    y.groupby([y.index.month, y.index.hour]) groups the hours by (month, hour) pairs,
    e.g. all 14:00 values of every July together.
    .transform("mean") computes the group mean and returns it on EVERY row of the group
    (same length as y), unlike .mean(), which returns one row per group.
    NaNs are ignored by the mean, so the holes get the group average.
    """
    return y.groupby([y.index.month, y.index.hour]).transform("mean")


# =====================================================================================
# PART 5. IMPUTATION TEST AND FIGURE 4
# =====================================================================================
def imputation_test(d, station, variables, gap_lengths_h, n_gaps=300, seed=0):
    """Hide real values, fill them with each method, measure the error.

    For each variable and gap length L:
      1. Pick n_gaps random stretches of L hours where the data is real, with a real
         hour right before and after (so the methods that use edges can work).
      2. Hide them (set to NaN).
      3. Fill with every method.
      4. Error = mean absolute difference between the fill and the hidden truth (MAE).
    """
    # np.random.default_rng(seed) creates a random-number generator. A fixed seed gives
    # the same "random" choices every run, so results are reproducible.
    rng = np.random.default_rng(seed)
    results = []
    for var in variables:
        W = wide(d, var)
        y = W[station]
        observed = y.notna().values      # numpy array of True/False

        for L in gap_lengths_h:
            # Find every place with L+2 consecutive real hours (edge + gap + edge):
            # .rolling(k).sum() is the sum of each window of k consecutive rows, so a
            # window of all-True sums to exactly k. The result at position i describes the
            # window ENDING at i.
            window_ok = pd.Series(observed).rolling(L + 2).sum().values == L + 2
            ends = np.where(window_ok)[0]          # np.where(mask)[0] = positions of True
            starts = ends - L                      # first hidden hour (skips the edge hour)
            # rng.choice(array, size, replace=False) picks without repetition.
            pick = rng.choice(starts, size=min(n_gaps, len(starts)), replace=False)
            hide = np.zeros(len(y), dtype=bool)
            for s in pick:
                hide[s:s + L] = True

            # Copies with the chosen hours hidden. We must copy: assigning NaN to `y`
            # directly would destroy the truth we want to compare against.
            y_masked = y.copy()
            y_masked[hide] = np.nan
            W_masked = W.copy()
            W_masked[station] = y_masked
            # The neighbor lines are fitted only on rows we did NOT hide. Otherwise the
            # method would "see" the answers while being tested (data leakage).
            train_rows = pd.Series(~hide, index=y.index)   # ~ flips True/False

            nb = fill_neighbors(W_masked, station, train_rows)
            methods = {
                "Linear interpolation": fill_linear(y_masked),
                "Neighbor stations": nb,
                "Neighbors + edge adjustment": fill_neighbors_adjusted(y_masked, nb),
                "Monthly-hourly average": fill_climatology(y_masked),
            }
            truth = y[hide]
            for name, est in methods.items():
                mae = (est[hide] - truth).abs().mean()    # mean absolute error
                # y.std() (standard deviation) is saved to compare errors with the
                # natural spread of the variable: an error close to 1 std is useless.
                results.append((var, L, name, mae, y.std()))
    return pd.DataFrame(results, columns=["variable", "gap_h", "method", "MAE", "std"])


def fig_imputation(res, station):
    variables = list(res["variable"].unique())   # .unique() = distinct values, in order
    # 1 row x N columns of plots. sharex=True -> all panels use the same x axis.
    fig, axes = plt.subplots(1, len(variables), figsize=(12, 4.2), sharex=True)
    names = list(res["method"].unique())
    for ax, var in zip(axes, variables):
        r = res[res["variable"] == var]
        for i, name in enumerate(names):
            rr = r[r["method"] == name]
            # ax.plot(x, y) draws a line; marker="o" adds a dot at each measured point.
            ax.plot(rr["gap_h"], rr["MAE"], color=SERIES[i], linewidth=2,
                    marker="o", markersize=5, label=name)
        # Reference line: the variable's standard deviation (a "useless" error level).
        std = r["std"].iloc[0]                    # .iloc[0] = first value, by position
        ax.axhline(std, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))   # dashed line
        ax.text(1, std, " spread of the data (1 std)", color=TEXT2, fontsize=8, va="bottom")
        # Log scale on x: 1h, 3h, ... 1 week are spread evenly instead of bunched at the left.
        ax.set_xscale("log")
        ax.set_xticks(GAP_LENGTHS, ["1h", "3h", "6h", "12h", "1d", "3d", "1w"])
        ax.minorticks_off()                       # hide the small extra ticks of log scales
        ax.set_title(var, loc="left")
        ax.set_xlabel("Length of the gap")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)                     # errors start at 0
    axes[0].set_ylabel("Mean absolute error (variable units)")
    # One shared legend for the whole figure, built from the first panel's lines.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"{station}: how wrong is each filling method? (lower is better)",
                 x=0.01, ha="left", fontweight="bold")
    # rect=(left, bottom, right, top) reserves the bottom 8% for the legend.
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = os.path.join(OUT, "04_imputation_test.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# =====================================================================================
# MAIN
# =====================================================================================
def main():
    os.makedirs(OUT, exist_ok=True)      # create the output folder if needed
    d, variables = load()
    summary_table(d, variables)
    print("\nSaved:", fig_heatmap(d, HEATMAP_VAR))
    print("Saved:", fig_barcode(d, variables, BARCODE_STATION))
    path, t = fig_gaps(d, HEATMAP_VAR)
    print("Saved:", path)
    print("\nRunning the imputation test...")
    res = imputation_test(d, TEST_STATION, TEST_VARS, GAP_LENGTHS)
    print("Saved:", fig_imputation(res, TEST_STATION))
    # pivot_table: like pivot, but can aggregate if there are repeated combinations.
    # Here it just rearranges the results: rows = (variable, gap length), columns = method.
    table = res.pivot_table(index=["variable", "gap_h"], columns="method", values="MAE").round(2)
    print("\nMean absolute error by method and gap length:\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
