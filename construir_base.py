"""
Build the clean hourly SIMA database (2020-2024) from the raw Excel files in 'Raw Data/'.

The raw files come in different layouts and with timing problems. This script:
  * reads the four usable sources and maps every station to a canonical name,
  * fixes time offsets (shifted stations in the ITESM file, daylight saving time at
    SURESTE2),
  * picks one source per period and fills gaps from the ITESM file,
  * applies quality control (physical ranges, PM2.5 > PM10, sudden jumps, stuck sensors).

Outputs (in 'Base de datos/'):
  SIMA_2020_2024.xlsx       one sheet per station + notes and quality-control sheets
  SIMA_2020_2024_largo.csv  long format (station, timestamp, variables)

Usage: python construir_base.py
"""

# =====================================================================================
# 0. IMPORTS AND CONSTANTS
# =====================================================================================
import datetime
import os

import numpy as np
import pandas as pd
import openpyxl

# ---- Paths ---------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "Raw Data")        # raw Excel files
OUT = os.path.join(BASE, "Base de datos")   # outputs

# ---- Reference lists and dictionaries ----------------------------------------------
# Variables, in the column order of the raw files.
VARS = ['CO', 'NO', 'NO2', 'NOX', 'O3', 'PM10', 'PM2.5', 'PRS', 'RAINF', 'RH', 'SO2', 'SR',
        'TOUT', 'WSR', 'WDR']

# Output column names with units.
UNITS = {'CO': 'CO (ppm)', 'NO': 'NO (ppb)', 'NO2': 'NO2 (ppb)', 'NOX': 'NOX (ppb)',
         'O3': 'O3 (ppb)', 'PM10': 'PM10 (ug/m3)', 'PM2.5': 'PM2.5 (ug/m3)',
         'PRS': 'PRS (mmHg)', 'RAINF': 'RAINF (mm/h)', 'RH': 'RH (%)', 'SO2': 'SO2 (ppb)',
         'SR': 'SR (kW/m2)', 'TOUT': 'TOUT (ºC)', 'WSR': 'WSR (km/h)', 'WDR': 'WDR (azimutal)'}

# Canonical station names.
STATIONS = ['CENTRO', 'NORESTE', 'NORESTE2', 'NORESTE3', 'NOROESTE', 'NOROESTE2', 'NOROESTE3',
            'NORTE', 'NORTE2', 'SUR', 'SURESTE', 'SURESTE2', 'SURESTE3', 'SUROESTE', 'SUROESTE2']

# Sheet-name abbreviations used in the 2024 file.
ABBR = {'SE': 'SURESTE', 'NE': 'NORESTE', 'CE': 'CENTRO', 'NO': 'NOROESTE', 'SO': 'SUROESTE',
        'NO2': 'NOROESTE2', 'NTE': 'NORTE', 'NE2': 'NORESTE2', 'SE2': 'SURESTE2',
        'SO2': 'SUROESTE2', 'SE3': 'SURESTE3', 'SUR': 'SUR', 'NTE2': 'NORTE2',
        'NE3': 'NORESTE3', 'NO3': 'NOROESTE3'}

# Station metadata: name, abbreviation, site, municipality, latitude, longitude.
META = [
    ('CENTRO', 'CE', 'Obispado', 'Monterrey', 25.67602, -100.335847),
    ('NORESTE', 'NE', 'San Nicolás', 'San Nicolás de los Garza', 25.74543, -100.25502),
    ('NORESTE2', 'NE2', 'Apodaca', 'Apodaca', 25.77722, -100.188055),
    ('NORESTE3', 'NE3', 'Pesquería', 'Pesquería', 25.791343, -100.078176),
    ('NOROESTE', 'NO', 'San Bernabé', 'Monterrey', 25.75712, -100.365974),
    ('NOROESTE2', 'NO2', 'García', 'García', 25.783331, -100.585833),
    ('NOROESTE3', 'NO3', 'Misión San Juan', 'García', 25.785307, -100.463958),
    ('NORTE', 'NTE', 'Escobedo', 'Escobedo', 25.80194, -100.343056),
    ('NORTE2', 'NTE2', 'Universidad', 'San Nicolás de los Garza', 25.729787, -100.310028),
    ('SUR', 'SUR', 'Pueblo Serena / Prepa ITESM', 'Monterrey', 25.575383, -100.249371),
    ('SURESTE', 'SE', 'La Pastora (Tec NL)', 'Guadalupe', 25.66827, -100.24958),
    ('SURESTE2', 'SE2', 'Juárez', 'Juárez', 25.64611, -100.095555),
    ('SURESTE3', 'SE3', 'Cadereyta', 'Cadereyta Jiménez', 25.60087, -99.995334),
    ('SUROESTE', 'SO', 'Santa Catarina', 'Santa Catarina', 25.675356, -100.460037),
    ('SUROESTE2', 'SO2', 'San Pedro', 'San Pedro Garza García', 25.66528, -100.412778),
]


# =====================================================================================
# 1. READING THE RAW EXCEL FILES
# =====================================================================================

def canon(s):
    """Map any spelling of a station name to its canonical name (or None)."""
    s = str(s).strip().upper().replace(' ', '')
    if s in STATIONS:
        return s
    return ABBR.get(s)


def to_num(df):
    """Convert every cell to a number; anything else (e.g. 'NULL') becomes NaN."""
    return df.astype(object).where(df.astype(str).ne('NULL')).apply(pd.to_numeric, errors='coerce')


def read_by_sheet(fname):
    """Read a workbook with one sheet per station into one long table."""
    xl = pd.ExcelFile(os.path.join(RAW, fname))
    out = []

    for sh in xl.sheet_names:
        st = canon(sh)
        if st is None:
            continue

        df = xl.parse(sh)

        if df.shape[1] < 16:
            continue

        df = df.iloc[:, :16]
        df.columns = ['date'] + VARS

        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])

        df[VARS] = to_num(df[VARS])
        df['station'] = st
        out.append(df)

    return pd.concat(out, ignore_index=True)


def read_wide(fname):
    """Read the ITESM workbook (all stations side by side) into one long table."""
    ws = openpyxl.load_workbook(os.path.join(RAW, fname), read_only=True, data_only=True).worksheets[0]

    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[0]
    data = rows[3:]

    blocks = []
    i = 1
    while i < len(hdr):
        st = canon(hdr[i]) if hdr[i] else None
        if st:
            blocks.append((st, i))
            i += 16
        else:
            i += 1

    dates = [r[0] if isinstance(r[0], datetime.datetime) else pd.NaT for r in data]

    out = []
    for st, c in blocks:
        df = to_num(pd.DataFrame([r[c:c + 15] for r in data], columns=VARS))
        df.insert(0, 'date', dates)
        df['station'] = st
        out.append(df.dropna(subset=['date']))
    return pd.concat(out, ignore_index=True)


# =====================================================================================
# 2. ASSEMBLY: FIX TIMESTAMPS AND CHOOSE A SOURCE FOR EACH PERIOD
# =====================================================================================

# Hours added to each station of the ITESM file (verified against the other files).
ITESM_SHIFT = {'NORESTE3': 1, 'SUR': 1, 'NOROESTE3': -1}
# From May 2024 the ITESM file has a different offset (up to 2 h), so it is only used before
# this date.
ITESM_OK_UNTIL = '2024-04-01'

# Periods in which the SURESTE2 logger ran on daylight saving time (1 h is subtracted).
DST_FIX = {'SURESTE2': [('2020-04-05 03:00', '2020-10-25 01:00'),
                        ('2021-04-11 02:00', '2021-10-31 01:00'),
                        ('2022-04-03 03:00', '2022-05-09 05:00')]}

# Official DST periods in Monterrey, in standard time (for the wall-clock column).
HORARIO_VERANO = [('2020-04-05 02:00', '2020-10-25 01:00'),
                  ('2021-04-04 02:00', '2021-10-31 01:00'),
                  ('2022-04-03 02:00', '2022-10-30 01:00')]


def hora_reloj(idx):
    """Convert standard time (UTC-6) to Monterrey wall-clock time (DST until 2022)."""
    idx = pd.DatetimeIndex(idx)
    add = np.zeros(len(idx), dtype=bool)
    for a, b in HORARIO_VERANO:
        add |= (idx >= a) & (idx < b)
    return idx + pd.to_timedelta(add.astype(int), unit='h')


def fix_dst(df):
    """Shift SURESTE2 back 1 h in the periods its logger used daylight saving time."""
    df = df.copy()
    df['_shifted'] = False
    for st, wins in DST_FIX.items():
        for a, b in wins:
            m = (df.station == st) & (df.date >= a) & (df.date < b)
            df.loc[m, 'date'] -= pd.Timedelta(hours=1)
            df.loc[m, '_shifted'] = True
    df = df.sort_values('_shifted', ascending=False).drop_duplicates(['station', 'date'])
    return df.drop(columns='_shifted').sort_values(['station', 'date'])


def build():
    """Read the usable sources, fix their timing and build a full hourly table per station."""
    print('Leyendo 2020_2021 ...')
    A = read_by_sheet('DATOS HISTÓRICOS 2020_2021_TODAS ESTACIONES.xlsx')
    print('Leyendo 2022_2023 ...')
    C = read_by_sheet('DATOS HISTÓRICOS 2022_2023_TODAS ESTACIONES.xlsx')
    print('Leyendo 2023_2024 ITESM ...')
    D = read_wide('DATOS HISTÓRICOS 2023_2024_TODAS ESTACIONES_ITESM.xlsx')
    print('Leyendo 2024 ...')
    E = read_by_sheet('DATOS HISTÓRICOS 2024_TODAS ESTACIONES.xlsx')

    # --- Timestamp corrections ---
    A = fix_dst(A)
    C = fix_dst(C)
    D['date'] = D['date'] + pd.to_timedelta(D['station'].map(ITESM_SHIFT).fillna(0), unit='h')
    D = D[D.date < ITESM_OK_UNTIL]

    A['fuente'] = '2020_2021'
    C['fuente'] = '2022_2023'
    D['fuente'] = '2023_2024_ITESM'
    E['fuente'] = '2024'

    # --- Source used in each period ---
    A = A[A.date < '2022-01-01']
    C = C[(C.date >= '2022-01-01') & (C.date < '2023-08-18')]
    E = E[E.date >= '2024-01-01']
    D_hueco = D[(D.date >= '2023-08-18') & (D.date < '2024-01-01')]
    primary = pd.concat([A, C, D_hueco, E])
    primary = primary.drop_duplicates(['station', 'date'])

    # --- Complete hourly grid ---
    idx = pd.date_range('2020-01-01 00:00', '2024-12-31 23:00', freq='h')

    full = {}
    filled = 0
    for st in STATIONS:
        p = primary[primary.station == st].set_index('date')[VARS].reindex(idx)

        d = D[D.station == st].drop_duplicates('date').set_index('date')[VARS].reindex(idx)
        win = (idx >= '2023-01-01') & (idx < ITESM_OK_UNTIL)
        before = p.notna().sum().sum()
        p.loc[win] = p.loc[win].combine_first(d.loc[win])
        filled += p.notna().sum().sum() - before
        full[st] = p

    print(f'Valores rellenados desde ITESM: {filled}')
    return full, filled


# =====================================================================================
# 3. QUALITY CONTROL
# =====================================================================================
# Physically plausible range (min, max) of each variable.
RANGES = {'CO': (0, 50), 'NO': (0, 1000), 'NO2': (0, 1000), 'NOX': (0, 1500), 'O3': (0, 300),
          'PM10': (0, 1000), 'PM2.5': (0, 1000), 'PRS': (600, 800), 'RAINF': (0, 150),
          'RH': (0, 100), 'SO2': (0, 500), 'SR': (0, 1.5), 'TOUT': (-15, 50),
          'WSR': (0, 150), 'WDR': (0, 360)}
STUCK_HOURS = 24                 # identical value for >= 24 h in a row -> stuck sensor
STUCK_EXEMPT = {'RAINF', 'SR'}   # may legitimately stay at 0 for hours (no rain / night)


def clean(df):
    """Quality-control one station's table; return it with a log of removed values."""
    log = {}

    def drop(mask, var, reason):
        """Set `var` to NaN where `mask` is True and log how many values were removed."""
        n = int((mask & df[var].notna()).sum())
        if n:
            log[(var, reason)] = log.get((var, reason), 0) + n
        df.loc[mask, var] = np.nan

    df.loc[(df.SR < 0) & (df.SR > -0.05), 'SR'] = 0

    for v, (lo, hi) in RANGES.items():
        drop((df[v] < lo) | (df[v] > hi), v, 'fuera de rango físico / -9999')

    drop(df['PM2.5'] > df['PM10'], 'PM2.5', 'PM2.5 > PM10')

    drop(df['TOUT'].diff().abs() > 10, 'TOUT', 'salto > 10 °C en 1 h')
    drop(df['PRS'].diff().abs() > 10, 'PRS', 'salto > 10 mmHg en 1 h')

    for v in VARS:
        if v in STUCK_EXEMPT:
            continue
        s = df[v]
        grp = (s != s.shift()).cumsum()
        run = s.groupby(grp).transform('size')
        drop(s.notna() & (run >= STUCK_HOURS), v, f'valor repetido >= {STUCK_HOURS} h')

    return df, log


# =====================================================================================
# 4. OUTPUT: EXCEL AND CSV
# =====================================================================================
def main():
    """Run the whole process and write the Excel and CSV outputs."""
    os.makedirs(OUT, exist_ok=True)

    full, filled = build()

    # --- Cleaning and quality-control tables ---
    logs = []
    comp = []
    for st, df in full.items():
        df, log = clean(df)
        full[st] = df
        logs += [(st, v, r, n) for (v, r), n in log.items()]

        c = df.notna().groupby(df.index.year).mean().mul(100).round(1)
        c.insert(0, 'Año', c.index)
        c.insert(0, 'Estación', st)
        comp.append(c)

    logs = pd.DataFrame(logs, columns=['Estación', 'Variable', 'Motivo', 'Valores removidos'])
    comp = pd.concat(comp).rename(columns=UNITS)

    # --- "Estaciones" sheet ---
    meta = pd.DataFrame(META, columns=['Estación', 'Abreviatura', 'Nombre', 'Municipio',
                                       'Latitud', 'Longitud'])
    meta['Primer dato'] = [full[s].dropna(how='all').index.min() for s in meta['Estación']]
    meta['Último dato'] = [full[s].dropna(how='all').index.max() for s in meta['Estación']]

    # --- "Fuentes_y_limpieza" sheet (notes) ---
    notas = pd.DataFrame({'Nota': [
        'Base horaria del SIMA (Nuevo León), 2020-01-01 00:00 a 2024-12-31 23:00. Malla horaria completa: las horas sin dato quedan vacías (NaN), no se interpola.',
        'Fuentes por periodo: 2020-2021 -> "2020_2021_TODAS ESTACIONES"; 2022-01-01 a 2023-08-17 -> "2022_2023_TODAS ESTACIONES"; 2023-08-18 a 2023-12-31 -> "2023_2024_ITESM"; 2024 -> "2024_TODAS ESTACIONES".',
        f'Huecos de 2023 y ene-mar 2024 se rellenaron con el archivo ITESM ({filled} valores).',
        'NO se usó "2021_Contaminante": desde abril-2021 está desfasado 1 h respecto al de 2020_2021 y en sept-2021 tiene horas duplicadas.',
        'Archivo ITESM: NORESTE3 y SUR venían atrasados 1 h y NOROESTE3 adelantado 1 h (se corrigió). Desde abr/may-2024 trae otro desfase de hasta 2 h, por eso ese tramo no se usa (2024 sale del archivo de 2024).',
        'El archivo "2025_TODAS ESTACIONES" no contiene datos medidos (solo notas y coordenadas): la base termina en 2024.',
        'Hora: todo está en hora estándar del centro (UTC-6), sin horario de verano, que es como registra el SIMA. Se verificó con el ciclo de radiación solar y comparando cada estación contra el resto de la red, mes por mes.',
        '"Fecha y hora" está en UTC-6 fijo (úsala para el modelo: sin huecos ni horas repetidas). "Hora de reloj (Monterrey)" es la hora que marcaban los relojes: igual a "Fecha y hora" salvo en horario de verano (05-abr a 25-oct-2020, 04-abr a 31-oct-2021, 03-abr a 30-oct-2022), donde es +1 h. Por eso en esa columna se salta una hora en abril y se repite la 01:00 en octubre.',
        'Excepción corregida: SURESTE2 (Juárez) sí registró en horario de verano (adelantada 1 h) del 05-abr al 25-oct-2020, del 11-abr al 31-oct-2021 y del 03-abr al 09-may-2022; se le restó 1 h en esos periodos.',
        'Limpieza (se vuelven vacíos): -9999 y valores fuera de rango físico; PM2.5 > PM10 (marcado como incorrecto en INFO_DATOS); saltos > 10 °C o > 10 mmHg en 1 h (reglas SIMA); valores idénticos por >= 24 h seguidas (sensor pegado; no aplica a RAINF ni SR). SR negativo pequeño (ruido nocturno) -> 0.',
        'Se conservan PM10 > 900 ug/m3: según INFO_DATOS pueden ser válidos (fiestas decembrinas, inversiones térmicas).',
        'Detalle por estación y variable en la hoja Valores_removidos; % de horas con dato por año en Completitud.',
        'Advertencias que no se corrigieron: NOROESTE sin equipo desde la tormenta de 2023; NOROESTE2 casi sin datos desde 2023; NOROESTE3 empieza en dic-2022; NORESTE3 sin PM2.5; NORTE con RH muy bajo (~13 %) en 2024; SR con un offset nocturno (~0.16) en CENTRO y NORESTE2 durante 2020-2021.',
        'Generado con construir_base.py (en la carpeta ML).',
    ]})

    # --- Excel file ---
    xlsx = os.path.join(OUT, 'SIMA_2020_2024.xlsx')
    print('Escribiendo', xlsx)

    try:
        import xlsxwriter  # noqa: F401
        engine = 'xlsxwriter'
    except ImportError:
        engine = 'openpyxl'

    with pd.ExcelWriter(xlsx, engine=engine, datetime_format='yyyy-mm-dd hh:mm') as w:
        notas.to_excel(w, sheet_name='Fuentes_y_limpieza', index=False)
        meta.to_excel(w, sheet_name='Estaciones', index=False)
        comp.to_excel(w, sheet_name='Completitud', index=False)
        logs.to_excel(w, sheet_name='Valores_removidos', index=False)

        for st in STATIONS:
            df = full[st].rename(columns=UNITS)
            df.index.name = 'Fecha y hora'
            df = df.reset_index()
            df.insert(1, 'Hora de reloj (Monterrey)', hora_reloj(df['Fecha y hora']))
            df.to_excel(w, sheet_name=st, index=False)

        for name, ws in w.sheets.items():
            wide = 160 if name == 'Fuentes_y_limpieza' else 18
            if engine == 'xlsxwriter':
                ws.freeze_panes(1, 0)
                ws.set_column(0, 0, wide)
                ws.set_column(1, 1, 24 if name in STATIONS else 14)
                ws.set_column(2, 17, 14)
            else:
                ws.freeze_panes = 'A2'
                ws.column_dimensions['A'].width = wide

    # --- Long-format CSV ---
    long = pd.concat({st: d.rename(columns=UNITS) for st, d in full.items()},
                     names=['Estacion', 'Fecha y hora']).reset_index()
    long.insert(2, 'Hora de reloj (Monterrey)', hora_reloj(long['Fecha y hora']))
    csv = os.path.join(OUT, 'SIMA_2020_2024_largo.csv')
    long.to_csv(csv, index=False)
    print('Listo:', xlsx, csv)


# =====================================================================================
# ENTRY POINT
# =====================================================================================
if __name__ == '__main__':
    main()
