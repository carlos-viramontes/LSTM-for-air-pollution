"""
=====================================================================================
 construir_base.py  —  Construye la base de datos horaria del SIMA (2020-2024)
=====================================================================================

¿QUÉ HACE ESTE SCRIPT?
    Lee los Excel "crudos" de la carpeta 'Raw Data/' (cada uno con un formato distinto),
    los junta en una sola base con el mismo formato, corrige problemas de horario,
    limpia valores imposibles y guarda el resultado en la carpeta 'Base de datos/':

      - SIMA_2020_2024.xlsx       -> una hoja por estación + hojas de notas y control de calidad
      - SIMA_2020_2024_largo.csv  -> todo en una sola tabla (formato "largo"), cómodo para ML

CÓMO CORRERLO (desde la terminal, estando dentro de la carpeta ML):
    python construir_base.py

CÓMO LEER ESTE ARCHIVO
    El código está dividido en 5 partes, en el mismo orden en que "fluyen" los datos:
      PARTE 0. Importar librerías y definir constantes (listas, diccionarios, rutas)
      PARTE 1. LECTURA:     funciones que abren cada tipo de Excel y lo dejan en un formato común
      PARTE 2. ENSAMBLADO:  juntar los archivos, corregir horas y escoger qué archivo usar cada año
      PARTE 3. LIMPIEZA:    quitar valores imposibles o sospechosos
      PARTE 4. SALIDA:      escribir el Excel y el CSV
    Al final, la línea `if __name__ == '__main__': main()` es la que arranca todo.

CONCEPTOS BÁSICOS QUE VAS A VER TODO EL TIEMPO (lee esto primero)
    * pandas (pd): la librería para trabajar con tablas en Python.
        - DataFrame: una tabla (filas y columnas), como una hoja de Excel.
              df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})   # tabla de 2 filas y 2 columnas
        - Series: UNA columna (o una fila) de un DataFrame.  df['a'] es una Series.
        - índice (index): las "etiquetas" de las filas. Aquí casi siempre es la fecha y hora,
          lo que permite hacer cosas como df.loc['2021-07-01'] para sacar un día completo.
        - NaN ("Not a Number"): así representa pandas un dato FALTANTE (celda vacía).
    * numpy (np): librería de cálculo numérico; pandas está construido encima de ella.
      Aquí la usamos sobre todo para np.nan (el valor faltante) y arreglos de True/False.
    * MÁSCARAS BOOLEANAS (muy importante): una comparación aplicada a una columna
      no da un solo True/False, sino una Series de True/False, uno por fila:
              df['O3'] > 100          ->  [False, True, False, ...]
      Esa Series sirve para FILTRAR filas:  df[df['O3'] > 100]   (solo las filas con O3 > 100)
      Se combinan con  &  (y),  |  (o),  ~  (no).  Cada condición va entre paréntesis:
              df[(df['O3'] > 100) & (df['TOUT'] < 20)]
    * .loc[filas, columnas]: para leer o ESCRIBIR una parte de la tabla.
              df.loc[df['O3'] < 0, 'O3'] = np.nan    # "donde O3 sea negativo, pon vacío"
    * Métodos encadenados: en pandas es común escribir varios pasos seguidos,
      df.paso1().paso2().paso3(). Se leen de izquierda a derecha: cada paso recibe
      el resultado del anterior.
"""

# =====================================================================================
# PARTE 0. IMPORTAR LIBRERÍAS Y DEFINIR CONSTANTES
# =====================================================================================
# `import` carga una librería para poder usar sus funciones.
# `import pandas as pd` significa: carga pandas y llámala "pd" (para escribir menos).
import datetime   # tipos de fecha/hora de Python (lo usamos para reconocer celdas con fecha)
import os         # funciones del sistema operativo: rutas de archivos, crear carpetas, etc.

import numpy as np
import pandas as pd
import openpyxl   # librería para leer/escribir Excel celda por celda

# ---- Rutas de carpetas ---------------------------------------------------------------
# __file__ es una variable especial: la ruta de ESTE archivo .py.
#   os.path.abspath(...)  -> la convierte en ruta completa, p. ej. /Users/carlos/Desktop/ML/construir_base.py
#   os.path.dirname(...)  -> se queda solo con la carpeta:      /Users/carlos/Desktop/ML
#   os.path.join(a, b)    -> une rutas con la diagonal correcta: /Users/carlos/Desktop/ML/Raw Data
# Así el script funciona sin importar desde dónde lo corras o en qué computadora esté.
BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "Raw Data")        # de aquí se leen los Excel originales
OUT = os.path.join(BASE, "Base de datos")   # aquí se guardan los resultados

# ---- Listas y diccionarios de referencia ----------------------------------------------
# Una LISTA guarda varios valores en orden:  [elemento0, elemento1, ...]
# Las 15 variables, en el mismo orden en que vienen en todos los Excel crudos:
VARS = ['CO', 'NO', 'NO2', 'NOX', 'O3', 'PM10', 'PM2.5', 'PRS', 'RAINF', 'RH', 'SO2', 'SR',
        'TOUT', 'WSR', 'WDR']

# Un DICCIONARIO relaciona una "llave" con un "valor":  {llave: valor, ...}
# Se consulta así:  UNITS['O3']  ->  'O3 (ppb)'
# Este traduce el nombre corto de cada variable al nombre final con unidades.
UNITS = {'CO': 'CO (ppm)', 'NO': 'NO (ppb)', 'NO2': 'NO2 (ppb)', 'NOX': 'NOX (ppb)',
         'O3': 'O3 (ppb)', 'PM10': 'PM10 (ug/m3)', 'PM2.5': 'PM2.5 (ug/m3)',
         'PRS': 'PRS (mmHg)', 'RAINF': 'RAINF (mm/h)', 'RH': 'RH (%)', 'SO2': 'SO2 (ppb)',
         'SR': 'SR (kW/m2)', 'TOUT': 'TOUT (ºC)', 'WSR': 'WSR (km/h)', 'WDR': 'WDR (azimutal)'}

# Nombre "oficial" (canónico) de las 15 estaciones. Cada Excel las nombra distinto
# ("SURESTE 3", "SE3", "SURESTE3"...), así que todo se traduce a estos nombres.
STATIONS = ['CENTRO', 'NORESTE', 'NORESTE2', 'NORESTE3', 'NOROESTE', 'NOROESTE2', 'NOROESTE3',
            'NORTE', 'NORTE2', 'SUR', 'SURESTE', 'SURESTE2', 'SURESTE3', 'SUROESTE', 'SUROESTE2']

# El archivo de 2024 usa abreviaturas como nombre de hoja; este diccionario las traduce.
ABBR = {'SE': 'SURESTE', 'NE': 'NORESTE', 'CE': 'CENTRO', 'NO': 'NOROESTE', 'SO': 'SUROESTE',
        'NO2': 'NOROESTE2', 'NTE': 'NORTE', 'NE2': 'NORESTE2', 'SE2': 'SURESTE2',
        'SO2': 'SUROESTE2', 'SE3': 'SURESTE3', 'SUR': 'SUR', 'NTE2': 'NORTE2',
        'NE3': 'NORESTE3', 'NO3': 'NOROESTE3'}

# Información de cada estación para la hoja "Estaciones". Es una lista de TUPLAS.
# Una tupla es como una lista pero entre paréntesis y no se puede modificar: (a, b, c)
# Orden de cada tupla: estación, abreviatura, nombre, municipio, latitud, longitud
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
# PARTE 1. LECTURA DE LOS EXCEL CRUDOS
# =====================================================================================
# Una FUNCIÓN es un bloque de código con nombre que se puede reutilizar:
#
#     def nombre(argumento):          <- "def" define la función; lo de adentro va indentado
#         ...hace algo con argumento...
#         return resultado            <- lo que la función entrega a quien la llamó
#
# Se usa así:  x = nombre(algo)
# El texto entre triples comillas justo debajo del "def" (docstring) describe qué hace.
#
# Hay dos formatos de Excel crudo, así que hay dos funciones de lectura:
#   read_by_sheet -> archivos con UNA HOJA POR ESTACIÓN (2020_2021, 2022_2023, 2024)
#   read_wide     -> archivo con TODAS las estaciones en una sola hoja, una junto a otra (ITESM)
# Ambas devuelven lo mismo: un DataFrame "largo" con columnas
#     date | CO | NO | ... | WDR | station
# es decir, una fila por (estación, hora).

def canon(s):
    """Recibe un nombre de estación escrito como sea y devuelve el nombre canónico (o None)."""
    # str(s)           -> lo convierte en texto (por si viene como número u otra cosa)
    # .strip()         -> quita espacios al inicio y al final:  '  SUR ' -> 'SUR'
    # .upper()         -> todo a mayúsculas:                    'Sur'    -> 'SUR'
    # .replace(' ','') -> quita espacios intermedios:           'SURESTE 3' -> 'SURESTE3'
    s = str(s).strip().upper().replace(' ', '')
    # Si ya es un nombre canónico, lo regresa tal cual.
    if s in STATIONS:
        return s
    # Si no, lo busca en el diccionario de abreviaturas.
    # dicc.get(llave) devuelve el valor, o None si la llave no existe
    # (dicc[llave] daría error si no existe; .get es la versión "segura").
    # None es el valor de Python para "nada".
    return ABBR.get(s)


def to_num(df):
    """Convierte todas las celdas de una tabla a número; lo que no sea número queda como NaN."""
    # Los Excel crudos traen datos faltantes escritos como el texto 'NULL', y a veces
    # números guardados como texto ('3.02'). Esto lo arregla en 3 pasos encadenados:
    #   df.astype(object)           -> trata todas las celdas como "objetos genéricos"
    #   .where(condición)           -> conserva la celda donde la condición es True,
    #                                  y pone NaN donde es False
    #     df.astype(str).ne('NULL') -> True donde la celda NO es ('ne' = not equal) el texto 'NULL'
    #   .apply(pd.to_numeric, errors='coerce')
    #                               -> aplica pd.to_numeric a cada columna: convierte a número;
    #                                  errors='coerce' = si algo no se puede convertir, pon NaN
    #                                  en vez de detener el programa con un error.
    return df.astype(object).where(df.astype(str).ne('NULL')).apply(pd.to_numeric, errors='coerce')


def read_by_sheet(fname):
    """Lee un Excel con una hoja por estación y devuelve todo en una sola tabla larga."""
    # pd.ExcelFile abre el archivo UNA vez para poder leer varias hojas sin reabrirlo.
    xl = pd.ExcelFile(os.path.join(RAW, fname))
    out = []   # lista vacía donde iremos guardando la tabla de cada estación

    # Un ciclo `for` repite el bloque indentado una vez por cada elemento:
    # aquí, una vez por cada nombre de hoja del archivo (xl.sheet_names es una lista).
    for sh in xl.sheet_names:
        st = canon(sh)
        # `continue` = "sáltate el resto de esta vuelta y pasa a la siguiente hoja".
        if st is None:            # la hoja no es de una estación (p. ej. 'Variables')
            continue

        df = xl.parse(sh)         # lee la hoja como DataFrame (la 1a fila se usa como encabezado)

        # df.shape es (número de filas, número de columnas); df.shape[1] = columnas.
        if df.shape[1] < 16:      # p. ej. la hoja NOROESTE3 de 2020_2021 solo trae una nota
            continue

        # .iloc selecciona por POSICIÓN (números), no por nombre:
        #   df.iloc[:, :16] -> todas las filas (:), columnas de la 0 a la 15 (:16)
        #   (en Python los rangos a:b incluyen a "a" pero NO a "b")
        df = df.iloc[:, :16]
        # Renombramos las 16 columnas: 'date' + las 15 variables (sumar listas las une).
        df.columns = ['date'] + VARS

        # pd.to_datetime convierte la columna a tipo fecha-hora.
        # errors='coerce' -> lo que no sea fecha queda como NaT ("Not a Time", el NaN de fechas).
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        # dropna quita filas con valores vacíos; subset=['date'] = solo fíjate en la columna date.
        df = df.dropna(subset=['date'])

        df[VARS] = to_num(df[VARS])   # convierte las 15 variables a número
        df['station'] = st            # columna nueva con el nombre de la estación (mismo valor en todas las filas)
        out.append(df)                # .append agrega un elemento al final de una lista

    # pd.concat "apila" una lista de tablas una debajo de otra.
    # ignore_index=True renumera las filas 0, 1, 2, ... (si no, se repetirían los números).
    return pd.concat(out, ignore_index=True)


def read_wide(fname):
    """Lee el archivo ITESM (todas las estaciones en una sola hoja, una al lado de otra)."""
    # Estructura del archivo:
    #   fila 1: nombre de la estación sobre cada bloque   (SURESTE, SURESTE, ..., NORESTE, ...)
    #   fila 2: nombre de la variable                     (CO, NO, NO2, ...)
    #   fila 3: unidades                                  (ppm, ppb, ...)
    #   fila 4 en adelante: datos. Columna A = fecha; luego un bloque de 15 columnas
    #   por estación, separados por una columna vacía (15 + 1 = 16 columnas por bloque).
    #
    # Aquí usamos openpyxl directamente (en vez de pandas) porque el encabezado de 3 filas
    # es incómodo para pandas.
    #   read_only=True  -> modo rápido de solo lectura (para archivos grandes)
    #   data_only=True  -> si una celda tiene fórmula, lee el VALOR calculado, no la fórmula
    #   .worksheets[0]  -> la primera hoja (en Python se cuenta desde 0)
    ws = openpyxl.load_workbook(os.path.join(RAW, fname), read_only=True, data_only=True).worksheets[0]

    # ws.iter_rows(values_only=True) recorre la hoja fila por fila; cada fila es una tupla de valores.
    # list(...) guarda todas las filas en una lista para poder usarlas varias veces.
    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[0]     # primera fila: nombres de estación
    data = rows[3:]   # "rebanada" (slice): de la fila 3 (la cuarta) hasta el final -> solo datos

    # Buscamos en qué columna empieza el bloque de cada estación.
    # Un ciclo `while` se repite MIENTRAS la condición sea verdadera.
    blocks = []   # aquí guardamos pares (estación, columna_donde_empieza)
    i = 1         # empezamos en la columna 1 (la 0 es la fecha)
    while i < len(hdr):                      # len() = largo de una lista/tupla
        # "expresión condicional" en una línea:  A if condición else B
        st = canon(hdr[i]) if hdr[i] else None
        if st:                               # encontramos el inicio de una estación
            blocks.append((st, i))
            i += 16                          # i += 16 es lo mismo que i = i + 16: salta al siguiente bloque
        else:
            i += 1                           # columna vacía o basura: avanza una

    # LIST COMPREHENSION: forma compacta de construir una lista con un ciclo:
    #     [expresión for elemento in lista]
    # Aquí: para cada fila r, toma r[0] (la fecha) si de verdad es una fecha; si no, NaT.
    # isinstance(x, tipo) pregunta "¿x es de este tipo?".
    dates = [r[0] if isinstance(r[0], datetime.datetime) else pd.NaT for r in data]

    out = []
    for st, c in blocks:     # "desempaca" cada par: st = estación, c = columna inicial
        # r[c:c+15] toma las 15 columnas de datos de esa estación en cada fila.
        df = to_num(pd.DataFrame([r[c:c + 15] for r in data], columns=VARS))
        df.insert(0, 'date', dates)   # .insert(posición, nombre, valores): mete una columna en esa posición
        df['station'] = st
        out.append(df.dropna(subset=['date']))
    return pd.concat(out, ignore_index=True)


# =====================================================================================
# PARTE 2. ENSAMBLADO: CORREGIR HORAS Y ESCOGER QUÉ ARCHIVO USAR EN CADA PERIODO
# =====================================================================================
# ¿Por qué hace falta esto? Los archivos se traslapan (2021, 2023 y 2024 aparecen en dos
# archivos) y algunos traen la hora corrida. Lo comprobamos comparando archivos entre sí y
# con el ciclo diario de radiación solar. Estas constantes guardan lo que encontramos.

# Archivo ITESM: horas que hay que SUMAR a cada estación para alinearla con los demás.
ITESM_SHIFT = {'NORESTE3': 1, 'SUR': 1, 'NOROESTE3': -1}
# Desde abr/may-2024 el ITESM trae otro desfase (hasta 2 h), así que solo lo usamos antes de esta fecha.
ITESM_OK_UNTIL = '2024-04-01'

# El SIMA registra en hora estándar del centro (UTC-6) todo el año, sin horario de verano.
# Excepción: el equipo de SURESTE2 (Juárez) sí se cambió a horario de verano en estos periodos
# (detectado comparando su temperatura, humedad y O3 contra el resto de la red; en cada inicio
# aparece la hora "saltada" vacía en el crudo). Dentro de cada ventana se le resta 1 h.
# Formato: {estación: [(inicio, fin), (inicio, fin), ...]}   (el fin NO se incluye)
DST_FIX = {'SURESTE2': [('2020-04-05 03:00', '2020-10-25 01:00'),
                        ('2021-04-11 02:00', '2021-10-31 01:00'),
                        ('2022-04-03 03:00', '2022-05-09 05:00')]}

# Horario de verano oficial en Monterrey (se eliminó en oct-2022). Solo se usa para la
# columna informativa "Hora de reloj". Inicio: el reloj pasaba de 02:00 a 03:00;
# fin: de 02:00 a 01:00. En hora estándar (UTC-6) eso es el intervalo [inicio 02:00, fin 01:00).
HORARIO_VERANO = [('2020-04-05 02:00', '2020-10-25 01:00'),
                  ('2021-04-04 02:00', '2021-10-31 01:00'),
                  ('2022-04-03 02:00', '2022-10-30 01:00')]


def hora_reloj(idx):
    """Convierte fechas en hora estándar (UTC-6) a la hora que marcaba el reloj en Monterrey."""
    # pd.DatetimeIndex convierte cualquier lista/columna de fechas en un "índice de fechas",
    # que permite comparar directamente contra textos como '2020-04-05 02:00'.
    idx = pd.DatetimeIndex(idx)
    # np.zeros(n, dtype=bool) crea un arreglo de n valores False: "a nadie le sumamos 1 h todavía".
    add = np.zeros(len(idx), dtype=bool)
    for a, b in HORARIO_VERANO:
        # (idx >= a) & (idx < b) -> True para las horas dentro de esa temporada de verano.
        # x |= y  es lo mismo que  x = x | y  ("o" lógico): marca también estas horas.
        add |= (idx >= a) & (idx < b)
    # add.astype(int) convierte True/False en 1/0.
    # pd.to_timedelta(..., unit='h') convierte esos números en DURACIONES de 1 h o 0 h,
    # que se pueden sumar a fechas.
    return idx + pd.to_timedelta(add.astype(int), unit='h')


def fix_dst(df):
    """Le resta 1 h a SURESTE2 en los periodos en que su equipo estuvo en horario de verano."""
    df = df.copy()            # copia, para no modificar sin querer la tabla original
    df['_shifted'] = False    # columna auxiliar: ¿a esta fila la recorrimos?
    # .items() recorre un diccionario dando pares (llave, valor)
    for st, wins in DST_FIX.items():
        for a, b in wins:
            # Máscara: filas de esa estación y dentro de la ventana.
            # df.station es un atajo de df['station'] (funciona si el nombre no tiene espacios).
            m = (df.station == st) & (df.date >= a) & (df.date < b)
            # pd.Timedelta(hours=1) es una duración de 1 hora;  x -= y  es  x = x - y
            df.loc[m, 'date'] -= pd.Timedelta(hours=1)
            df.loc[m, '_shifted'] = True
    # Al recorrer, una fila puede caer en la misma hora que otra que ya existía (la hora
    # "saltada", que en el crudo está vacía). Para quedarnos con la recorrida:
    #   sort_values('_shifted', ascending=False) -> pone primero las filas recorridas (True)
    #   drop_duplicates(['station','date'])       -> si se repite (estación, fecha), deja la PRIMERA
    df = df.sort_values('_shifted', ascending=False).drop_duplicates(['station', 'date'])
    # Quitamos la columna auxiliar y reordenamos por estación y fecha.
    return df.drop(columns='_shifted').sort_values(['station', 'date'])


def build():
    """Lee los 4 archivos útiles, corrige horas y arma una tabla completa por estación."""
    # (Nota: el archivo "2021_Contaminante" NO se usa: desde abril-2021 está corrido 1 h y en
    #  septiembre tiene horas duplicadas. El de "2025" no trae datos medidos.)
    print('Leyendo 2020_2021 ...')
    A = read_by_sheet('DATOS HISTÓRICOS 2020_2021_TODAS ESTACIONES.xlsx')
    print('Leyendo 2022_2023 ...')
    C = read_by_sheet('DATOS HISTÓRICOS 2022_2023_TODAS ESTACIONES.xlsx')
    print('Leyendo 2023_2024 ITESM ...')
    D = read_wide('DATOS HISTÓRICOS 2023_2024_TODAS ESTACIONES_ITESM.xlsx')
    print('Leyendo 2024 ...')
    E = read_by_sheet('DATOS HISTÓRICOS 2024_TODAS ESTACIONES.xlsx')

    # --- Correcciones de hora ---
    A = fix_dst(A)   # SURESTE2 en 2020-2021
    C = fix_dst(C)   # SURESTE2 en 2022
    # ITESM: .map(diccionario) reemplaza cada nombre de estación por su valor en ITESM_SHIFT
    # (p. ej. 'SUR' -> 1). Las que no están en el diccionario quedan NaN; .fillna(0) las
    # vuelve 0 (no se mueven). Luego se convierten a horas y se suman a la fecha.
    D['date'] = D['date'] + pd.to_timedelta(D['station'].map(ITESM_SHIFT).fillna(0), unit='h')
    D = D[D.date < ITESM_OK_UNTIL]   # filtro: nos quedamos solo con lo anterior a abril-2024

    # Columna 'fuente' para saber de qué archivo vino cada fila (útil para revisar).
    A['fuente'] = '2020_2021'
    C['fuente'] = '2022_2023'
    D['fuente'] = '2023_2024_ITESM'
    E['fuente'] = '2024'

    # --- Qué archivo manda en cada periodo (filtrando por fecha con máscaras) ---
    A = A[A.date < '2022-01-01']                                     # 2020-2021
    C = C[(C.date >= '2022-01-01') & (C.date < '2023-08-18')]        # ene-2022 a 17-ago-2023
    E = E[E.date >= '2024-01-01']                                    # 2024
    D_hueco = D[(D.date >= '2023-08-18') & (D.date < '2024-01-01')]  # 18-ago a dic-2023 (solo existe en ITESM)
    primary = pd.concat([A, C, D_hueco, E])
    primary = primary.drop_duplicates(['station', 'date'])           # por seguridad, sin repetidos

    # --- Malla horaria completa ---
    # pd.date_range crea TODAS las horas entre dos fechas; freq='h' = cada hora.
    # Así, si a una estación le falta una hora, aparecerá como fila vacía (NaN)
    # en vez de "desaparecer". Para series de tiempo (como la LSTM) esto es clave.
    idx = pd.date_range('2020-01-01 00:00', '2024-12-31 23:00', freq='h')

    full = {}     # diccionario: {estación: DataFrame de esa estación}
    filled = 0    # contador de valores rellenados desde ITESM
    for st in STATIONS:
        # Encadenamos varios pasos:
        #   primary[primary.station == st] -> solo las filas de esta estación
        #   .set_index('date')             -> la fecha pasa a ser el índice (las "etiquetas" de las filas)
        #   [VARS]                         -> solo las 15 variables
        #   .reindex(idx)                  -> reacomoda la tabla a la malla completa: las horas que
        #                                     no existían se agregan con NaN
        p = primary[primary.station == st].set_index('date')[VARS].reindex(idx)

        # Relleno de huecos: en 2023 y ene-mar 2024, si el archivo principal no tiene un dato
        # pero el ITESM (ya corregido) sí, usamos el del ITESM.
        d = D[D.station == st].drop_duplicates('date').set_index('date')[VARS].reindex(idx)
        win = (idx >= '2023-01-01') & (idx < ITESM_OK_UNTIL)   # máscara del periodo de relleno
        # .notna() -> True donde HAY dato; .sum().sum() -> cuenta todos los True de la tabla
        # (el primer .sum() suma por columna, el segundo suma esos totales).
        before = p.notna().sum().sum()
        # a.combine_first(b): toma los valores de a, y solo donde a es NaN usa los de b.
        p.loc[win] = p.loc[win].combine_first(d.loc[win])
        filled += p.notna().sum().sum() - before
        full[st] = p

    # f-string: un texto con f adelante permite meter variables entre llaves {}.
    print(f'Valores rellenados desde ITESM: {filled}')
    # Una función puede regresar varios valores separados por coma; se recibe como  a, b = build()
    return full, filled


# =====================================================================================
# PARTE 3. LIMPIEZA: QUITAR VALORES IMPOSIBLES O SOSPECHOSOS
# =====================================================================================
# Rangos físicamente posibles (mínimo, máximo) para cada variable. Lo que caiga fuera
# (incluido el código -9999 que usan algunos archivos) se vuelve NaN.
RANGES = {'CO': (0, 50), 'NO': (0, 1000), 'NO2': (0, 1000), 'NOX': (0, 1500), 'O3': (0, 300),
          'PM10': (0, 1000), 'PM2.5': (0, 1000), 'PRS': (600, 800), 'RAINF': (0, 150),
          'RH': (0, 100), 'SO2': (0, 500), 'SR': (0, 1.5), 'TOUT': (-15, 50),
          'WSR': (0, 150), 'WDR': (0, 360)}
STUCK_HOURS = 24                 # si un valor se repite idéntico >= 24 h seguidas -> sensor pegado
STUCK_EXEMPT = {'RAINF', 'SR'}   # (un "set" = conjunto). Estas sí pueden valer 0 por horas: sin lluvia / de noche


def clean(df):
    """Limpia la tabla de UNA estación. Devuelve la tabla limpia y un registro de lo que se quitó."""
    log = {}   # {(variable, motivo): cuántos valores se quitaron}

    # Función DENTRO de otra función: "drop" solo existe aquí adentro y puede usar df y log.
    def drop(mask, var, reason):
        """Pone NaN en la columna `var` donde `mask` es True, y anota cuántos datos se perdieron."""
        # Contamos solo las celdas que tenían dato (no tiene caso contar las que ya estaban vacías).
        n = int((mask & df[var].notna()).sum())   # sumar True/False cuenta cuántos True hay
        if n:                                      # "if n:" es True si n no es 0
            log[(var, reason)] = log.get((var, reason), 0) + n
        df.loc[mask, var] = np.nan

    # 1) Radiación solar: valores apenas negativos de noche son ruido del sensor -> 0.
    df.loc[(df.SR < 0) & (df.SR > -0.05), 'SR'] = 0

    # 2) Fuera de rango físico. Recorremos el diccionario RANGES: v = variable, (lo, hi) = rango.
    for v, (lo, hi) in RANGES.items():
        drop((df[v] < lo) | (df[v] > hi), v, 'fuera de rango físico / -9999')

    # 3) PM2.5 no puede ser mayor que PM10 (PM10 incluye a PM2.5; lo indica INFO_DATOS).
    drop(df['PM2.5'] > df['PM10'], 'PM2.5', 'PM2.5 > PM10')

    # 4) Saltos imposibles de una hora a otra (reglas del SIMA).
    #    .diff() = valor actual menos el de la fila anterior;  .abs() = valor absoluto.
    drop(df['TOUT'].diff().abs() > 10, 'TOUT', 'salto > 10 °C en 1 h')
    drop(df['PRS'].diff().abs() > 10, 'PRS', 'salto > 10 mmHg en 1 h')

    # 5) Sensor "pegado": el mismo valor repetido muchas horas seguidas.
    #    Truco para medir rachas de valores iguales. Ejemplo con s = [5, 5, 5, 7, 7, 3]:
    #      s.shift()            -> [NaN, 5, 5, 5, 7, 7]   (la serie recorrida una posición)
    #      s != s.shift()       -> [T, F, F, T, F, T]     (True donde EMPIEZA una racha nueva)
    #      (...).cumsum()       -> [1, 1, 1, 2, 2, 3]     (suma acumulada = número de racha)
    #      s.groupby(grp).transform('size')
    #                           -> [3, 3, 3, 2, 2, 1]     (largo de la racha a la que pertenece cada fila)
    #    groupby agrupa filas con la misma etiqueta; transform('size') devuelve, en cada fila,
    #    el tamaño de su grupo (a diferencia de .size(), que da un solo número por grupo).
    for v in VARS:
        if v in STUCK_EXEMPT:
            continue
        s = df[v]
        grp = (s != s.shift()).cumsum()
        run = s.groupby(grp).transform('size')
        drop(s.notna() & (run >= STUCK_HOURS), v, f'valor repetido >= {STUCK_HOURS} h')

    return df, log


# =====================================================================================
# PARTE 4. SALIDA: ESCRIBIR EL EXCEL Y EL CSV
# =====================================================================================
def main():
    """Función principal: corre todo el proceso de principio a fin."""
    # Crea la carpeta de salida; exist_ok=True evita un error si ya existe.
    os.makedirs(OUT, exist_ok=True)

    full, filled = build()

    # --- Limpieza y tablas de control de calidad ---
    logs = []   # filas para la hoja "Valores_removidos"
    comp = []   # tablas para la hoja "Completitud"
    for st, df in full.items():
        df, log = clean(df)
        full[st] = df
        # List comprehension que convierte el diccionario log en filas (estación, variable, motivo, n).
        # `logs += lista` agrega todos los elementos de la lista al final de logs.
        logs += [(st, v, r, n) for (v, r), n in log.items()]

        # Completitud = % de horas con dato, por año y variable:
        #   df.notna()                -> tabla de True/False (¿hay dato?)
        #   .groupby(df.index.year)   -> agrupa por año (el índice es la fecha; .year extrae el año)
        #   .mean()                   -> promedio de True/False = proporción de True (0 a 1)
        #   .mul(100).round(1)        -> multiplica por 100 y redondea a 1 decimal
        c = df.notna().groupby(df.index.year).mean().mul(100).round(1)
        c.insert(0, 'Año', c.index)
        c.insert(0, 'Estación', st)
        comp.append(c)

    # Convertimos la lista de tuplas en tabla, dándole nombres a las columnas.
    logs = pd.DataFrame(logs, columns=['Estación', 'Variable', 'Motivo', 'Valores removidos'])
    # .rename(columns=diccionario) cambia nombres de columnas: 'O3' -> 'O3 (ppb)', etc.
    comp = pd.concat(comp).rename(columns=UNITS)

    # --- Hoja "Estaciones" ---
    meta = pd.DataFrame(META, columns=['Estación', 'Abreviatura', 'Nombre', 'Municipio',
                                       'Latitud', 'Longitud'])
    # dropna(how='all') quita las horas donde TODAS las variables están vacías;
    # .index.min()/.max() dan la primera y la última hora con algún dato.
    meta['Primer dato'] = [full[s].dropna(how='all').index.min() for s in meta['Estación']]
    meta['Último dato'] = [full[s].dropna(how='all').index.max() for s in meta['Estación']]

    # --- Hoja "Fuentes_y_limpieza" (las notas en texto) ---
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

    # --- Escribir el Excel ---
    xlsx = os.path.join(OUT, 'SIMA_2020_2024.xlsx')
    print('Escribiendo', xlsx)

    # try / except: "intenta esto; si falla con este error, haz esto otro en vez de detenerte".
    # Preferimos el motor xlsxwriter porque escribe ~10 millones de celdas mucho más rápido;
    # si no está instalado (ImportError), usamos openpyxl.
    # (Para instalarlo:  pip install xlsxwriter)
    try:
        import xlsxwriter  # noqa: F401
        engine = 'xlsxwriter'
    except ImportError:
        engine = 'openpyxl'

    # `with ... as w:` abre el archivo y lo cierra/guarda automáticamente al terminar el bloque.
    # pd.ExcelWriter permite escribir varias hojas en el mismo archivo.
    # datetime_format define cómo se verán las fechas en Excel.
    with pd.ExcelWriter(xlsx, engine=engine, datetime_format='yyyy-mm-dd hh:mm') as w:
        # df.to_excel(writer, sheet_name=...) escribe la tabla en una hoja.
        # index=False -> no escribir el índice (los números de fila) como columna.
        notas.to_excel(w, sheet_name='Fuentes_y_limpieza', index=False)
        meta.to_excel(w, sheet_name='Estaciones', index=False)
        comp.to_excel(w, sheet_name='Completitud', index=False)
        logs.to_excel(w, sheet_name='Valores_removidos', index=False)

        for st in STATIONS:
            df = full[st].rename(columns=UNITS)
            df.index.name = 'Fecha y hora'   # nombre del índice -> será el nombre de la columna
            df = df.reset_index()            # reset_index pasa el índice (la fecha) a una columna normal
            df.insert(1, 'Hora de reloj (Monterrey)', hora_reloj(df['Fecha y hora']))
            df.to_excel(w, sheet_name=st, index=False)

        # Formato: inmovilizar la fila de encabezados y ajustar anchos de columna.
        # w.sheets es un diccionario {nombre_hoja: hoja}. Cada motor usa comandos distintos.
        for name, ws in w.sheets.items():
            wide = 160 if name == 'Fuentes_y_limpieza' else 18
            if engine == 'xlsxwriter':
                ws.freeze_panes(1, 0)                                # inmoviliza la fila 1
                ws.set_column(0, 0, wide)                            # ancho de la columna A
                ws.set_column(1, 1, 24 if name in STATIONS else 14)  # columna B
                ws.set_column(2, 17, 14)                             # columnas C en adelante
            else:
                ws.freeze_panes = 'A2'
                ws.column_dimensions['A'].width = wide

    # --- Escribir el CSV en formato largo ---
    # pd.concat con un DICCIONARIO {estación: tabla} apila las tablas y usa la llave
    # (la estación) como un nivel extra del índice. names=[...] nombra esos niveles, y
    # reset_index() los convierte en columnas normales: Estacion | Fecha y hora | variables...
    # ({k: v for ...} es una "dict comprehension": como una list comprehension pero para diccionarios.)
    long = pd.concat({st: d.rename(columns=UNITS) for st, d in full.items()},
                     names=['Estacion', 'Fecha y hora']).reset_index()
    long.insert(2, 'Hora de reloj (Monterrey)', hora_reloj(long['Fecha y hora']))
    csv = os.path.join(OUT, 'SIMA_2020_2024_largo.csv')
    long.to_csv(csv, index=False)
    print('Listo:', xlsx, csv)


# =====================================================================================
# PUNTO DE ARRANQUE
# =====================================================================================
# Cuando corres "python construir_base.py", Python le pone a la variable especial
# __name__ el valor '__main__', así que se ejecuta main().
# Si en cambio OTRO script hace "import construir_base" (para reutilizar, por ejemplo,
# read_by_sheet o clean), __name__ vale 'construir_base' y main() NO se ejecuta solo.
# Así puedes usar estas funciones en otros scripts sin volver a generar toda la base.
#
# Ejemplo de cómo usar la base desde otro script o un notebook:
#     import pandas as pd
#     df = pd.read_csv('Base de datos/SIMA_2020_2024_largo.csv', parse_dates=['Fecha y hora'])
#     centro = df[df['Estacion'] == 'CENTRO'].set_index('Fecha y hora')
#     centro['O3 (ppb)'].plot()
if __name__ == '__main__':
    main()
