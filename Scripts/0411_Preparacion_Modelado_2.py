# Exportacion Python de IPYNB/0411_Preparacion_Modelado_2.ipynb
# Las celdas Jupyter se conservan como bloques # %% para lectura en editor.
# Los cuadernos del repositorio se publican sin salidas (regla del proyecto); las salidas estan en HTMLS_NBs/
# Para uso en Databricks, configure el entorno, dbutils y las rutas de datos.

# %%
# Si faltan librerías:
# !pip install duckdb lightgbm xgboost scikit-learn joblib

# %%
# Databricks/Jupyter magic (no Python standalone): %pip install "duckdb<2" lightgbm xgboost shap
dbutils.library.restartPython()

# %%
import os, json, datetime, warnings
import numpy as np, pandas as pd, duckdb
warnings.filterwarnings("ignore")   # E1: sin avisos que impriman rutas del espacio de trabajo

# MODULOS/ debe estar junto al cuaderno, como en 0100 (MODULOS/conexion_sql.py)
from MODULOS.modelado_temporal import (cargar_festivos, tabla_exclusiones, agregar_historia2, pliegues_origen_movil,
                                       guardar_preparacion, guardar_huella)

# %%
# Rutas
PATH_DATABRICKS = "/Volumes/proyectogrado/source/source/"
CARPETA_SALIDAS  = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELADO = f"{CARPETA_SALIDAS}MODELADO/"                       # archivos que comparten 0411 a 0416
RUTA_GOLD_V3       = f"{CARPETA_SALIDAS}GOLD_V4_ENVIO.parquet"         # 0330 v4 (se conserva el nombre de la variable)
RUTA_GOLD_V3_CLIMA = f"{CARPETA_SALIDAS}GOLD_V4_ENVIO_CLIMA.parquet"   # 0160 v4; si no existe, no se evalúa H2
RUTA_MANIFIESTO_0330 = f"{CARPETA_SALIDAS}P3_manifiesto.json"          # de aquí sale el corte de observación
RUTA_CALENDARIO    = f"{PATH_DATABRICKS}PARAMETRICAS/DIM.VW_TIEMPO_CALENDARIO_Y_FESTIVOS.parquet"
COL_FECHA_CAL, COL_FESTIVO = None, None     # None = detección automática

# %%
# Periodos (C2): cinco bloques de validación; julio y agosto dejan de ser prueba final
INICIOS_VALIDACION = ["2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"]
P99_T0_A_ENTREGA_H = 86.8                     # C1: p99 de horas entre T0 y la entrega (0417, celda 9)
CORTE_OBSERVACION  = pd.Timestamp(json.load(open(RUTA_MANIFIESTO_0330))["parametros"]["CORTE_OBSERVACION"])
FIN_EVALUABLE      = CORTE_OBSERVACION - pd.Timedelta(hours=P99_T0_A_ENTREGA_H)
FIN_DESARROLLO     = str(FIN_EVALUABLE)       # fin del último bloque de validación
FIN_PRUEBA         = FIN_DESARROLLO           # sin prueba en este conjunto (la prueba es la reserva sep–oct)
SEMILLA            = 42
print(f"Corte de observación: {CORTE_OBSERVACION} · último T0 evaluable: {FIN_EVALUABLE}")

# %%
# Población y variables
USAR_VARIABLES_CLIENTE   = True    # historia sin futuro por ID_CLIENTE (ya seudonimizado en la base v3)
SOLO_SLA_UNICO           = False   # True: sensibilidad con solo SLA_UNICO
EXCLUIR_ENTREGA_SIN_HORA = False   # A1: las entregas sin hora quedan en clasificación (sin valor de horas)
REAJUSTAR_CON_CLIMA      = False   # True: tercera versión de H2, con hiperparámetros buscados aparte
USAR_PROMESA_COMO_TARGET = False   # se mantiene en False: la promesa calendario no entra al modelo

# %%
festivos = cargar_festivos(RUTA_CALENDARIO, COL_FECHA_CAL, COL_FESTIVO)
usa_clima = os.path.exists(RUTA_GOLD_V3_CLIMA)
ruta = RUTA_GOLD_V3_CLIMA if usa_clima else RUTA_GOLD_V3
todo = duckdb.sql(f"SELECT * FROM read_parquet('{ruta}')").df()
print(f"Base: {os.path.basename(ruta)} · {len(todo):,} guías · con clima: {usa_clima}")

# %%
# Guías por estado del desenlace (solo conteos)
display(todo.groupby("estado_desenlace", dropna=False).size().rename("guias").to_frame())

# %%
if not USAR_VARIABLES_CLIENTE:
    todo = todo.drop(columns="ID_CLIENTE")
elif todo["ID_CLIENTE"].notna().mean() < 0.5:
    print(f"AVISO: ID_CLIENTE está vacío en {todo['ID_CLIENTE'].isna().mean():.0%} de las guías. "
          "Se desactivan las variables de cliente. Para usarlas, ejecutar 0300 versión 6, que lo guarda seudonimizado.")
    USAR_VARIABLES_CLIENTE = False
    todo = todo.drop(columns="ID_CLIENTE")

# %%
for c in ["t0", "FECHA_ENVIO", "fecha_entrega", "t_etiqueta_reg", "t_etiqueta_clf"]:
    todo[c] = pd.to_datetime(todo[c])
todo["entrega_sin_hora"] = todo.fecha_entrega.notna() & (todo.fecha_entrega == todo.fecha_entrega.dt.normalize())

# %%
SLA_PRINCIPAL = ["SLA_UNICO"] if SOLO_SLA_UNICO else ["SLA_UNICO", "SLA_POR_REGLA"]
pasos = [("Base v4",                         pd.Series(True, index=todo.index)),
         (f"SLA en {' o '.join(SLA_PRINCIPAL)}", todo.origen_sla.isin(SLA_PRINCIPAL)),
         ("Sin devolución ni siniestro",     ~todo.estado_desenlace.isin(["DEVUELTO", "SINIESTRADO"])),
         ("Entrega no anterior a la admisión (A2)", todo.estado_desenlace != "ENTREGA_ANTES_DE_ADMISION"),
         ("No vencido antes de T0",          ~todo.vencido_antes_de_t0.fillna(False).astype(bool)),
         ("Con etiqueta al corte (no abierta sin vencer)", todo.incumplimiento_sla.notna()),
         (f"T0 al menos {P99_T0_A_ENTREGA_H} h antes del corte (C1)", todo.t0 <= FIN_EVALUABLE)]
if EXCLUIR_ENTREGA_SIN_HORA:
    pasos.append(("Entrega con hora (no 00:00:00)", ~todo.entrega_sin_hora))
if usa_clima:
    pasos.append(("Clima completo (misma cohorte para H1 y H2)", todo.CLIMA_COMPLETO.fillna(False).astype(bool)))

# %%
exclusiones, mask = tabla_exclusiones(todo, pasos)
display(exclusiones)
exclusiones.to_csv(f"{CARPETA_SALIDAS}P4b_exclusiones.csv", index=False)
df = todo[mask].copy()
# A1: las entregas sin hora siguen en clasificación; solo pierden el valor de horas
s = df.entrega_sin_hora.astype(bool)
df.loc[s, ["h_ultima_milla", "t_etiqueta_reg"]] = np.nan
print(f"Entregas sin hora: {int(s.sum()):,} guías siguen en clasificación sin valor de horas")

# %%
neg = df.h_ultima_milla < 0
print(f"Última milla negativa con hora: {int(neg.sum())} guías -> objetivo de regresión nulo (se auditan, no se borran)")
df.loc[neg, ["h_ultima_milla", "t_etiqueta_reg"]] = np.nan
df = df.sort_values("t0").reset_index(drop=True)

# %%
df["franja"] = pd.cut(df.t0.dt.hour, [-1, 5, 11, 17, 23], labels=["MADRUGADA", "MANANA", "TARDE", "NOCHE"]).astype(str)
df["dia_semana"] = df.t0.dt.dayofweek.astype(str)
df["zona_franja"] = df["categoria_zona"].astype(str) + "_" + df["franja"]
df["dia"] = df.t0.dt.date
df["es_festivo"] = df.t0.dt.normalize().isin(festivos).astype(int)
vol = df.LARGO_ENVIO * df.ANCHO_ENVIO * df.ALTO_ENVIO
df["volumen_declarado_cm3"] = vol.where(vol > 0)
if USAR_VARIABLES_CLIENTE:
    df["ID_CLIENTE"] = df["ID_CLIENTE"].astype(str)
print(f"{len(df):,} guías; T0 de {df.t0.min()} a {df.t0.max()}")

# %%
CATEGORICAS = ["regional_origen", "categoria_zona", "franja", "dia_semana", "ID_TIPOGUIA", "ID_PRODUCTO"]
NUMERICAS = ["sla_h", "margen_sla_en_t0_h", "h_admision_a_t0", "piezas_declaradas", "peso_declarado_kg",
             "volumen_declarado_cm3", "es_festivo", "hist_h_zona_franja", "hist_inc_zona_franja", "n_hist"]
if USAR_VARIABLES_CLIENTE:
    NUMERICAS += ["hist_h_cliente", "hist_inc_cliente", "n_hist_cliente"]
for c in CATEGORICAS: df[c] = df[c].astype(str)
VARIABLES_CLIMA = ["PRECIP_PREV_1H", "PRECIP_MAX_PREV_1H", "LLUVIA_3H_PREV", "LLUVIA_24H_PREV", "LLUVIA_72H_PREV",
                   "TEMP_PREV_1H", "HUM_PREV_1H"]

# %%
VERSIONES = {"internas": NUMERICAS}
if usa_clima:
    assert set(VARIABLES_CLIMA) <= set(df.columns), "La base con clima no trae las columnas esperadas"
    VERSIONES["internas+clima"] = NUMERICAS + VARIABLES_CLIMA
    if REAJUSTAR_CON_CLIMA: VERSIONES["internas+clima_reajustada"] = NUMERICAS + VARIABLES_CLIMA
print("Versiones:", list(VERSIONES))
# v3.3: target clf conmutable. incumplimiento_promesa = 1 - cumplimiento_promesa (regla calendario, 0330 v3.3),
# con el mismo sentido que incumplimiento_sla (1 = tarde). t_etiqueta_promesa = cuándo quedó conocida la etiqueta.
TAREA_CLF = (("clf", "incumplimiento_promesa", "t_etiqueta_promesa") if USAR_PROMESA_COMO_TARGET
             else ("clf", "incumplimiento_sla", "t_etiqueta_clf"))
TAREAS = [TAREA_CLF, ("reg", "h_ultima_milla", "t_etiqueta_reg")]
print("Target de clasificación:", TAREA_CLF[1])

# %%
HIST = {pd.Timestamp(ini): agregar_historia2(df, ini, USAR_VARIABLES_CLIENTE) for ini in INICIOS_VALIDACION}

# %%
PLIEGUES = {t: list(pliegues_origen_movil(df, INICIOS_VALIDACION, FIN_DESARROLLO, t_etiqueta=te)) for t, _, te in TAREAS}
for t, y_col, _ in TAREAS:
    for ini, tr, va in PLIEGUES[t]:
        print(f"{t} · bloque {ini.date()}: entrenamiento {df[y_col].iloc[tr].notna().sum():,}, validación {df[y_col].iloc[va].notna().sum():,}")

# %%
HIST_FINAL = agregar_historia2(df, FIN_DESARROLLO, USAR_VARIABLES_CLIENTE)

# %%
CONFIGURACION = {
    "INICIOS_VALIDACION": INICIOS_VALIDACION, "FIN_DESARROLLO": FIN_DESARROLLO, "FIN_PRUEBA": FIN_PRUEBA, "SEMILLA": SEMILLA,
    "USAR_VARIABLES_CLIENTE": USAR_VARIABLES_CLIENTE, "SOLO_SLA_UNICO": SOLO_SLA_UNICO,
    "EXCLUIR_ENTREGA_SIN_HORA": EXCLUIR_ENTREGA_SIN_HORA, "REAJUSTAR_CON_CLIMA": REAJUSTAR_CON_CLIMA,
    "USAR_PROMESA_COMO_TARGET": USAR_PROMESA_COMO_TARGET,
    "CORTE_OBSERVACION": str(CORTE_OBSERVACION), "P99_T0_A_ENTREGA_H": P99_T0_A_ENTREGA_H, "FIN_EVALUABLE": str(FIN_EVALUABLE),
    "CATEGORICAS": CATEGORICAS, "VERSIONES": VERSIONES, "TAREAS": TAREAS,
    "usa_clima": usa_clima, "ruta_gold": ruta, "RUTA_CALENDARIO": RUTA_CALENDARIO,
    "exclusiones": exclusiones.to_dict("records"),
    "fecha_preparacion": datetime.datetime.now().isoformat()}
guardar_preparacion(CARPETA_MODELADO, df, HIST, HIST_FINAL, CONFIGURACION)
HUELLA = guardar_huella(CARPETA_MODELADO)      # A6: 0412 a 0416 la comprueban al cargar
print("Huella SHA-256 de base_modelado.parquet:", HUELLA)
print("Preparación guardada en", CARPETA_MODELADO)
print(json.dumps({k: v for k, v in CONFIGURACION.items() if k not in ("VERSIONES", "exclusiones")}, indent=1, default=str))

# %%
import os, glob, zipfile
V4 = "/Volumes/proyectogrado/source/source/LOG_CONSOLIDADO/REVISION_2026_11/V4/"
archivos = [f for f in glob.glob(V4 + "**/*", recursive=True)
            if f.endswith((".csv", ".json")) and "/MODELADO/" not in f]
local = "/tmp/resultados_v4_0711.zip"
with zipfile.ZipFile(local, "w", zipfile.ZIP_DEFLATED) as z:
    for f in archivos:
        z.write(f, f.replace(V4, ""))
import shutil
shutil.copy(local, V4 + "resultados_v4_0711.zip")
print(len(archivos), "archivos en", V4 + "resultados_v4_0711.zip")
