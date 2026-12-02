# Exportacion Python de IPYNB/0415_LightGBM_2.ipynb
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
import os, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")   # E1: sin avisos que impriman rutas

# MODULOS/ debe estar junto al cuaderno, como en 0100 (MODULOS/conexion_sql.py)
from MODULOS.modelado_temporal import (cargar_preparacion, pliegues_origen_movil, partes_del_bloque, marco_predicciones,
                                       construir_modelo, predecir, muestrear_configs, puntaje_config, mejores, params_de,
                                       importancia_pliegue, tabla_metricas, verificar_huella,
                                       PERDIDA_CORTA, mejores_por_perdida)

# %%
MODELO = "LightGBM"
PATH_DATABRICKS = "/Volumes/proyectogrado/source/source/"
CARPETA_SALIDAS  = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELADO = f"{CARPETA_SALIDAS}MODELADO/"

N_CONFIGS_BUSQUEDA = 20        # configuraciones aleatorias por tarea
MAX_FILAS_BUSQUEDA = 300_000   # submuestra de entrenamiento en la búsqueda (no en la validación)
EJECUTAR_BUSQUEDA  = True      # False: usa los parámetros que ya guardó este cuaderno
N_PERMUTACION      = 10_000    # filas de validación para la importancia por permutación en cada bloque
EVALUAR_POR_PERDIDA = True     # C3: valida también el mejor de cada función de pérdida (solo regresión, variables internas)

# %%
# Hiperparámetros de base (si no hay búsqueda) y espacio de búsqueda registrado (realimentación P4)
PARAMS_BASE = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8)
ESPACIO = dict(n_estimators=[200, 400, 800], learning_rate=[0.02, 0.05, 0.1], num_leaves=[31, 63, 127, 255],
               min_child_samples=[20, 50, 100, 200], subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.6, 0.8, 1.0],
               reg_lambda=[0.0, 1.0, 5.0], objetivo_reg=["regression", "regression_l1", "huber"])

# %%
print("Huella de la base comprobada:", verificar_huella(CARPETA_MODELADO)[:16], "...")   # A6
CFG, df, HIST = cargar_preparacion(CARPETA_MODELADO)
SEMILLA, CATEGORICAS, VERSIONES, TAREAS = CFG["SEMILLA"], CFG["CATEGORICAS"], CFG["VERSIONES"], CFG["TAREAS"]
PLIEGUES = {t: list(pliegues_origen_movil(df, CFG["INICIOS_VALIDACION"], CFG["FIN_DESARROLLO"], t_etiqueta=te))
            for t, _, te in TAREAS}
print(f"{len(df):,} guías · versiones: {list(VERSIONES)} · preparado el {CFG['fecha_preparacion']}")

# %%
def buscar(version, numericas):
    """Prueba todas las configuraciones de una versión de variables; una fila por configuración."""
    filas = []
    for tarea, y_col, _ in TAREAS:
        for k, cfg in enumerate(muestrear_configs(ESPACIO, N_CONFIGS_BUSQUEDA, SEMILLA + len(MODELO))):
            if tarea == "clf":
                cfg = {a: b for a, b in cfg.items() if a != "objetivo_reg"}   # solo aplica a regresión
            else:   # C3: las configuraciones se reparten por igual entre las funciones de pérdida
                cfg["objetivo_reg"] = ESPACIO["objetivo_reg"][k % len(ESPACIO["objetivo_reg"])]
            vals = puntaje_config(tarea, MODELO, cfg, k, PLIEGUES[tarea], HIST, df, y_col,
                                  CATEGORICAS, numericas, MAX_FILAS_BUSQUEDA, SEMILLA)
            filas.append({"version": version, "tarea": tarea, "modelo": MODELO, "config": k,
                          "metrica": "AP" if tarea == "clf" else "MAE_h", "promedio": np.mean(vals),
                          "por_bloque": [round(v, 4) for v in vals], **{f"p_{a}": b for a, b in cfg.items()}})
            print(f"{version} {tarea} config {k}: {np.mean(vals):.4f}")
    return pd.DataFrame(filas)

# %%
RUTA_PARAMS = f"{CARPETA_MODELADO}parametros_{MODELO}.json"
t_ini = time.time()
if EJECUTAR_BUSQUEDA:
    versiones_busqueda = ["internas"] + [v for v in VERSIONES if v == "internas+clima_reajustada"]
    tabla_busqueda = pd.concat([buscar(v, VERSIONES[v]) for v in versiones_busqueda], ignore_index=True)
    tabla_busqueda.to_pickle(f"{CARPETA_MODELADO}busqueda_{MODELO}.pkl")       # exacta, para 0416
    tabla_busqueda.to_csv(f"{CARPETA_MODELADO}busqueda_{MODELO}.csv", index=False)
    MEJORES = mejores(tabla_busqueda, {MODELO: ESPACIO})
    MEJORES_POR_PERDIDA = mejores_por_perdida(tabla_busqueda, ESPACIO, MODELO)
else:
    MEJORES = json.load(open(RUTA_PARAMS))["mejores"]
    MEJORES_POR_PERDIDA = json.load(open(RUTA_PARAMS)).get("mejores_por_perdida", {})
print(f"Búsqueda: {time.time() - t_ini:.0f} s")
display(pd.DataFrame(MEJORES).T)
print("Mejor MAE de la búsqueda por función de pérdida (C3):")
display(pd.DataFrame({k: {"MAE_h": v["promedio_MAE_h"], "configs": v["n_configs"]} for k, v in MEJORES_POR_PERDIDA.items()}).T)

# %%
pred, imp = [], []
t_ini = time.time()
for version, numericas in VERSIONES.items():
    for tarea, y_col, _ in TAREAS:
        params = params_de(MEJORES, {MODELO: PARAMS_BASE}, version, tarea, MODELO)
        for ini, tr, va in PLIEGUES[tarea]:
            Dva, Xtr, ytr, Xva, yva = partes_del_bloque(df, HIST[ini], y_col, tr, va, CATEGORICAS + numericas)
            m = construir_modelo(tarea, MODELO, numericas, CATEGORICAS, params, SEMILLA).fit(Xtr, ytr)
            pred.append(marco_predicciones(version, tarea, ini, Dva, yva).assign(modelo=MODELO, pred=predecir(m, Xva, tarea)))
            if version == "internas":
                etiquetas = {"tarea": tarea, "modelo": MODELO, "bloque": ini.date()}
                imp.append(importancia_pliegue(m, Xva, yva, tarea, N_PERMUTACION, SEMILLA, etiquetas))
            print(f"{version} · {tarea} · {ini.date()} listo ({time.time() - t_ini:.0f} s)")
pred, imp = pd.concat(pred, ignore_index=True), pd.concat(imp, ignore_index=True)

# %%
pred_perdida = []
if EVALUAR_POR_PERDIDA and MEJORES_POR_PERDIDA:
    numericas, (tarea, y_col, _) = VERSIONES["internas"], [t for t in TAREAS if t[0] == "reg"][0]
    t_ini = time.time()
    for obj, info in MEJORES_POR_PERDIDA.items():
        params = params_de({f"internas|reg|{MODELO}": info["params"]}, {MODELO: PARAMS_BASE}, "internas", "reg", MODELO)
        etiqueta = f"{MODELO}_{PERDIDA_CORTA.get(obj, obj)}"
        for ini, tr, va in PLIEGUES[tarea]:
            Dva, Xtr, ytr, Xva, yva = partes_del_bloque(df, HIST[ini], y_col, tr, va, CATEGORICAS + numericas)
            m = construir_modelo(tarea, MODELO, numericas, CATEGORICAS, params, SEMILLA).fit(Xtr, ytr)
            pred_perdida.append(marco_predicciones("internas", tarea, ini, Dva, yva).assign(modelo=etiqueta, pred=predecir(m, Xva, tarea)))
        print(f"{etiqueta} listo ({time.time() - t_ini:.0f} s)")
    pred_perdida = pd.concat(pred_perdida, ignore_index=True)
    display(tabla_metricas(pred_perdida, ["version", "tarea", "modelo"]).round(4))

# %%
display(tabla_metricas(pred, ["version", "tarea", "modelo"]).round(4))
display(tabla_metricas(pred, ["version", "tarea", "modelo", "bloque"]).round(4))

# %%
# Variables con más peso en validación (promedio de los bloques)
display(imp.groupby(["tarea", "variable"]).importancia.mean().sort_values(ascending=False).groupby(level=0).head(8).round(4))

# %%
pred.to_parquet(f"{CARPETA_MODELADO}pred_val_{MODELO}.parquet", index=False)
imp.to_parquet(f"{CARPETA_MODELADO}importancia_{MODELO}.parquet", index=False)
if len(pred_perdida):
    pred_perdida.to_parquet(f"{CARPETA_MODELADO}pred_val_{MODELO}_por_perdida.parquet", index=False)
with open(RUTA_PARAMS, "w") as f:
    json.dump({"modelo": MODELO, "espacio": ESPACIO, "params_base": PARAMS_BASE, "semilla": SEMILLA,
               "n_configs": N_CONFIGS_BUSQUEDA, "max_filas": MAX_FILAS_BUSQUEDA, "mejores": MEJORES,
               "mejores_por_perdida": MEJORES_POR_PERDIDA}, f, indent=2, default=str)
print("Guardado en", CARPETA_MODELADO)
