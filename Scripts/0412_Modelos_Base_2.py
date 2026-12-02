# Exportacion Python de IPYNB/0412_Modelos_Base_2.ipynb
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
import os, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import QuantileRegressor
warnings.filterwarnings("ignore")   # E1: sin avisos que impriman rutas del espacio de trabajo

# MODULOS/ debe estar junto al cuaderno, como en 0100 (MODULOS/conexion_sql.py)
from MODULOS.modelado_temporal import (cargar_preparacion, verificar_huella, pliegues_origen_movil, datos_del_pliegue,
                                       marco_predicciones, construir_modelo, predecir, tabla_metricas,
                                       mediana_por_grupo, puntaje_menor_margen)

# %%
PATH_DATABRICKS = "/Volumes/proyectogrado/source/source/"
CARPETA_SALIDAS  = f"{PATH_DATABRICKS}LOG_CONSOLIDADO/REVISION_2026_11/V4/"
CARPETA_MODELADO = f"{CARPETA_SALIDAS}MODELADO/"
MAX_FILAS_CUANTIL = 30_000    # submuestra para la regresión de cuantil: el solver crece casi con n² (200.000 filas tardaban horas)

# %%
print("Huella de la base comprobada:", verificar_huella(CARPETA_MODELADO)[:16], "...")   # A6
CFG, df, HIST = cargar_preparacion(CARPETA_MODELADO)
SEMILLA, CATEGORICAS, VERSIONES, TAREAS = CFG["SEMILLA"], CFG["CATEGORICAS"], CFG["VERSIONES"], CFG["TAREAS"]
PLIEGUES = {t: list(pliegues_origen_movil(df, CFG["INICIOS_VALIDACION"], CFG["FIN_DESARROLLO"], t_etiqueta=te))
            for t, _, te in TAREAS}
print(f"{len(df):,} guías · versiones: {list(VERSIONES)} · bloques: {CFG['INICIOS_VALIDACION']} · preparado el {CFG['fecha_preparacion']}")

# %%
pred_ref, pred_lin = [], []
t_ini = time.time()
for version, numericas in VERSIONES.items():
    cols = CATEGORICAS + numericas
    for tarea, y_col, _ in TAREAS:
        for ini, tr, va in PLIEGUES[tarea]:
            d, tr, va = datos_del_pliegue(df, HIST[ini], y_col, tr, va)
            Dtr, Dva = d.iloc[tr], d.iloc[va]
            Xtr, ytr, Xva, yva = Dtr[cols], Dtr[y_col], Dva[cols], Dva[y_col]
            base = marco_predicciones(version, tarea, ini, Dva, yva)
            if tarea == "clf":
                pred_ref.append(base.assign(modelo="Referencia", pred=np.full(len(Dva), ytr.mean())))
                pred_ref.append(base.assign(modelo="Referencia_tasa_historica",
                                            pred=Dva["hist_inc_zona_franja"].fillna(ytr.mean()).values))
                pred_ref.append(base.assign(modelo="Referencia_menor_margen",
                                            pred=puntaje_menor_margen(Dva["margen_sla_en_t0_h"].values)))
            else:
                pred_ref.append(base.assign(modelo="Referencia", pred=Dva["hist_h_zona_franja"].fillna(ytr.mean()).values))
                pred_ref.append(base.assign(modelo="Referencia_mediana",
                                            pred=mediana_por_grupo(ytr.values, Dtr["zona_franja"].values, Dva["zona_franja"].values)))
            # Lineal (regresión lineal o logística según la tarea)
            m = construir_modelo(tarea, "Lineal", numericas, CATEGORICAS, {}, SEMILLA).fit(Xtr, ytr)
            pred_lin.append(base.assign(modelo="Lineal", pred=predecir(m, Xva, tarea)))
            if tarea == "reg" and version == "internas":   # C3: lineal de mediana (cuantil 0,5); solo internas, que es donde se usa
                sub = np.arange(len(Xtr))
                if len(sub) > MAX_FILAS_CUANTIL:
                    sub = np.sort(np.random.default_rng(SEMILLA).choice(sub, MAX_FILAS_CUANTIL, replace=False))
                mq = construir_modelo("reg", "Lineal", numericas, CATEGORICAS, {}, SEMILLA)
                mq.set_params(modelo=QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs"))
                mq.fit(Xtr.iloc[sub], ytr.iloc[sub])
                pred_lin.append(base.assign(modelo="Lineal_mediana", pred=predecir(mq, Xva, "reg")))
            print(f"{version} · {tarea} · {ini.date()} listo ({time.time() - t_ini:.0f} s)")
pred_ref, pred_lin = pd.concat(pred_ref, ignore_index=True), pd.concat(pred_lin, ignore_index=True)

# %%
display(tabla_metricas(pd.concat([pred_ref, pred_lin]), ["version", "tarea", "modelo"]).round(4))

# %%
display(tabla_metricas(pd.concat([pred_ref, pred_lin]), ["version", "tarea", "modelo", "bloque"]).round(4))

# %%
pred_ref.to_parquet(f"{CARPETA_MODELADO}pred_val_Referencia.parquet", index=False)
pred_lin.to_parquet(f"{CARPETA_MODELADO}pred_val_Lineal.parquet", index=False)
print("Guardado en", CARPETA_MODELADO)
